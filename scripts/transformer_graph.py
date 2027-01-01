"""Portable CPU graph for the causal reranker. The embedding and output table are tied."""
from __future__ import annotations

import numpy as np


def convert_transformer(model):
    import onnx
    import torch
    from onnx import TensorProto as T
    from onnx import helper as h
    from onnx import numpy_helper as nh

    net = model.net
    cfg = net.config
    heads = cfg.num_attention_heads
    width = cfg.hidden_size
    dim = width // heads
    if (cfg.num_key_value_heads != heads or dim != 64 or cfg.hidden_act != "silu"
            or not torch.equal(net.lm_head.weight, net.model.embed_tokens.weight)):
        raise ValueError("Expected 64-wide attention heads and tied input/output weights")
    nodes, initializers = [], []

    def op(kind, *inputs, name=None, **attrs):
        out = name or f"x{len(nodes)}"
        nodes.append(h.make_node(kind, inputs, [out], **attrs))
        return out

    def const(x, dtype=np.int64):
        key = f"c{len(initializers)}"
        initializers.append(nh.from_array(np.asarray(x, dtype=dtype), key))
        return key

    def weight(x):
        return op("Cast", const(x.detach().numpy(), np.float16), to=T.FLOAT)

    def linear(x, layer):
        if layer.bias is not None:
            raise ValueError("Unexpected projection bias")
        return op("MatMul", x, weight(layer.weight.T))

    def rms(x, layer):
        variance = op("ReduceMean", op("Mul", x, x), axes=[-1], keepdims=1)
        norm = op("Sqrt", op("Add", variance, eps))
        return op("Mul", op("Div", x, norm), weight(layer.weight))

    def project(x, layer):
        q = op("Reshape", linear(x, layer), split_shape)
        return op("Transpose", q, perm=[0, 2, 1, 3])

    def rotate(x):
        a, b = f"a{len(nodes)}", f"b{len(nodes)}"
        nodes.append(h.make_node("Split", [x], [a, b], axis=-1))
        rotated = op("Concat", op("Neg", b), a, axis=-1)
        return op("Add", op("Mul", x, cos), op("Mul", rotated, sin))

    # CPU inference scores windows of at most 256 new and 64 preceding pieces.
    with torch.no_grad():
        tables = net.model.rotary_emb(torch.zeros(1, 1, width), torch.arange(320)[None])
    zero, one = const(0), const(1)
    n = op("Gather", op("Shape", "ids"), one, axis=0)
    pos = op("Range", zero, n, one)
    cos, sin = [op("Gather", const(table[0].numpy(), np.float32), pos, axis=0) for table in tables]
    future = op("Less", op("Unsqueeze", pos, const([1])), pos)
    mask = op("Where", future, const(-1e9, np.float32), const(0., np.float32))
    eps = const(cfg.rms_norm_eps, np.float32)
    scale = const(dim ** -0.5, np.float32)
    split_shape, merged_shape = const([0, 0, heads, dim]), const([0, 0, width])
    embed = weight(net.model.embed_tokens.weight)
    x = op("Gather", embed, "ids", axis=0)
    for layer in net.model.layers:
        attn = layer.self_attn
        z = rms(x, layer.input_layernorm)
        q, k = rotate(project(z, attn.q_proj)), rotate(project(z, attn.k_proj))
        v = project(z, attn.v_proj)
        dots = op("MatMul", q, op("Transpose", k, perm=[0, 1, 3, 2]))
        probs = op("Softmax", op("Add", op("Mul", dots, scale), mask), axis=-1)
        context = op("Transpose", op("MatMul", probs, v), perm=[0, 2, 1, 3])
        x = op("Add", x, linear(op("Reshape", context, merged_shape), attn.o_proj))
        z = rms(x, layer.post_attention_layernorm)
        gate = linear(z, layer.mlp.gate_proj)
        activated = op("Mul", gate, op("Sigmoid", gate))
        hidden = op("Mul", activated, linear(z, layer.mlp.up_proj))
        x = op("Add", x, linear(hidden, layer.mlp.down_proj))

    x = rms(x, net.model.norm)
    logits = op("MatMul", x, op("Transpose", embed, perm=[1, 0]))
    axis = const([2])
    selected = op("GatherElements", op("LogSoftmax", logits, axis=-1),
                  op("Unsqueeze", "targets", axis), axis=2)
    op("Squeeze", selected, axis, name="scores")
    inputs = [h.make_tensor_value_info(name, T.INT64, ["n", "time"]) for name in ("ids", "targets")]
    outputs = [h.make_tensor_value_info("scores", T.FLOAT, ["n", "time"])]
    graph = h.make_graph(nodes, "KhusKhusTransformer", inputs, outputs, initializer=initializers)
    obj = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(obj)
    return obj
