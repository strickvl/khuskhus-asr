"""Write a portable ONNX sentence scorer and check it against the trained PyTorch model."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from rescore import Rescorer, sha256


def convert(state, width: int):
    import onnx
    import torch
    from onnx import TensorProto as T
    from onnx import helper as h
    from onnx import numpy_helper as nh

    nodes, initializers = [], []

    def op(name, inputs, output, **kwargs):
        nodes.append(h.make_node(name, inputs, [output], **kwargs))
        return output

    def weight(name, data):
        # Store weights in fp16. Use float32 kernels even on CPUs without half instructions.
        initializers.append(nh.from_array(data.numpy().astype(np.float16), name + ".fp16"))
        return op("Cast", [name + ".fp16"], name, to=T.FLOAT)

    def gates(value):
        # PyTorch uses input, forget, cell, output. ONNX uses input, output, forget, cell.
        i, f, c, o = value.chunk(4, dim=0)
        return torch.cat([i, o, f, c], dim=0).unsqueeze(0)

    initializers.extend([nh.from_array(np.array([1], dtype=np.int64), "axis1"),
                         nh.from_array(np.array([2], dtype=np.int64), "axis2")])
    embed = weight("embed", state["embed.weight"])
    lookup = op("Gather", [embed, "ids"], "lookup", axis=0)
    x = op("Transpose", [lookup], "seq", perm=[1, 0, 2])
    for layer in (0, 1):
        w = weight(f"w{layer}", gates(state[f"rnn.weight_ih_l{layer}"]))
        r = weight(f"r{layer}", gates(state[f"rnn.weight_hh_l{layer}"]))
        b = weight(f"b{layer}", torch.cat([gates(state[f"rnn.bias_{side}_l{layer}"]) for side in ("ih", "hh")], 1))
        states = op("LSTM", [x, w, r, b], f"state{layer}", hidden_size=width)
        x = op("Squeeze", [states, "axis1"], f"hidden{layer}")
    features = op("Transpose", [x], "features", perm=[1, 0, 2])
    proj = op("Transpose", [embed], "proj", perm=[1, 0])
    logits = op("MatMul", [features, proj], "logits")
    biased = op("Add", [logits, weight("bias", state["bias"])], "biased")
    logs = op("LogSoftmax", [biased], "log_probs", axis=2)
    index = op("Unsqueeze", ["targets", "axis2"], "index")
    selected = op("GatherElements", [logs, index], "selected", axis=2)
    op("Squeeze", [selected, "axis2"], "scores")
    inputs = [h.make_tensor_value_info(name, T.INT64, ["n", "time"]) for name in ("ids", "targets")]
    outputs = [h.make_tensor_value_info("scores", T.FLOAT, ["n", "time"])]
    graph = h.make_graph(nodes, "KhusKhusLM", inputs, outputs, initializer=initializers)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    return model


def export(args):
    dst = args.output
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Do not overwrite a working bundle until the exported model passes parity.
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        stage = Path(tmp)
        write_bundle(args, stage)
        dst.mkdir(exist_ok=True)
        if (stage / "trigram.bin").exists():
            (stage / "trigram.bin").replace(dst / "trigram.bin")
        for name in ("lm.onnx", "bpe.model", "config.json"):
            (stage / name).replace(dst / name)


def calibration(args, step: int) -> dict:
    if args.beam < 2 or args.k < 1:
        raise ValueError("Rescoring needs beam >= 2 and k >= 1")
    cfg = json.loads(args.settings.read_text())
    if cfg["model_step"] != step or not np.isfinite([cfg["scale"], cfg["bonus"]]).all():
        raise ValueError("Invalid language-model calibration")
    bindings = {"beam": args.beam, "k": args.k, "asr_sha256": sha256(args.model),
                "weights_sha256": sha256(args.weights), "bpe_sha256": sha256(args.tokenizer)}
    for key, value in bindings.items():
        # Earlier pilot calibrations recorded only the training step.
        if key in cfg and cfg[key] != value:
            raise ValueError(f"Calibration mismatch for {key}")
    fusion = getattr(args, "fusion", None)
    if bool(cfg.get("fusion")) != bool(fusion):
        raise ValueError("Provide --fusion exactly when the calibration used a trigram")
    if fusion:
        spec = cfg["fusion"]
        if spec["sha256"] != sha256(fusion) or not np.isfinite([spec["scale"], spec["bonus"]]).all():
            raise ValueError("Incorrect fusion model or settings")
        bindings["fusion"] = spec
    return {**bindings, "scale": cfg["scale"], "bonus": cfg["bonus"], "model_step": step}


def write_bundle(args, dst: Path):
    import onnx
    import sentencepiece as spm
    import torch
    from language_model import build, score_texts

    torch.set_num_threads(2)
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    config = calibration(args, state["step"])
    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    if hashlib.sha256(sp.serialized_model_proto()).hexdigest() != state["bpe_sha256"]:
        raise ValueError("Wrong language-model tokenizer")
    config["architecture"] = state.get("architecture", "lstm")
    model = build(config["architecture"], state["vocab"], state["width"])
    model.load_state_dict(state["model"])
    model.eval()
    if config["architecture"] == "transformer":
        from transformer_graph import convert_transformer

        graph = convert_transformer(model)
    else:
        graph = convert(state["model"], state["width"])
    onnx.save(graph, dst / "lm.onnx")
    shutil.copyfile(args.tokenizer, dst / "bpe.model")
    if "fusion" in config:
        shutil.copyfile(args.fusion, dst / "trigram.bin")
    config["lm_sha256"] = sha256(dst / "lm.onnx")
    (dst / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    texts = ["नमस्ते नेपाल", "आज मौसम कस्तो छ", "नेपाल २०२६", "gps परीक्षण", "", "सहर " * 385]
    decoder = Rescorer(dst, args.model, 2)
    expected = score_texts(model, sp, texts, "cpu")
    scores = decoder.scores(texts)
    np.testing.assert_allclose(scores, expected, rtol=2e-6, atol=1e-4)
    print("Maximum log-score difference", float(np.max(np.abs(scores-expected))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fusion", type=Path, help="Trigram model used when generating the development beams")
    p.add_argument("--weights", type=Path, default=Path("exp/lm/best.pt"))
    p.add_argument("--tokenizer", type=Path, default=Path("data/lm/bpe4k/bpe.model"))
    p.add_argument("--settings", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--beam", type=int, default=8)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--output", type=Path, required=True)
    export(p.parse_args())
