"""Optional prefix sharing for the read-speech and interview Transformers.

The original ONNX file and calibration stay untouched. Each distinct causal
prefix needs just one hidden state. A tree mask lets every node attend to its
ancestors and itself, with rotary positions equal to depth in the tree.
Long recordings reuse exact duplicate windows in the original runtime.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from nepali import TO_DEVA, normalize
from rescore import Rescorer

GRAPH_SHA256 = "1261407e614aadc49c1003d6cd9f55b36c858abb54eb07dd73857d0231225c93"
PREFIX_SHA256 = "33a10eb79343162cbdf382506ec3992db94dbe0d721ad00e2f5a0a6872dee632"
PREFIX_GRAPHS = {
    GRAPH_SHA256: PREFIX_SHA256,
    # Interview model, same architecture with separately trained weights.
    "b7a4cf95cded092b033fee74b8da409de77848478d34d29d04947262cac17eaf":
        "c915e3a5825a4aa43e6c952ea5f5c61f8ac25383d1a6ac3ca11b6858eea18e76",
}
MAX_NODES = 1024  # Bound the dense attention mask to 4 MiB.


def _rewrite(payload: bytes) -> bytes:
    """Replace the causal triangle with a supplied mask, gathering one score per original edge."""
    import onnx
    from onnx import TensorProto as T
    from onnx import helper as h

    if hashlib.sha256(payload).hexdigest() not in PREFIX_GRAPHS:
        raise ValueError("Unsupported Transformer graph")
    model = onnx.load_model_from_string(payload)
    graph = model.graph
    # transformer_graph.convert_transformer emits a single position range, additive
    # attention mask and final log-softmax. Retain everything between them.
    positions, = (n.output[0] for n in graph.node if n.op_type == "Range")
    mask, = (n.output[0] for n in graph.node if n.op_type == "Where")
    logp, = (n.output[0] for n in graph.node if n.op_type == "LogSoftmax")
    needed = {logp}
    keep = []
    for node in reversed(graph.node):
        if node.op_type not in ("Range", "Where") and needed.intersection(node.output):
            keep.append(node)
            needed.update(node.input)
    del graph.node[:]
    graph.node.extend(reversed(keep))
    graph.node.append(h.make_node("GatherND", [logp, "edges"], ["scores"]))
    weights = [w for w in graph.initializer if w.name in needed]
    del graph.initializer[:]
    graph.initializer.extend(weights)
    del graph.input[:]
    graph.input.extend([
        h.make_tensor_value_info("ids", T.INT64, [1, "nodes"]),
        h.make_tensor_value_info(positions, T.INT64, ["nodes"]),
        h.make_tensor_value_info(mask, T.FLOAT, ["nodes", "nodes"]),
        h.make_tensor_value_info("edges", T.INT64, ["n", "time", 3]),
    ])
    onnx.checker.check_model(model)
    return model.SerializeToString()


def _tree(pieces: list[list[int]]) -> tuple[np.ndarray, ...] | None:
    """Return one row per distinct input prefix and the readout path for each candidate."""
    width = max(map(len, pieces)) - 1
    # Long recordings need the original 256-piece windows with 64 pieces of context.
    if width > 256 or len(pieces) > 64:
        return None
    edges = np.zeros((len(pieces), width, 3), dtype=np.int64)
    by_edge = {}
    tokens, depths, parents = [], [], []
    for i, seq in enumerate(pieces):
        parent = -1
        path = []
        for depth, token in enumerate(seq[:-1]):
            key = parent, token
            node = by_edge.get(key)
            if node is None:
                node = len(tokens)
                if node >= MAX_NODES:
                    return None
                by_edge[key] = node
                tokens.append(token)
                depths.append(depth)
                parents.append(parent)
            path.append(node)
            parent = node
        # Index (batch=0, prefix, next token) into the original log-softmax.
        edges[i, :len(path), 1] = path
        edges[i, :len(path), 2] = seq[1:]
    size = len(tokens)
    if size * 2 > width * len(pieces):
        return None  # Little sharing. The original batched attention costs less.
    mask = np.full((size, size), -1e9, dtype=np.float32)
    for i, parent in enumerate(parents):
        if parent >= 0:
            mask[i, :i] = mask[parent, :i]
        mask[i, i] = 0.
    return np.asarray([tokens], dtype=np.int64), np.asarray(depths, dtype=np.int64), mask, edges


class PrefixChooser:
    """Wrap an already validated Rescorer for optional acceleration of choose()."""

    def __init__(self, base: Rescorer, path: Path, threads: int):
        self.base = base
        self.beam, self.k, self.fusion = base.beam, base.k, base.fusion
        self.scale, self.bonus = base.scale, base.bonus
        self.counts = Counter()
        self.disabled_reason = None
        self.session = None
        # Refuse to optimize a different file from the one opened by the base
        # scorer. A runtime without path metadata can still run the stock graph.
        source = path / "lm.onnx"
        loaded = getattr(base.session, "_model_path", None)
        if not loaded or Path(loaded).resolve() != source.resolve():
            self.disabled_reason = "Cannot verify the original session path"
            return
        payload = source.read_bytes()
        expected = PREFIX_GRAPHS.get(hashlib.sha256(payload).hexdigest())
        if expected is None:
            self.disabled_reason = "Unsupported language model"
            return
        prepared = path / "lm-prefix.onnx"
        if prepared.is_file():
            graph = prepared.read_bytes()
            if hashlib.sha256(graph).hexdigest() != expected:
                raise ValueError("Unexpected prepared prefix graph")
        else:
            try:
                graph = _rewrite(payload)
            except ModuleNotFoundError as e:
                if e.name != "onnx":
                    raise
                self.disabled_reason = "Install the optional onnx package to enable prefix sharing"
                return
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(graph, opts, providers=["CPUExecutionProvider"])
        self.inputs = [v.name for v in self.session.get_inputs()]

    def scores(self, texts: list[str]) -> np.ndarray:
        """Keep the original standalone scoring API for full-precision diagnostics."""
        return self.base.scores(texts)

    def _windows(self, pieces: list[list[int]], width: int) -> np.ndarray:
        """Score identical windows once, including all 64 previous context pieces."""
        output = np.zeros((len(pieces), 2))
        for start in range(0, width, 256):
            lo = max(0, start - 64)
            rows = {}
            indices = [rows.setdefault(tuple(seq[lo:start + 257]), len(rows)) for seq in pieces]
            x = np.zeros((len(rows), max(map(len, rows))), dtype=np.int64)
            for window, i in rows.items():
                x[i, :len(window)] = window
            values = self.base.session.run(["scores"], {"ids": x[:, :-1], "targets": x[:, 1:]})[0]
            valid = x[:, 1:] != 0
            valid[:, :start - lo] = False
            output += np.column_stack(((values * valid).sum(1), valid.sum(1)))[indices]
        return output

    def _shared(self, normalized: list[str]) -> tuple[np.ndarray | None, int]:
        if not 2 <= len(normalized) <= 64:
            return None, 0
        pieces = self.base.sp.encode([s.translate(TO_DEVA) for s in normalized],
                                     add_bos=True, add_eos=True, num_threads=1)
        width = max(map(len, pieces)) - 1
        if width > 256:
            return self._windows(pieces, width), (width + 255) // 256
        arrays = _tree(pieces)
        if arrays is None:
            return None, 0
        values = self.session.run(["scores"], dict(zip(self.inputs, arrays, strict=True)))[0]
        valid = arrays[-1][:, :, 2] != 0
        return np.column_stack(((values * valid).sum(1), valid.sum(1))), 1

    def choose(self, candidates: list[dict]) -> str:
        if self.session is None:
            self.counts["stock_graph"] += 1
            return self.base.choose(candidates)
        unique = {}
        for candidate in candidates:
            unique.setdefault(normalize(candidate["text"]), candidate)
        lm, windows = self._shared(list(unique))
        if lm is None:
            self.counts["stock_size"] += 1
            return self.base.choose(candidates)
        rows = list(unique.values())
        scores = np.asarray([r["score"] for r in rows]) + self.scale * (lm[:, 0] + self.bonus * lm[:, 1])
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite recognition score")
        # FP32 kernels can reduce sums in different orders at a new shape.
        # Replay close calls with the original session, including exact ties.
        best, runner_up = np.sort(scores)[-2:][::-1]
        if best - runner_up <= .01 * windows * max(1., abs(self.scale)):
            self.counts["stock_margin"] += 1
            return self.base.choose(candidates)
        self.counts["windows" if windows > 1 else "tree"] += 1
        return rows[np.argmax(scores)]["text"]


class FastRescorer(PrefixChooser):
    """Drop-in constructor for callers creating their own offline recognizer."""

    def __init__(self, path: Path, model: Path, threads: int):
        super().__init__(Rescorer(path, model, threads), path, threads)
