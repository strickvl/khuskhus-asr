"""Shrota Swara offline INT8 baselines. See docs/shrota.md for versions and outputs.

python scripts/shrota.py data/manifests/dev_fleurs.jsonl
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

if __package__:
    from .baselines import RATE, ROOT, save
else:
    from baselines import RATE, ROOT, save


MODEL = "https://huggingface.co/NikitHamal/shrota-swara/resolve/6bdb077a5cf2586e59779b977f714cfacedc865a/"
SOURCE = "https://raw.githubusercontent.com/NikitHamal/asr/687da2b93ce1706a0e4f6e9c7de3f1b36a366ee1/"
ASSETS = {
    "model.int8.onnx": "d8ba06b7bd2cd2d2e069c348c3b08fef023d1cd155d2ac2abb8e9684a6d14116",
    "cmvn.json": "3f012f6f932cdd9c3c4a259e239ae7002c4584d0352e7924656d4454c572e04c",
    "tokenizer.json": "7315937d74e8b56b093c341907a2280f6088a7028d364d28365430b6e58b15de",
    "meta.json": "4d53e1617f761fabefcf007f56544fb50870e453e4e55400b077498cb57bac20",
}
BEAM_ASSETS = {
    "lm.bin.gz": "badd22e49f73cf29394c948e0ce9e260b278dec021d5481b0379d0da244ca19b",
    "aed_rescorer.int8.onnx": "c3052f46638759543eb99d7d81b2e48787cc7f7e4e875c3d65226e2777ddbcce",
}
# Reviewed ES modules and their MIT license. Check cached copies on every invocation.
REFERENCE = {
    "LICENSE": "487a1cadf798962ce0bce0a600b201b4fdad5146f166b2e5cff04c56a8cdb253",
    "features.js": "aa7e3026f1af3a0fda3650a67e5bb62ee40567423f21f47ae8c292af6e974568",
    "ctc.js": "d7ce8d17ca22f11e58806fe7341ed869b9c908ad80dc9f8603ff432591621043",
    "lm.js": "97004d518fd890807f27118e1d4be11e39465483bab64fa8c88ac65ec17b5d98",
    "boundary.js": "e2b1480104d9fc7d82f4bda44f54e4d86c5f2ee2e1debe014977f54ea2a2b409",
    "boundary-rules.js": "4e3412e702d1a071fca667c0e8e6c87c164182193a72215627b116eec896f708",
}
WORKER_SHA = "d9a6ae48e2f3fbbde788dafd0f9abb1cfe6a73b39664867b6b0bb4938187bb69"

# Keep one JS process and one parsed LM across utterances. Each input line contains
# a command and base64 float32 data. Only the local, verified decoder modules run.
COMMON = r"""
import {readFileSync} from "node:fs";
import {gunzipSync} from "node:zlib";
import {createInterface} from "node:readline";
import {logMel, SAMPLE_RATE, N_MELS} from "./features.js";
import {greedy, beamSearchNBest} from "./ctc.js";
import {NgramLM, parseBinaryLM} from "./lm.js";

const json = name => JSON.parse(readFileSync(name, "utf8"));
const {pieces} = json("tokenizer.json"), V = pieces.length;
const cmvn = json("cmvn.json");
const meta = json("meta.json"), {alpha, beta, aed_nbest: nbest} = meta;
let lm = null;
if (process.argv[1] === "all") {
  const buf = gunzipSync(readFileSync("lm.bin.gz"));
  lm = new NgramLM(parseBinaryLM(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length)));
}
const lines = () => createInterface({input: process.stdin});
function floats(line) {
  const b = Buffer.from(line.slice(1), "base64");
  return new Float32Array(b.buffer, b.byteOffset, b.length / 4);
}
"""

NATIVE = r"""
for await (const line of lines()) {
  const data = floats(line);
  if (line[0] === "F") {
    const feats = logMel(data, cmvn).data;
    console.log(Buffer.from(feats.buffer).toString("base64"));
  } else {
    const T = data.length / V;
    if (!Number.isInteger(T)) throw new Error("CTC vocabulary mismatch");
    const raw = greedy(data, T, V, pieces);
    const post = greedy(data, T, V, pieces, {postprocess: true});
    const n = lm ? beamSearchNBest(data, T, V, pieces, lm, {alpha, beta, nbest}) : [];
    console.log(JSON.stringify([raw, post, n]));
  }
}
"""

WEB = r"""
import * as ort from "onnxruntime-web/wasm";
if (ort.env.versions.web !== "1.22.0") throw new Error("Expected onnxruntime-web 1.22.0");
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
const MAX_SEG = 22;
const create = name => ort.InferenceSession.create(readFileSync(name),
  {executionProviders: ["wasm"], graphOptimizationLevel: "all"});
const tier = {pieces, V, cmvn, meta, lm, session: await create("model.int8.onnx"),
              aedSession: lm ? await create(meta.aed_onnx) : null};
for await (const line of lines()) {
  const wave = floats(line);
  const out = {greedy: [], "greedy-post": []};
  if (lm) Object.assign(out, {lm: [], beam: []});
  for (const [a,b] of segments(wave)) {
    const {lp, T, encHidden} = await runOfflineLogp(tier, wave.subarray(a,b));
    if (!T) continue;
    out.greedy.push(greedy(lp, T, V, pieces));
    out["greedy-post"].push(greedy(lp, T, V, pieces, {postprocess: true}));
    if (lm) {
      if (!encHidden) throw new Error("Rescorer requires enc_hidden");
      const hyps = beamSearchNBest(lp, T, V, pieces, lm, {alpha, beta, nbest});
      out.lm.push(hyps[0]?.text ?? "");
      out.beam.push(await rescoreWithAed(tier, encHidden, hyps, meta.aed_lambda));
    }
  }
  for (const key of Object.keys(out)) out[key] = out[key].join(" ").replace(/\s+/g," ").trim();
  console.log(JSON.stringify(out));
}
"""


def fetch(path: Path, url: str, expected: str) -> None:
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{path}: cached SHA-256 mismatch")
        return
    with urllib.request.urlopen(url, timeout=120) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"{url}: download SHA-256 mismatch")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        new = Path(tmp) / path.name
        new.write_bytes(content)
        new.replace(path)


def segments(wave: np.ndarray):
    """Mirror asr-worker.js offline cuts at the quietest 200 ms window before 22 s."""
    limit = 22 * RATE
    while len(wave) > limit:
        candidates = range(int(0.6 * limit), limit - 3200, 800)
        cut = min(candidates, key=lambda i: np.sum(wave[i:i + 3200:4].astype(np.float64) ** 2)) + 1600
        yield wave[:cut]
        wave = wave[cut:]
    yield wave


def rescore(session, hidden, hyps, vocab_size, meta):
    """The attention decoder consumes BOS, then up to 511 CTC IDs per hypothesis."""
    if len(hyps) < 2:
        return hyps[0]["text"] if hyps else ""
    width = min(meta["aed_max_len"], max(len(h["ids"]) for h in hyps) + 1)
    ids = np.full((len(hyps), width), vocab_size + 2, dtype=np.int64)
    ids[:, 0] = vocab_size
    for row, h in zip(ids, hyps, strict=True):
        pieces = h["ids"][:width - 1]
        row[1:1 + len(pieces)] = pieces
    scores, = session.run(["scores"], {
        "enc_hidden": hidden, "ys_in": ids, "ys_mask": (ids != vocab_size + 2).astype(np.float32),
    })
    combined = [h["score"] + meta["aed_lambda"] * float(s) for h, s in zip(hyps, scores, strict=True)]
    return hyps[int(np.argmax(combined))]["text"]


def exchange(proc, command, array):
    proc.stdin.write(command + base64.b64encode(array.tobytes()) + b"\n")
    proc.stdin.flush()
    answer = proc.stdout.readline()
    if not answer:
        raise RuntimeError("Shrota reference decoder exited before responding")
    return answer


def transcribe(wave, proc, encoder, aed, meta):
    parts = {"greedy": [], "greedy-post": []}
    if aed is not None:
        parts.update({"lm": [], "beam": []})
    for segment in segments(wave):
        data = base64.b64decode(exchange(proc, b"F", segment).strip(), validate=True)
        feats = np.frombuffer(data, dtype=np.float32).reshape(1, -1, 80)
        if feats.shape[1] < 8:  # Same minimum length as runOfflineLogp.
            continue
        logp, hidden = encoder.run(["logp", "enc_hidden"], {"feats": feats})
        raw, post, hyps = json.loads(exchange(proc, b"D", logp))
        parts["greedy"].append(raw)
        parts["greedy-post"].append(post)
        if aed is not None:
            parts["lm"].append(hyps[0]["text"] if hyps else "")
            parts["beam"].append(rescore(aed, hidden, hyps, logp.shape[-1], meta))
    return {name: " ".join(" ".join(values).split()) for name, values in parts.items()}


def manifest_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    ids = [row.get("id") for row in rows]
    if not ids or any(not isinstance(i, str) or not i.strip() for i in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{path}: empty manifest, invalid or duplicate IDs")
    return rows


def native_sessions(base, greedy_only):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1

    def session(name):
        return ort.InferenceSession(str(base / name), options, providers=["CPUExecutionProvider"])

    return session("model.int8.onnx"), None if greedy_only else session("aed_rescorer.int8.onnx")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument("--assets", type=Path, default=ROOT / "data/raw/shrota")
    parser.add_argument("--greedy-only", action="store_true", help="Skip the LM and neural rescorer")
    parser.add_argument("--web", action="store_true", help="Use ONNX Runtime Web 1.22.0 under Node")
    args = parser.parse_intermixed_args()
    manifests = [(path, manifest_rows(path)) for path in args.manifests]
    if len({p.stem for p, _ in manifests}) != len(manifests):
        parser.error("Manifest names would overwrite the same output")

    base = args.assets
    base.mkdir(exist_ok=True, parents=True)
    for name, digest in REFERENCE.items():
        fetch(base / name, SOURCE + ("" if name == "LICENSE" else "js/") + name, digest)
    for name, digest in (ASSETS if args.greedy_only else ASSETS | BEAM_ASSETS).items():
        fetch(base / name, MODEL + name, digest)
    meta = json.loads((base / "meta.json").read_text(encoding="utf-8"))
    if args.web:
        # Only the three reviewed offline functions, omitting the browser setup and downloads.
        path = base / "asr-worker.js"
        fetch(path, SOURCE + "js/asr-worker.js", WORKER_SHA)
        worker = path.read_text(encoding="utf-8")
        offline = worker[worker.index("async function rescoreWithAed("):worker.index("async function transcribeTier(")]
        driver = COMMON + offline + WEB
        prefix = "shrota-web"
    else:
        encoder, aed = native_sessions(base, args.greedy_only)
        driver = COMMON + NATIVE
        prefix = "shrota"
    command = ["node", "--input-type=module", "-e", driver, "greedy" if args.greedy_only else "all"]
    with subprocess.Popen(command, cwd=base, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        for manifest, rows in manifests:
            start = time.monotonic()
            results = []
            for row in rows:
                path = ROOT / row["audio"]
                wave, sr = sf.read(path, dtype="float32")
                if sr != RATE or wave.ndim != 1 or not len(wave) or not np.isfinite(wave).all():
                    raise ValueError(f"{path}: expected nonempty finite 16 kHz mono audio")
                if args.web:
                    results.append(json.loads(exchange(proc, b"W", wave)))
                else:
                    results.append(transcribe(wave, proc, encoder, aed, meta))
            for name in results[0]:
                dst = ROOT / "data/preds" / f"{prefix}-{name}" / f"{manifest.stem}.jsonl"
                hyps = [r[name] for r in results]
                save(dst, rows, hyps)
                print(f"{dst}: {len(rows)} rows, {hyps.count('')} empty", flush=True)
            print(f"{manifest}: {time.monotonic() - start:.1f} s combined", flush=True)


if __name__ == "__main__":
    main()
