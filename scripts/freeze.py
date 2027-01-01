"""Bind the chosen development results to specific artifacts before opening the test sets."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

from nepbench import NAME as CS_TRACK
from partition import holdout_hashes
from rescore import Rescorer, sha256
from score import aligned, read, score
from transcribe import DEFAULT_BIN, DEFAULT_VAD, NBEST_BIN, ROOT

DEV = Path("data/manifests/dev_fleurs.jsonl")
DEV_SHA = "6538bef2b9a7a2e7a1e9cfd84d61d7e10e33076e0ab86579d90632ddca112f89"
CONTROL = Path("data/raw/tiny-ne/ne.tzf.gz")
CONTROL_SHA = "fc395db25f492385739826d0a018418535eaf18aa17d8deab9b9c9da274b0f31"
DECODERS = (
    "scripts/final.py", "scripts/freeze.py", "scripts/report.py", "scripts/baselines.py", "scripts/partition.py",
    "scripts/setup.sh", "requirements/runtime.txt", "requirements/rescore.txt",
    "tools/tinyasr-eval/Cargo.toml", "tools/tinyasr-eval/Cargo.lock",
    "tools/nbest/Cargo.toml", "tools/nbest/Cargo.lock",
    "scripts/transcribe.py", "scripts/evaluate.py", "scripts/rescore.py", "scripts/omni.py", "configs/omni.sha256",
    "scripts/language_model.py", "scripts/char_fusion.py", "scripts/accurate.py", "scripts/beam_cache.py",
    "tools/tinyasr-eval/src/main.rs", "tools/nbest/src/main.rs",
    "tools/nbest/src/trigram.rs", "patches/fusion.patch", "patches/nbest.patch", "patches/tdt.patch", "scripts/ltdi.py",
    "scripts/nepbench.py", "configs/nepbench.sha256", "configs/nepbench-fleurs.sha256", "scripts/view_pool.py",
)
RUNTIME = (DEFAULT_BIN, NBEST_BIN, DEFAULT_VAD)


def audio_hash(manifest: Path) -> str:
    """Hash the files in manifest order so replacing equal-duration audio is detectable."""
    digest = hashlib.sha256()
    for row in read(manifest):
        digest.update(bytes.fromhex(sha256(Path(row["audio"]))))
    return digest.hexdigest()


def evidence(name, *, model=None, bundle=None, mode="file"):
    if sha256(DEV) != DEV_SHA:
        raise ValueError("Unexpected FLEURS development set")
    pred = Path("data/preds") / name / DEV.name
    refs = read(DEV)
    item, _ = score(refs, aligned(refs, pred))
    result = dict(name=name, predictions_sha256=sha256(pred), **item)
    if model is not None:
        run = json.loads(pred.with_suffix(".run.json").read_text())
        if (run["sha256"] != sha256(model) or run["manifest_sha256"] != DEV_SHA or
                run.get("predictions_sha256") != result["predictions_sha256"] or
                run.get("binary_sha256") != sha256(NBEST_BIN if bundle else DEFAULT_BIN) or
                run.get("vad_sha256") != sha256(DEFAULT_VAD) or
                run["n"] != len(refs) or run["mode"] != mode):
            raise ValueError("Development run does not match model, runtime, manifest or predictions")
        if bundle:
            lm = Rescorer(bundle, model, 1)
            files = ["config.json", "bpe.model", "lm.onnx"] + (["trigram.bin"] if lm.fusion else [])
            if run["rescorer"] != {f: sha256(bundle / f) for f in files} or run["beam"] != lm.beam:
                raise ValueError("Rescorer does not match the development run")
        elif run.get("rescorer") or run["beam"] != 4:
            raise ValueError("Expected the standalone beam-4 model")
        result["beam"] = run["beam"]
        result["mode"] = mode
    return result


def check_fit(path: Path, fitted: dict, *, bundle: Path | None = None, deployed: str | None = None) -> dict:
    """Bind the development search, reference scoring and (when present) exported decoder."""
    settings = json.loads(path.read_text())
    fit = settings["calibration"]
    beams = Path("data/nbest") / fit["name"] / DEV.name
    meta = json.loads(beams.with_suffix(".meta.json").read_text())
    if (fit["device"] != "cpu" or fit["manifest_sha256"] != DEV_SHA or
            fit["predictions_sha256"] != fitted["predictions_sha256"] or
            fit["nbest_sha256"] != sha256(beams) or meta["nbest_sha256"] != fit["nbest_sha256"] or
            meta["manifest_sha256"] != DEV_SHA or meta.get("settings") != settings.get("recognizer") or
            any(meta.get(k) != settings.get(k) for k in ("asr_sha256", "beam", "k", "fusion")) or
            sha256(path.with_name("best.pt")) != settings["weights_sha256"]):
        raise ValueError("Calibration does not match the CPU rerank and development beams")
    for key in ("wer", "cer"):
        if not math.isclose(fitted[key], settings["dev_" + key], abs_tol=1e-8):
            raise ValueError("Reported development result differs from the calibrated result")
    result = dict(settings=settings, settings_sha256=sha256(path), run=fitted["name"])
    if bundle is not None:
        cfg = json.loads((bundle / "config.json").read_text())
        fields = ("beam", "k", "asr_sha256", "model_step", "weights_sha256", "scale", "bonus")
        if any(cfg[k] != settings[k] for k in fields) or cfg.get("fusion") != settings.get("fusion"):
            raise ValueError("Exported runtime settings differ from development calibration")
        refs = read(DEV)
        first, second = [aligned(refs, Path("data/preds") / name / DEV.name)
                         for name in (fitted["name"], deployed)]
        result["onnx_changed_finals"] = sum(a["hyp"] != b["hyp"] for a, b in zip(first, second, strict=True))
    return result


def matched(left: Path, right: Path) -> None:
    """Keep the text model and search budget fixed. Tune final weights separately on development."""
    config = [json.loads((d / "config.json").read_text()) for d in (left, right)]
    for key in ("beam", "k", "lm_sha256", "bpe_sha256"):
        if not config[0].get(key) or config[0][key] != config[1].get(key):
            raise ValueError(f"Unmatched control setting: {key}")
    # Each acoustic vocabulary needs its own table trained on the same text.
    for key in ("scale", "bonus"):
        if config[0].get("fusion", {}).get(key) != config[1].get("fusion", {}).get(key):
            raise ValueError(f"Unmatched trigram {key}")


def evaluation_hashes() -> dict[str, str]:
    # This separate benchmark was added after the eight-way training audit.
    holdouts = holdout_hashes()
    cs = DEV.parent / (CS_TRACK + ".jsonl")
    if cs.is_file():
        holdouts[CS_TRACK] = sha256(cs)
    return holdouts


def references(dataset: str) -> list[str]:
    """Names of recordings' reference decodes prepared before our final evaluation."""
    names = ["tiny-ne", "shrota-web-beam"]
    if dataset != "dev_iv":
        names.extend(["canary-int8", "omni-hf-base", "ngo-v3"])
    if dataset == "test_fleurs":
        names.extend(["tiny-ne-stream", "kriti-v2", "indic-int8", "himalaya", "seamless-v2",
                      "omni-7b-v2", "ratna", "shruti"])
    if dataset in ("test_pvspeech", "test_neptel"):
        names.extend(["himalaya", "omni-7b-v2", "seamless-v2", "ratna"])
    if dataset == "test_neptel":
        names.extend(["indic-int8", "kriti-v2"])
    return names


def reference_hashes(dataset: str) -> dict[str, str]:
    path = DEV.parent / (dataset + ".jsonl")
    refs = read(path)
    digests = {}
    for name in references(dataset):
        source = Path("data/preds") / name / path.name
        aligned(refs, source)
        digests[name] = sha256(source)
    return digests


def freeze(args):
    holdouts = evaluation_hashes()
    controls = {name: reference_hashes(name) for name in holdouts if name.startswith("test_") or name == "dev_iv"}
    decoder_hashes = {name: sha256(Path(name)) for name in DECODERS}
    runtime = {str(path.relative_to(ROOT)): sha256(path) for path in RUNTIME}
    if sha256(CONTROL) != CONTROL_SHA:
        raise ValueError("Unexpected TinyASR-ne reference")
    matched(args.bundle, args.control_bundle)
    chosen = {"acoustic": evidence(args.plain, model=args.model),
              "stream": evidence(args.streamed, model=args.model, mode="stream"),
              "rescored": evidence(args.rescored, model=args.model, bundle=args.bundle),
              "control": evidence("parent-file", model=CONTROL),
              "control_stream": evidence("parent-stream", model=CONTROL, mode="stream"),
              "control_rescored": evidence(args.control_rescored, model=CONTROL, bundle=args.control_bundle)}
    for key, bundle, (path, name) in (("rescored", args.bundle, args.compact_fit),
                                      ("control_rescored", args.control_bundle, args.control_fit)):
        chosen[key]["fit"] = check_fit(Path(path), evidence(name), bundle=bundle, deployed=chosen[key]["name"])
    output = Path("models")
    copies = {output / "khuskhus-ne.tzf.gz": args.model, output / "control-ne.tzf.gz": CONTROL}
    for folder, source in [("khuskhus-ne-lm", args.bundle), ("control-ne-lm", args.control_bundle)]:
        config = json.loads((source / "config.json").read_text())
        for name in ("config.json", "lm.onnx", "bpe.model", "trigram.bin"):
            if name != "trigram.bin" or "fusion" in config:
                copies[output / folder / name] = source / name
    # Record the cross-lingual run even when the headline model uses a different initialization.
    if sha256(args.bengali_model) == sha256(args.model):
        chosen["bengali"] = chosen["acoustic"]
    else:
        chosen["bengali"] = evidence(args.bengali_plain, model=args.bengali_model)
        copies[output / "control-bn.tzf.gz"] = args.bengali_model
    if args.accuracy:
        from accurate import load_settings

        base = output / "khuskhus-accuracy"
        weights = args.settings.with_name("best.pt")
        opts, _, _, _ = load_settings(args.settings, args.adapter, weights, args.tokenizer, args.char_dir)
        chosen["accuracy"] = evidence(args.accuracy)
        chosen["accuracy"]["fit"] = check_fit(args.settings, chosen["accuracy"])
        copies[base / "settings.json"] = args.settings
        copies[base / "bpe.model"] = args.tokenizer
        copies[base / "best.pt"] = weights
        if opts.char_dir:
            for name in ("best.pt", "bpe.model"):
                copies[base / "char" / name] = opts.char_dir / name
        if args.adapter:
            for name in ("adapter_model.safetensors", "adapter_config.json"):
                copies[base / "adapter" / name] = args.adapter / name
    if args.out.exists() or any(p.exists() or p.is_symlink() for p in copies):
        raise FileExistsError("Selection already exists. Do not overwrite a frozen comparison.")
    inventory = {str(dst): dict(source=str(src), sha256=sha256(src), bytes=src.stat().st_size)
                 for dst, src in copies.items()}
    for dst, src in copies.items():
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, dst)
        if sha256(dst) != inventory[str(dst)]["sha256"]:
            raise ValueError(f"Corrupt copy of {src}")
    audio = {name: audio_hash(DEV.parent / (name + ".jsonl")) for name in holdouts}
    report = dict(utc=datetime.now(timezone.utc).isoformat(), manifest_sha256=DEV_SHA, audio=audio,
                  metric="FLEURS ne_np dev corpus WER", selection=chosen, files=inventory,
                  holdouts=holdouts, reference_predictions=controls, decoder_hashes=decoder_hashes, runtime=runtime,
                  scorer_sha256=sha256(Path("scripts/score.py")), normalizer_sha256=sha256(Path("scripts/nepali.py")))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(args.out, sha256(args.out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--plain", required=True, help="Name of the complete standalone development decode")
    p.add_argument("--streamed", required=True, help="Name of the incremental development decode")
    p.add_argument("--rescored", required=True, help="Name of the full deployed ONNX development decode")
    p.add_argument("--control-bundle", required=True, type=Path)
    p.add_argument("--control-rescored", required=True, help="Development run of TinyASR-ne with matching LM")
    for kind in ("compact", "control"):
        p.add_argument(f"--{kind}-fit", required=True, nargs=2, metavar=("SETTINGS", "RUN"),
                       help="Calibration JSON and corresponding PyTorch CPU development run")
    p.add_argument("--bengali-model", type=Path, default=Path("models/bn-large.tzf.gz"))
    p.add_argument("--bengali-plain", default="bn-large")
    p.add_argument("--accuracy", help="Name of the optional large-model development decode")
    p.add_argument("--settings", type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--char-dir", type=Path)
    p.add_argument("--out", type=Path, default=Path("results/selection.json"))
    args = p.parse_args()
    if args.accuracy and (not args.settings or not args.tokenizer):
        p.error("--accuracy needs --settings and --tokenizer")
    freeze(args)
