"""Freeze one selector, then apply that exact rule to complete held-out choices."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from rescore import sha256
from selector import DEV, LOCK, WORK, comparisons, evaluate, fit, load, predict
from selector_fit import train_dev

NAME = "khuskhus-selector-v1"
TRAIN = ["train-transfer-0", "train-transfer-1"]
FEATURES = ("base", "style", "indic")
COLUMNS = ["ctc_logp", "style_char", "style_bpe"]
TESTS = ("test_fleurs", "test_pvspeech", "test_slr43", "test_slr54",
         "test_neptel", "test_iv", "test_nepbench")
CODE = ("selector", "selector_features", "selector_fit", "selector_data", "selector_indic",
        "selector_ctc", "selector_style", "selector_acoustic", "selector_final",
        "score", "nepali", "ltdi", "rescore", "language_model", "view_pool", "omni", "adapt_lm")
FROZEN = WORK / "frozen.json"


def code() -> dict:
    return {f"scripts/{k}.py": sha256(Path(f"scripts/{k}.py")) for k in CODE}


def inventory() -> dict:
    """Hash inputs and the already released predictions, without computing new scores."""
    result = {}
    for split in TESTS:
        beam = Path(f"data/nbest/khuskhus-accuracy-beam/{split}.jsonl")
        original = Path(f"data/preds/khuskhus-accuracy/{split}.jsonl")
        digest = sha256(original)
        published = json.loads(Path(f"results/{split}.json").read_text())
        if digest != published["results"]["khuskhus-accuracy"]["predictions_sha256"]:
            raise ValueError(f"{split} predictions changed")
        result[split] = {"nbest_sha256": sha256(beam), "released_sha256": digest}
    return result


def inputs(split: str) -> dict:
    data = {}
    for kind in FEATURES:
        path = WORK / kind / f"{split}.meta.json"
        meta = json.loads(path.read_text())
        name = "features" if kind == "base" else kind
        if meta["source_sha256"] != sha256(Path(f"scripts/selector_{name}.py")):
            raise ValueError(f"Different {kind} implementation")
        data[kind] = meta
    if data["indic"]["ctc_sha256"] != sha256(Path("scripts/selector_ctc.py")):
        raise ValueError("CTC recurrence changed")
    if data["style"]["base_sha256"] != data["base"]["features_sha256"]:
        raise ValueError("Style and released scores disagree on their inputs")
    if split in TESTS or split == DEV:
        audio = json.loads(LOCK.read_text())["audio"][split]
        if data["indic"]["audio_sha256"] != audio:
            raise ValueError("Incorrect held-out audio")
    models = {"published": data["base"]["models"], "style": data["style"]["models"],
              "indic": data["indic"]["model_sha256"], "indic_revision": data["indic"]["revision"]}
    return {"models": models, "manifest_sha256": data["base"]["manifest_sha256"],
            "nbest_sha256": data["base"]["nbest_sha256"], "neutral": data["indic"]["neutral"],
            "features": {k: m["features_sha256"] for k, m in data.items()}}


def render(dataset, weights) -> bytes:
    hypotheses = predict(dataset, weights)
    return "".join(json.dumps({"id": r.ref["id"], "hyp": h}, ensure_ascii=False) + "\n"
                   for r, h in zip(dataset.clips, hypotheses, strict=True)).encode()


def qualifies(report: dict) -> bool:
    return report["saved"] >= 11 and sum(n > 0 for n in report["fold_savings"]) >= 3


def freeze() -> dict:
    inventory = json.loads((WORK / "inventory.json").read_text())
    if set(inventory) != set(TESTS):
        raise ValueError("Need the complete planned evaluation inventory")
    training, dev = train_dev(TRAIN, FEATURES)
    weights = fit(training.names, comparisons(training, focus=.5), COLUMNS, penalty=.03, prior=.5)
    metadata = {k: inputs(k) for k in [*TRAIN, DEV]}
    models = metadata[DEV]["models"]
    if any(item["models"] != models for item in metadata.values()):
        raise ValueError("Different text or acoustic checkpoints")
    for item in metadata.values():
        del item["models"]
    report = evaluate(dev, weights)
    if report["word_errors"] + report["saved"] != 912 or not qualifies(report):
        raise ValueError("Development gate failed")
    payload = render(dev, weights)
    if payload != render(load(DEV, FEATURES, labeled=False), weights):
        raise ValueError("Label-free development replay changed the choices")
    return {
        "utc": datetime.now(timezone.utc).isoformat(), "name": NAME,
        "release_sha256": sha256(LOCK), "code": code(), "models": models,
        "fitting": {"train": TRAIN, "columns": COLUMNS, "method": "pairwise logistic",
                    "focus": .5, "penalty": .03, "prior": .5, "n": len(training.clips)},
        "weights": weights, "inputs": metadata, "development": report,
        "development_predictions_sha256": hashlib.sha256(payload).hexdigest(),
        "primary": "test_fleurs", "overlapping_comparison": "LTDI cap60min_clipcap_nogloss",
        "descriptive_only": list(TESTS[1:]), "test_inputs": inventory,
    }


def check(lock: dict) -> None:
    if lock["code"] != code() or lock["release_sha256"] != sha256(LOCK):
        raise ValueError("Selector source or released baseline changed")
    if not qualifies(lock["development"]) or set(lock["weights"]) != {"baseline", *COLUMNS}:
        raise ValueError("Invalid frozen candidate")


def apply(split: str, expected: str) -> None:
    if sha256(FROZEN) != expected:
        raise ValueError("Use the pre-test selector fingerprint")
    lock = json.loads(FROZEN.read_text())
    check(lock)
    data = load(split, FEATURES, labeled=False)
    info = inputs(split)
    if info.pop("models") != lock["models"]:
        raise ValueError("Unexpected checkpoint")
    payload = render(data, lock["weights"])
    if split == DEV:
        if (info != lock["inputs"][DEV]
                or hashlib.sha256(payload).hexdigest() != lock["development_predictions_sha256"]):
            raise ValueError("Development replay failed")
    else:
        fixed = lock["test_inputs"][split]
        published = Path(f"data/preds/khuskhus-accuracy/{split}.jsonl")
        if info["nbest_sha256"] != fixed["nbest_sha256"] or sha256(published) != fixed["released_sha256"]:
            raise ValueError("Unexpected test inputs")
    target = Path("data/preds") / NAME / (split + ".jsonl")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.read_bytes() != payload:
        raise ValueError("A different prediction file already exists")
    if not target.exists():
        target.write_bytes(payload)
    print(target, sha256(target), len(data.clips), "neutral CTC", info["neutral"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["inventory", "freeze", "apply"])
    p.add_argument("--split", choices=[DEV, *TESTS])
    p.add_argument("--sha256")
    args = p.parse_args()
    if args.command == "apply":
        if not (args.split and args.sha256):
            p.error("Supply --split and --sha256")
        apply(args.split, args.sha256)
    else:
        obj = freeze() if args.command == "freeze" else inventory()
        out = FROZEN if args.command == "freeze" else WORK / "inventory.json"
        with out.open("x") as f:
            json.dump(obj, f, indent=2, allow_nan=False)
            f.write("\n")
        print(out, sha256(out))
