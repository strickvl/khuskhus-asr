"""Replay the exploratory development grid. No test manifests or test scores are read."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from rescore import sha256
from selector import LOCK, comparisons, evaluate, fit, fit_risk
from selector_final import TRAIN, check, qualifies, render
from selector_fit import describe, sources, train_dev

TRIALS = (
    "pilot-base", "pilot-ac", "pilot-context", "pilot-gemma", "pilot-whisper",
    "extended-text", "extended-whisper", "extended-indic", "extended-style",
    "trees-small", "trees-all",
)
PILOT = [f"train-{k}-{i}" for k in ("pilot", "challenge") for i in range(2)]
CTC = ["ctc_logp", "ctc_rate", "ctc_we", "ctc_ce", "ctc_joined"]
STYLE = ["style_char", "style_bpe"]
LANGUAGE = ["lm_medium", "lm_reverse", "lm_wide"]
COMBINATIONS = (CTC[:1], CTC[:1] + STYLE, CTC, LANGUAGE, CTC + STYLE, CTC[:1] + STYLE + LANGUAGE)
FROZEN = Path("results/selector-frozen.json")


def earlier(folder: Path) -> dict:
    """Summarize previously saved development sweeps, including unsuccessful trials."""
    reports = {}
    for trial in TRIALS:
        path = folder / f"{trial}.json"
        data = json.loads(path.read_text())
        if data["frozen_baseline_sha256"] != sha256(LOCK):
            raise ValueError(f"{trial} used different baseline artifacts")
        if "variants" in data:
            rows = {name: v["dev"] for name, v in data["variants"].items()}
        else:
            rows = {"tree": data["dev"]}
        if any(v["n"] != 305 or v["words"] != 5216 or v["word_errors"] + v["saved"] != 912
               for v in rows.values()):
            raise ValueError(f"{trial} has inconsistent development counts")
        reports[trial] = {
            "sha256": sha256(path), "features": data["feature_sets"], "training": list(data["train"]),
            "dev_word_errors": {name: v["word_errors"] for name, v in rows.items()},
        }
    return reports


def replay() -> dict:
    """Report each fitted method, including the combinations that lost to the release."""
    locked = json.loads(FROZEN.read_text())
    check(locked)
    report = {"selector_sha256": sha256(FROZEN), "comparisons": []}
    for group, splits in (("all", PILOT + TRAIN), ("transfer", TRAIN)):
        train, dev = train_dev(splits, ("base", "indic", "style", "language"))
        report[group] = {"training": describe(train), "sources": sources(train), "splits": splits}
        report["development"] = describe(dev)
        pairs = comparisons(train, focus=.5)
        for cols in COMBINATIONS:
            fits = {
                "pair": fit(train.names, pairs, cols, penalty=.03, prior=.5),
                "risk": fit_risk(train, cols, penalty=.03),
                "conservative": fit_risk(train, cols, penalty=.2),
            }
            for method, weights in fits.items():
                result = evaluate(dev, weights, interval=False)
                selected = (group == "transfer" and method == "pair" and cols == locked["fitting"]["columns"])
                if selected:
                    payload = render(dev, weights)
                    if hashlib.sha256(payload).hexdigest() != locked["development_predictions_sha256"]:
                        raise ValueError("Selected fit changed development transcripts")
                report["comparisons"].append({
                    "training": group, "features": cols, "method": method,
                    "training_word_errors": evaluate(train, weights, interval=False)["word_errors"],
                    **{k: result[k] for k in ("word_errors", "character_errors", "fold_savings")},
                    "met_threshold": qualifies(result), "selected": selected,
                })
    if sum(r["selected"] for r in report["comparisons"]) != 1:
        raise ValueError("Missing or repeated selected recipe")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--earlier", type=Path, help="Optional directory of the eleven earlier development logs")
    args = parser.parse_args()
    data = replay()
    if args.earlier:
        data["earlier"] = earlier(args.earlier)
    with args.out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
