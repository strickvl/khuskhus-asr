"""Replay both external FLEURS subsets and the mixed-language track using fixed predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import ltdi
import nepbench
from freeze import audio_hash
from rescore import sha256
from score import aligned, read, score

BASES = ("khuskhus", "khuskhus-lm", "khuskhus-accuracy")
SPOKEN = "khuskhus-spoken"
SELECTOR = "khuskhus-selector-v1"


def report(name: str) -> dict:
    return json.loads(Path(f"results/{name}.json").read_text())


def verified(split: str, original: dict, selected: dict, interviews: dict) -> dict:
    """Verify whole-set scores before slicing. Only the original predictions are used."""
    manifest = Path(f"data/manifests/{split}.jsonl")
    pins = report("selection")
    if (sha256(manifest) != pins["holdouts"][split] or audio_hash(manifest) != pins["audio"][split]
            or original["selection_sha256"] != sha256(Path("results/selection.json"))):
        raise ValueError(f"Different recordings or selection for {split}")
    refs = read(manifest)
    results = {name: original["results"][name] for name in BASES}
    results[SELECTOR] = selected["tests"][split][SELECTOR]
    results[SPOKEN] = interviews["tests"][split]["results"][SPOKEN]
    checked = {}
    for name, saved in results.items():
        path = Path("data/preds") / name / manifest.name
        pred = aligned(refs, path)
        current, _ = score(refs, pred)
        if (sha256(path) != saved["predictions_sha256"]
                or any(current[k] != saved[k] for k in ("words", "word_errors", "characters", "character_errors", "raw"))):
            raise ValueError(f"Unexpected {name} predictions for {split}")
        checked[name] = pred
    return checked


def compare(interviews: dict) -> dict:
    primary, mixed = report("test_fleurs"), report("test_nepbench")
    selected = report("selector-test")
    if (interviews["model_choice_sha256"] != sha256(Path("results/spoken-choice.json"))
            or selected["selector_sha256"] != sha256(Path("results/selector-frozen.json"))):
        raise ValueError("Check experimental models")
    read_preds = verified("test_fleurs", primary, selected, interviews)
    mix_preds = verified("test_nepbench", mixed, selected, interviews)
    read_refs = read(Path("data/manifests/test_fleurs.jsonl"))
    mix_refs = read(Path("data/manifests/test_nepbench.jsonl"))
    controls = report("nepbench-controls")
    if (sha256(nepbench.INVENTORY) != controls["inputs_sha256"]
            or nepbench.controls(mix_refs) != controls["results"]
            or controls["results"] != mixed["published_nepbench_v0"]):
        raise ValueError("Changed mixed-language benchmark")
    track = nepbench.fleurs_report(read_refs, {
        name: [p["hyp"] for p in preds] for name, preds in read_preds.items()
    })
    old = primary["nepbench_v0_fleurs"]
    if any(track[k] != old[k] for k in ("inputs_sha256", "matched_recordings", "published")):
        raise ValueError("Changed read-speech benchmark")
    expected, subset, _ = ltdi.test_references()
    if len(subset) != 334 or len(expected) != 726 or track["matched_recordings"] != 250:
        raise ValueError("Unexpected coverage")
    systems = {}
    for name in read_preds:
        path = Path("data/preds") / name
        hyps, digest = ltdi.predictions(path / "test_fleurs.jsonl", expected)
        small = ltdi.score(subset, hyps)
        bench = nepbench.metrics(mix_refs, mix_preds[name])
        if name in BASES and (
            old["results"][name] != track["results"][name]
            or mixed["results"][name]["nepbench_v0"] != bench
            or report("ltdi")["results"][name] != dict(small, predictions_sha256=digest)
        ):
            raise ValueError(f"Released protocol comparison changed for {name}")
        if name == SELECTOR and any(selected["overlapping_ltdi"][name][k] != v for k, v in small.items()):
            raise ValueError("Selector LTDI scores changed")
        systems[name] = {
            "test_fleurs_sha256": digest, "test_nepbench_sha256": sha256(path / "test_nepbench.jsonl"),
            "ltdi": small, "fleurs_ne": track["results"][name], "cs_conv": bench,
        }
    return {
        "note": "The two reading subsets overlap the same 726-clip test. The mixed-language track uses 300 lectures. Descriptive only.",
        "units": "LTDI gives percentages. NepASR-Bench v0 gives fractions for fleurs_ne and cs_conv.",
        "ltdi_revision": ltdi.LTDI, "test_tsv_sha256": ltdi.TEST_SHA,
        "ltdi_clips": len(subset), "fleurs_ne_inventory": track["inputs_sha256"],
        "cs_conv_inventory": controls["inputs_sha256"], "systems": systems,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new report path")
    data = compare(report("interviews"))
    with args.out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    for model, row in data["systems"].items():
        print(model, row["ltdi"]["wer"], round(row["fleurs_ne"]["wer"] * 100, 2),
              round(row["cs_conv"]["wer"] * 100, 2), row["cs_conv"]["en_tokens_matched"])
