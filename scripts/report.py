"""Recompute the aggregate comparisons from verified predictions, without exporting any text."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import nepbench
from final import generation, verify
from freeze import references
from partition import MAN
from rescore import sha256
from score import aligned, breakdown, compare, read, score

PRIMARY = "test_fleurs"
DOMAINS = ("dev_iv", "test_iv", "test_slr43", "test_slr54", "test_neptel", "test_pvspeech", nepbench.NAME)
SMALL = {"file": "khuskhus", "parent-file": "parent", "rescore": "khuskhus-lm",
         "parent-rescore": "parent-lm"}
LIVE = {"stream": "khuskhus-stream", "parent-stream": "parent-stream"}
GPU = "khuskhus-accuracy"


def plan(dataset: str, selection: dict) -> tuple[dict, list[str]]:
    """Use a fixed list per domain. An absent decode fails instead of losing a row."""
    needed = {mode: [name] for mode, name in SMALL.items()}
    if dataset == PRIMARY:
        needed.update({mode: [name] for mode, name in LIVE.items()})
        if "models/control-bn.tzf.gz" in selection["files"]:
            needed["bengali"] = ["control-bn"]
    if "accuracy" in selection["selection"] and dataset != "dev_iv":
        needed["accuracy"] = [GPU, GPU + "-beam"]
        if any(path.startswith(("models/khuskhus-accuracy/char/", "models/khuskhus-accuracy/adapter/"))
               for path in selection["files"]):
            needed["accuracy-control"] = ["control-accuracy-beam"]
    return needed, references(dataset)


def validate_outputs(dataset: str, needed: dict, selection_sha: str) -> dict:
    checked = {}
    for mode, names in needed.items():
        meta = json.loads(Path(f"results/verification/{mode}-{dataset}.json").read_text())
        if (meta["mode"] != mode or meta["selection_sha256"] != selection_sha
                or set(meta["predictions_sha256"]) != set(names)):
            raise ValueError(f"{mode}: wrong output inventory or frozen selection")
        for name in names:
            digest = sha256(Path(f"data/preds/{name}/{dataset}.jsonl"))
            if digest != meta["predictions_sha256"][name]:
                raise ValueError(f"Predictions changed after decoding: {dataset} {name}")
            checked[name] = digest
    return checked


def report(dataset: str, selection: dict, selection_sha: str) -> dict:
    manifest = MAN / (dataset + ".jsonl")
    verify(selection, [manifest])
    refs = read(manifest)
    needed, baselines = plan(dataset, selection)
    checked = validate_outputs(dataset, needed, selection_sha)
    controls = selection["reference_predictions"][dataset]
    if set(controls) != set(baselines):
        raise ValueError("Reference systems differ from the frozen comparison")
    checked.update(controls)
    if dataset == PRIMARY:
        original = json.loads(Path("results/primary-controls.json").read_text())
        if original["manifest_sha256"] != sha256(manifest):
            raise ValueError("Reference comparison used a different test manifest")
        for name in baselines:
            if checked[name] != original["results"][name]["predictions_sha256"]:
                raise ValueError(f"Original reference run changed: {name}")
    metrics, counts, outputs = {}, {}, {}
    for name in checked:
        path = Path("data/preds") / name / manifest.name
        pred = aligned(refs, path)
        digest = sha256(path)
        if digest != checked[name]:
            raise ValueError(f"Changed predictions for {name}")
        row, counts[name] = score(refs, pred)
        row["predictions_sha256"] = digest
        if dataset == PRIMARY:
            row["script"] = breakdown(refs, counts[name], "script")
        if dataset.endswith("_iv"):
            row["scenario"] = breakdown(refs, counts[name], "scenario")
        if dataset == nepbench.NAME:
            row["nepbench_v0"] = nepbench.metrics(refs, pred)
        metrics[name] = row
        outputs[name] = [p["hyp"] for p in pred]
    if outputs["parent"] != outputs["tiny-ne"]:
        raise ValueError("The parent file decoder did not reproduce the original transcripts")
    results = dict(manifest=dataset, manifest_sha256=sha256(manifest), selection_sha256=selection_sha,
                   results=metrics)
    for mode in ("accuracy", "accuracy-control"):
        if mode in needed:
            names = needed[mode]
            spec = selection["selection"]["accuracy"]["fit"]["settings"]["recognizer"]
            audit = generation(manifest, names[-1], names[0] if len(names) == 2 else None, spec)
            saved = json.loads(Path(f"results/verification/{mode}-{dataset}.json").read_text())
            if saved["generation"] != audit:
                raise ValueError("Beam completeness counts changed after decoding")
            metrics[names[-1]]["generation"] = audit
    if dataset == nepbench.NAME:
        original = json.loads(Path("results/nepbench-controls.json").read_text())
        if (original["manifest_sha256"] != results["manifest_sha256"]
                or original["inputs_sha256"] != sha256(nepbench.INVENTORY)
                or original["results"] != nepbench.controls(refs)):
            raise ValueError("Changed external code-switch references or controls")
        results["published_nepbench_v0"] = original["results"]
    if dataset == PRIMARY:
        results["nepbench_v0_fleurs"] = nepbench.fleurs_report(refs, outputs)
        results["parent_stream_changed_finals"] = sum(
            a != b for a, b in zip(outputs["parent-stream"], outputs["tiny-ne-stream"], strict=True))
        pairs = [
            ("khuskhus", "parent"), ("khuskhus", "shrota-web-beam"),
            ("khuskhus-stream", "parent-stream"), ("khuskhus-stream", "khuskhus"),
            ("khuskhus-lm", "parent-lm"), ("khuskhus-lm", "khuskhus"),
            ("khuskhus-lm", "shrota-web-beam"), ("khuskhus-lm", "omni-hf-base"),
            ("khuskhus-lm", "canary-int8"),
        ]
        if "bengali" in needed:
            pairs.append(("khuskhus", "control-bn"))
        if "accuracy" in needed:
            pairs.extend((GPU, b) for b in ("omni-hf-base", "omni-7b-v2", GPU + "-beam", "canary-int8", "khuskhus-lm"))
        if "accuracy-control" in needed:
            pairs.extend([(GPU, "control-accuracy-beam"), (GPU + "-beam", "control-accuracy-beam")])
        results["paired"] = [dict(first=a, second=b, **compare(refs, counts[a], counts[b])) for a, b in pairs]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", choices=[PRIMARY, *DOMAINS], nargs="+")
    args = parser.parse_args()
    lock = Path("results/selection.json")
    digest = sha256(lock)
    selection = json.loads(lock.read_text())
    for dataset in args.datasets:
        info = report(dataset, selection, digest)
        if sha256(lock) != digest:
            raise ValueError("Selection changed during reporting")
        dst = Path("results") / (dataset + ".json")
        dst.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
        print(dst, "verified", len(info["results"]), "systems")
        if dataset == PRIMARY:
            subprocess.run([sys.executable, "scripts/ltdi.py", *info["results"], "--out", "results/ltdi.json"],
                           check=True, stdout=subprocess.DEVNULL)
            ltdi = json.loads(Path("results/ltdi.json").read_text())
            for name, row in info["results"].items():
                if row["predictions_sha256"] != ltdi["results"][name]["predictions_sha256"]:
                    raise ValueError(f"{name}: LTDI and primary outputs differ")


if __name__ == "__main__":
    main()
