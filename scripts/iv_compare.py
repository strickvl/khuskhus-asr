"""Repeat a paired IndicVoices score with speakers linked across recordings."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from rescore import sha256
from score import aligned, breakdown, compare, rates, read, score


def components(rows: list[dict]) -> dict[str, int]:
    """Two speakers sharing any recording stay together, including transitive links."""
    recordings = defaultdict(set)
    for row in rows:
        recordings[row["group"]].add(row["speaker"])
    groups = list(recordings.values())
    for speaker in dict.fromkeys(r["speaker"] for r in rows):
        shared = [g for g in groups if speaker in g]
        groups = [g for g in groups if speaker not in g] + [set.union(*shared)]
    # Same deterministic order as the interview language model calibration.
    ordered = sorted(groups, key=lambda group: hashlib.sha256(
        ("kk_speech_v1/" + ",".join(sorted(group))).encode()
    ).digest())
    return {s: i for i, group in enumerate(ordered) for s in group}


def paired(rows: list[dict], before, after) -> dict:
    by_speaker = components(rows)
    clustered = [dict(r, group=by_speaker[r["speaker"]]) for r in rows]
    changes = defaultdict(int)
    for row, left, right in zip(clustered, before, after, strict=True):
        changes[row["group"]] += int(left[0] - right[0])
    result = compare(clustered, after, before)
    if result["delta_wer_pp"] != compare(rows, after, before)["delta_wer_pp"]:
        raise ValueError("Reclustering changed the point estimate")
    return {
        **result,
        "improved": sum(n > 0 for n in changes.values()),
        "worsened": sum(n < 0 for n in changes.values()),
        "tied": sum(n == 0 for n in changes.values()),
        "net_word_savings_by_component": [changes[k] for k in sorted(changes)],
    }


def dev_parts(rows: list[dict]) -> dict[str, list[int]]:
    """Recreate the interview experiment's two halves without splitting a conversation."""
    groups = components(rows)
    if len(set(groups.values())) != 14:
        raise ValueError("Expected 14 connected groups in IndicVoices development")
    fit, check = [], []
    for i, row in enumerate(rows):
        (fit if groups[row["speaker"]] < 7 else check).append(i)
    for key in ("speaker", "group", "pcm_sha256", "id"):
        if {rows[i][key] for i in fit} & {rows[i][key] for i in check}:
            raise ValueError(f"{key} overlap across interview speaker groups")
    return {"calibration": fit, "check": check}


def audit(path: Path) -> dict:
    """Check all saved decisions and raw and normalized counts before regrouping."""
    data = json.loads(path.read_text())
    first, split = data["first"], data["manifest"]
    if split not in ("dev_iv", "test_iv") or first not in data["results"]:
        raise ValueError("Expected a paired IndicVoices report from score.py")
    pins = json.loads(Path("results/selection.json").read_text())
    manifest = Path("data/manifests") / f"{split}.jsonl"
    if not sha256(manifest) == pins["holdouts"][split] == data["manifest_sha256"]:
        raise ValueError("Manifest changed")
    refs = read(manifest)
    results, counts = {}, {}
    for name, previous in data["results"].items():
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValueError("Expected a local prediction directory name")
        pred = Path("data/preds") / name / manifest.name
        if sha256(pred) != previous["predictions_sha256"]:
            raise ValueError(f"Different {name} predictions")
        current, counts[name] = score(refs, aligned(refs, pred))
        if any(previous.get(k) != v for k, v in current.items()):
            raise ValueError(f"Different {name} counts")
        results[name] = {
            "predictions_sha256": previous["predictions_sha256"],
            "wer": current["wer"], "cer": current["cer"], "word_errors": current["word_errors"],
            "empty": current["empty"], "scenario": breakdown(refs, counts[name], "scenario"),
        }
    for name, old in counts.items():
        if name != first:
            results[name]["first_minus_this"] = paired(refs, old, counts[first])
    report = {
        "manifest_sha256": sha256(manifest), "report_sha256": sha256(path), "clips": len(refs),
        "recording_groups": len({r["group"] for r in refs}),
        "speakers": len({r["speaker"] for r in refs}),
        "components": len(set(components(refs).values())),
        "first": first, "results": results,
    }
    if split == "dev_iv":
        for part, indices in dev_parts(refs).items():
            subset = [refs[i] for i in indices]
            report[part] = {"clips": len(subset), "results": {}}
            for name, all_counts in counts.items():
                selected = all_counts[indices]
                item = rates(selected.sum(0))
                item["scenario"] = breakdown(subset, selected, "scenario")
                if name != first:
                    item["first_minus_this"] = paired(subset, selected, counts[first][indices])
                report[part]["results"][name] = item
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired_report", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.paired_report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(args.out, report["speakers"], "speakers in", report["components"], "connected groups")
