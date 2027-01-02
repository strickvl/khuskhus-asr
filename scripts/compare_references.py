"""Compare frozen outputs with AI Lab's published predictions on the same Nepali FLEURS recordings."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from check_protocols import SELECTOR, report, verified
from nepali import normalize
from rescore import sha256
from score import compare, errors, rates, read

DATASET = "ailabpvtltd/nepali-english-codemix-asr-test-outputs"
REVISION = "04c18168d1ebd9daabc3af04fe3db091fccf0d6d"
PARQUET = "c5be816f24c1abe87dabd9ce977cbb30613b275ec66b00406ebad6b04641e942"
SOURCE = Path("data/selector/ai-fleurs/fleurs.parquet")
SPLIT = "test_fleurs"
MANIFEST = Path(f"data/manifests/{SPLIT}.jsonl")
# Published WER on original and rewritten references at the pinned revision.
PUBLISHED = {
    "sravaani_zeroshot": (22.6, 30.0),
    "sravaani_finetuned_6ep": (31.1, 23.4),
    "sravaani_finetuned_12ep": (31.4, 24.0),
    "whisper_zeroshot": (88.4, 87.9),
    "whisper_finetuned": (36.9, 29.0),
    "indicconformer_zeroshot": (22.2, 29.1),
    "indicconformer_finetuned": (32.2, 26.4),
}


def matched_audio(path: Path, payload: bytes) -> int:
    """The public Parquet uses truncated int16, while the project uses the float WAV."""
    source, rate = sf.read(path, dtype="float32")
    other, other_rate = sf.read(io.BytesIO(payload), dtype="int16")
    if (rate != 16000 or rate != other_rate or source.ndim != 1 or source.shape != other.shape
            or not len(source) or not np.isfinite(source).all() or np.max(np.abs(source)) > 1
            or not np.array_equal(np.trunc(source * 32767).astype("<i2"), other)):
        raise ValueError("An external example is not the expected recording")
    return len(source)


def align(refs: list[dict], external: list[dict]) -> list[int]:
    """Never use reference text to choose a recording."""
    index = {r["filename"]: i for i, r in enumerate(refs)}
    if (len(index) != len(refs) or len({r["fleurs_file"] for r in external}) != len(external)
            or len({r["id"] for r in external}) != len(external)):
        raise ValueError("Repeated filename or ID")
    indices = []
    for row in external:
        if row["fleurs_file"] not in index:
            raise ValueError("Unmatched filename")
        i = index[row["fleurs_file"]]
        if refs[i]["duration"] != row["duration_s"]:
            raise ValueError("Recording duration changed")
        indices.append(i)
    return indices


def load_external(path: Path, refs: list[dict], pilot: bool) -> tuple[list[dict], list[int]]:
    import pyarrow.parquet as pq

    if sha256(path) != PARQUET:
        raise ValueError("Unexpected AI Lab table")
    by_name = {r["filename"]: r for r in refs}
    data = pq.ParquetFile(path)
    if data.metadata.num_rows != 586:
        raise ValueError("Expected 586 rows")
    examples = []
    for batch in data.iter_batches(batch_size=8, use_threads=False):
        for row in batch.to_pylist():
            audio = row.pop("audio")
            original = by_name[row["fleurs_file"]]
            size = matched_audio(Path(original["audio"]), audio["bytes"])
            if size / 16000 != row["duration_s"] or not all(
                isinstance(row[k], str) for k in ("reference", "reference_codemixed", *PUBLISHED)
            ):
                raise ValueError("Invalid public reference or output")
            examples.append(row)
        if pilot:
            break
    if len(examples) != (8 if pilot else 586) or sha256(path) != PARQUET:
        raise ValueError("Incomplete or changed input")
    return examples, align(refs, examples)


def evaluate(prompts: list[dict], labels: list[str], outputs: dict[str, list[str]]) -> dict:
    """Keep predictions fixed. Change only the reference used to compute distances."""
    if len(prompts) != len(labels) or not all(map(normalize, labels)):
        raise ValueError("Missing or empty reference")
    metrics = {}
    counts = {}
    for system, texts in outputs.items():
        counts[system] = np.asarray([
            errors(normalize(label), normalize(text))
            for label, text in zip(labels, texts, strict=True)
        ])
        metrics[system] = {**rates(counts[system].sum(0)), "empty": sum(not normalize(t) for t in texts)}
    paired = {}
    for a, b in (
        (SELECTOR, "khuskhus-accuracy"), (SELECTOR, "sravaani_zeroshot"),
        (SELECTOR, "indicconformer_zeroshot"), ("khuskhus-lm", "khuskhus"),
    ):
        paired[f"{a}_minus_{b}"] = compare(prompts, counts[a], counts[b])
    return {"results": metrics, "paired_by_prompt": paired}


def check(path: Path, pilot: bool) -> dict:
    if sha256(MANIFEST) != report("selection")["holdouts"][SPLIT]:
        raise ValueError("Unexpected reference inventory")
    refs = read(MANIFEST)
    rows, indices = load_external(path, refs, pilot)
    prompts = [refs[i] for i in indices]
    digit_free = {i for i, r in enumerate(refs) if not any(c.isdecimal() for c in r["text"])}
    if set(indices) - digit_free:
        raise ValueError("Expected only recordings without decimal digits")
    frozen = verified(SPLIT, report(SPLIT), report("selector-test"), report("interviews"))
    outputs = {k: [predictions[i]["hyp"] for i in indices] for k, predictions in frozen.items()}
    predictions = {k: sha256(Path("data/preds") / k / MANIFEST.name) for k in frozen}
    external = {k: [row[k] for row in rows] for k in PUBLISHED}
    outputs.update(external)
    original = [row["text"] for row in prompts]
    ordinary = [row["reference"] for row in rows]
    mixed = [row["reference_codemixed"] for row in rows]
    different = [(normalize(a), normalize(b)) for a, b in zip(original, ordinary, strict=True)
                 if normalize(a) != normalize(b)]
    controls = {}
    for name, texts in external.items():
        measured = []
        for labels in (ordinary, mixed):
            raw = [errors(a, b) for a, b in zip(labels, texts, strict=True)]
            measured.append(rates(np.sum(raw, axis=0))["wer"])
        controls[name] = {"published": PUBLISHED[name], "from_supplied_strings": measured}
    return {
        "dataset": DATASET, "revision": REVISION, "parquet_sha256": PARQUET, "pilot": pilot,
        "manifest_sha256": sha256(MANIFEST), "predictions_sha256": predictions,
        "filenames_sha256": hashlib.sha256("\n".join(r["filename"] for r in prompts).encode()).hexdigest(),
        "audio": "Exact after scaling the public float samples by 32767 and truncating to signed PCM16.",
        "clips": len(rows), "prompts": len({r["group"] for r in prompts}),
        "samples": sum(round(r["duration"] * 16000) for r in prompts),
        "full_test_without_decimal_digits": len(digit_free),
        "unmatched_digit_free_prompts": len({refs[i]["group"] for i in digit_free - set(indices)}),
        "ordinary_different_raw": sum(a != b for a, b in zip(original, ordinary, strict=True)),
        "ordinary_different_normalized": len(different),
        "ordinary_spacing_only": sum(a.replace(" ", "") == b.replace(" ", "") for a, b in different),
        "changed_by_rewrite": sum(a != b for a, b in zip(ordinary, mixed, strict=True)),
        "publisher_control_order": ["ordinary", "rewritten"],
        "publisher_controls": controls,
        "project_normalization": {
            name: evaluate(prompts, labels, outputs)
            for name, labels in (("project", original), ("ordinary", ordinary), ("rewritten", mixed))
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--pilot", action="store_true", help="Check just the first eight external recordings")
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    if opt.out.exists():
        parser.error("Choose a new report path")
    data = check(opt.source, opt.pilot)
    with opt.out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    print("Audio matched", data["clips"], "recordings and", data["samples"], "samples")
    if not opt.pilot:
        for name, measures in data["publisher_controls"].items():
            print(name, measures["published"], [round(w, 1) for w in measures["from_supplied_strings"]])
        by_label = data["project_normalization"]
        for name in by_label["project"]["results"]:
            print(name, *[round(v["results"][name]["wer"], 3) for v in by_label.values()])
