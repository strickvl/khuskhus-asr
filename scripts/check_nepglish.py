"""Audit one fixed train-only mixed-speech run and the speaker kept out of it."""
from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
from collections import Counter
from pathlib import Path

from check_cuts import verified_clip
from freeze import audio_hash
from nepali import normalize
from partition import MAN, digest
from podcast_report import latin, latin_overlap
from prepare_nepglish import (
    BASE,
    DEV,
    INPUTS,
    RESERVED,
    REVISION,
    label_hash,
    reserved_rows,
)
from rescore import sha256
from sampler_coverage import verify_consumption
from score import aligned, read, score
from transcribe import DEFAULT_BIN, DEFAULT_MODEL, DEFAULT_VAD

CUTS = BASE / "cuts"
ORIGINAL = Path("exp/mwer-ref/final.pt")
INITIAL_SHA = "dec35b818c6b63c81f1df0b2a60342e4ef56d8194c0e882c2e9413c269976922"
CONTROL_SHA = "45fb64b54132ad3aa74eae5d20a6fe0aaf48a39e5f952781ec60b4128ac49cbc"
ADAPTED = Path("models/selector-nepglish-800.tzf.gz")
PLAIN = MAN / "dev_fleurs.jsonl"
RUN = Path("exp/selector-nepglish-800")


def exposed_words(plan: dict) -> set[str]:
    """Track only spellings in actual updates, even when some examples were never drawn."""
    import hashlib
    import random
    from itertools import islice

    import numpy as np
    from sampler_coverage import batch_bytes
    from train_nepali import make_dataloaders, torch

    known = set()
    for rank in range(plan["ranks"]):
        seed = plan["seed"] + rank
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        loader, _ = make_dataloaders(CUTS / "mix.json", CUTS / "valid.jsonl.gz", rank,
                                     plan["ranks"], plan["duration"], 5, plan["seed"], quadratic_duration=30)
        stream = hashlib.sha256()
        observed = set()
        for batch in islice(iter(loader.sampler), plan["steps"]):
            stream.update(batch_bytes([cut.recording.id for cut in batch]))
            for cut in batch:
                if cut.recording.id not in observed:
                    known.update(latin(cut.supervisions[0].text))
                    observed.add(cut.recording.id)
        if stream.hexdigest() != plan["batch_ids_sha256"][rank]:
            raise ValueError("Sampler replay did not reproduce optimizer inputs")
    return known


def verify_inputs() -> dict:
    audit = json.loads((CUTS / "audit.json").read_text())
    original = json.loads(Path("data/selector/cycle-audit.json").read_text())
    release = json.loads(Path("results/selection.json").read_text())
    if (audit["source_revision"] != REVISION or audit["training_inputs"] != INPUTS
            or audit["dev_sha256"] != sha256(DEV) or audit["mix_sha256"] != sha256(CUTS / "mix.json")
            or audit["reserved_speaker"] != RESERVED or sha256(DEFAULT_MODEL) != CONTROL_SHA
            or sha256(ORIGINAL) != INITIAL_SHA or original["holdouts"] != release["holdouts"]
            or sum(r["clips"] for r in original["inputs"].values()) != 360933):
        raise ValueError("Check original and new training files")
    for path, pin in {**original["training_files"], **audit["cut_files"]}.items():
        if sha256(Path(path)) != pin:
            raise ValueError(f"{path} changed")
    for name, pin in release["holdouts"].items():
        if sha256(MAN / f"{name}.jsonl") != pin:
            raise ValueError("Different reserved set")
    return audit


def verify_cuts(workers: int) -> dict:
    audit = verify_inputs()
    dev = read(DEV)
    if (len(dev) != 625 or {r["speaker"] for r in dev} != {RESERVED}
            or any(digest(r) != r["pcm_sha256"] for r in dev)):
        raise ValueError("Changed development speaker")
    ids, audio, prompts = reserved_rows(dev)
    counts = {}
    with mp.Pool(workers) as pool:
        for name in ("valid", "mixed", "replay"):
            count = 0
            with gzip.open(CUTS / f"{name}.jsonl.gz", "rt") as f:
                for uid, pcm, _, text, speaker in pool.imap(verified_clip, f, chunksize=48):
                    h = label_hash(text)
                    if uid in ids or pcm in audio or h in prompts or speaker == RESERVED:
                        raise ValueError("Found reserved speaker, audio, prompt or identifier")
                    ids.add(uid)
                    audio.add(pcm)
                    prompts.add(h)
                    count += 1
            if count != audit["sources"][name]["clips"]:
                raise ValueError("Unexpected number of clips")
            counts[name] = count
    return {"checked": counts, "dev_audio_sha256": audio_hash(DEV), "audit_sha256": sha256(CUTS / "audit.json")}


def freeze() -> dict:
    audit = verify_inputs()
    checked = json.loads((BASE / "verified-cuts.json").read_text())
    plan = json.loads((BASE / "sampling-800.json").read_text())
    if (plan["steps"] != 800 or plan["mix_sha256"] != audit["mix_sha256"]
            or checked["audit_sha256"] != sha256(CUTS / "audit.json")):
        raise ValueError("Check the fixed experiment settings")
    exposure = verify_consumption(plan, RUN)
    if exposure != json.loads((RUN / "exposure.json").read_text()):
        raise ValueError("Optimizer records differ")
    return {
        "model": sha256(ADAPTED), "parent": sha256(ORIGINAL),
        "checkpoint": sha256(RUN / "checkpoint-800.pt"), "exposure": sha256(RUN / "exposure.json"),
        "sampling": sha256(BASE / "sampling-800.json"), "audit": checked["audit_sha256"],
        "dev_audio": audio_hash(DEV), "read_audio": audio_hash(PLAIN),
        "decoder": sha256(DEFAULT_BIN), "voice_detector": sha256(DEFAULT_VAD),
        "vocabulary": audit["tokenizer_sha256"],
    }


def check_original(workers: int) -> dict:
    verify_inputs()
    dev = read(DEV)
    held_audio = {r["pcm_sha256"] for r in dev}
    held_text = {normalize(r["text"]) for r in dev}
    audio, prompts = set(), set()
    prior = json.loads(Path("data/selector/cycle-audit.json").read_text())["inputs"]
    with mp.Pool(workers) as pool:
        for name, expected in prior.items():
            n = 0
            with gzip.open(Path("data/cuts/extend") / f"{name}.jsonl.gz", "rt") as f:
                for _, pcm, _, text, _ in pool.imap(verified_clip, f, chunksize=48):
                    if pcm in held_audio:
                        audio.add(pcm)
                    if text in held_text:
                        prompts.add(text)
                    n += 1
            if n != expected["clips"]:
                raise ValueError("Check original training inventory")
            print("Checked", name, n, flush=True)
    return {
        "original_clips": sum(row["clips"] for row in prior.values()), "dev_sha256": sha256(DEV),
        "matching_recordings": len(audio),
        "matching_prompt_clips": sum(normalize(r["text"]) in prompts for r in dev),
    }


def spelling(refs: list[dict], preds: list[dict], known: set[str]) -> dict:
    total, recovered = Counter(), Counter()
    for ref, out in zip(refs, preds, strict=True):
        target, got = latin(ref["text"]), latin(out["hyp"])
        for word, n in target.items():
            kind = "seen_in_update" if word in known else "absent_from_update"
            total[kind] += n
            recovered[kind] += min(n, got[word])
    result = latin_overlap(refs, preds)
    if recovered.total() != result["matched_within_clip"] or total.total() != result["reference"]:
        raise ValueError("Latin spelling totals disagree")
    return {**result, "by_spelling": {k: {"reference": n, "matches": recovered[k]} for k, n in total.items()}}


def evaluate(manifest: Path, known: set[str]) -> dict:
    refs = read(manifest)
    prior = json.loads((BASE / f"{manifest.stem}-scores.json").read_text())
    if prior["manifest_sha256"] != sha256(manifest):
        raise ValueError("Different score inputs")
    results = {}
    for name, model in (("ng-original", DEFAULT_MODEL), ("ng-updated", ADAPTED)):
        path = Path("data/preds") / name / manifest.name
        meta = json.loads(path.with_suffix(".run.json").read_text())
        pins = {"manifest_sha256": sha256(manifest), "binary_sha256": sha256(DEFAULT_BIN),
                "sha256": sha256(model), "vad_sha256": sha256(DEFAULT_VAD), "mode": "file",
                "beam": 4, "threads": 4, "n": len(refs), "predictions_sha256": sha256(path)}
        if "rescorer" in meta or any(meta[k] != v for k, v in pins.items()):
            raise ValueError("Changed recognizer or prediction file")
        preds = aligned(refs, path)
        result, _ = score(refs, preds)
        prev = prior["results"][name]
        if prev["predictions_sha256"] != sha256(path) or any(prev[k] != v for k, v in result.items()):
            raise ValueError("Score totals differ")
        results[name] = {**result, **pins, "latin": spelling(refs, preds, known)}
    return results


def report() -> dict:
    audit = verify_inputs()
    cuts = json.loads((BASE / "verified-cuts.json").read_text())
    overlap = json.loads((BASE / "overlap.json").read_text())
    locked = json.loads((BASE / "lock.json").read_text())
    if (locked != freeze() or overlap["dev_sha256"] != sha256(DEV)
            or locked["dev_audio"] != cuts["dev_audio_sha256"]
            or locked["read_audio"] != audio_hash(PLAIN)
            or locked["read_audio"] != json.loads(Path("results/selection.json").read_text())["audio"]["dev_fleurs"]):
        raise ValueError("Unexpected evaluation inputs")
    plan = json.loads((BASE / "sampling-800.json").read_text())
    exposure = json.loads((RUN / "exposure.json").read_text())
    known = exposed_words(plan)
    mixed, plain = [evaluate(m, known) for m in (DEV, PLAIN)]
    saved = mixed["ng-original"]["wer"] - mixed["ng-updated"]["wer"]
    cost = plain["ng-updated"]["wer"] - plain["ng-original"]["wer"]
    script = mixed["ng-updated"]["latin"]
    recovery = script["matched_within_clip"] / script["reference"]
    return {
        "inputs": audit, "verified": cuts, "overlap": overlap, "frozen": locked, "exposure": exposure,
        "reserved_training_speaker": mixed, "dev_fleurs": plain, "mixed_improvement_pp": saved,
        "read_cost_pp": cost, "latin_recall": recovery, "meets_targets": saved >= 3 and cost <= .5 and recovery >= .1,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("verify", "overlap", "freeze", "report"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.stage == "verify":
        name, result = "verified-cuts", verify_cuts(args.workers)
    elif args.stage == "overlap":
        name, result = "overlap", check_original(args.workers)
    elif args.stage == "freeze":
        name, result = "lock", freeze()
    else:
        name, result = "result", report()
    out = BASE / f"{name}.json"
    with out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(out, sha256(out))
