"""Prepare training-only alternatives for the Nepali OmniASR transcript selector."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import soundfile as sf
from nepali import normalize, training_text
from partition import digest
from rescore import sha256
from score import read

WORK = Path("data/selector")
MAN = Path("data/manifests")
RISK = Path("data/risk/train-risk-all.jsonl")
RISK_SHA = "f75f5b9e5d783515e0aad167362dac4e78f3d0b041fd1500b96345870fd28c24"
SEED = 17301


def training_pool() -> dict[str, list[dict]]:
    # mwer.prepare screened the original training cuts against all nine reserved sets.
    # It also replaced the prompt group with a source label. Restore the original fields.
    if sha256(RISK) != RISK_SHA:
        raise ValueError("Unexpected audited training pool")
    eligible = {r["id"]: r for r in read(RISK)}
    seen = set()
    pool = {}
    for source in ("fleurs", "slr54", "iv"):
        rows = []
        with (MAN / f"train_{source}.jsonl").open() as f:
            for line in f:
                r = json.loads(line)
                original = eligible.get(r["id"])
                if original is None:
                    continue
                if (original["group"] != source or original["audio"] != r["audio"]
                        or training_text(r["text"]) != original["text"]):
                    raise ValueError("Audited training record changed")
                if source == "iv" and r["scenario"] != "Read":
                    continue
                if source == "slr54" and r["duration"] < 4:
                    continue
                if r["id"] in seen:
                    raise ValueError("Repeated training ID")
                seen.add(r["id"])
                rows.append(dict(r, source=source))
        random.Random(SEED).shuffle(rows)
        pool[source] = rows
    return pool


def select(pool: dict[str, list[dict]], stage: str = "pilot") -> dict[str, list[dict]]:
    prompts = set()
    queues = {}
    for source, rows in pool.items():
        queues[source] = []
        for r in rows:
            key = normalize(r["text"])
            if not key or key in prompts:
                continue
            prompts.add(key)
            queues[source].append(r)
    sets = {}
    pilot = []
    for source, count in (("fleurs", 192), ("iv", 64), ("slr54", 64)):
        if len(queues[source]) < count:
            raise ValueError(f"Too few eligible {source} recordings")
        for i, r in enumerate(queues[source][:count]):
            pilot.append(dict(r, augmented=source == "fleurs" and i % 2 == 1))
    random.Random(SEED).shuffle(pilot)
    sets["pilot"] = pilot
    if stage != "pilot":
        if len(queues["fleurs"]) < 256:
            raise ValueError("Too few unique FLEURS prompts")
        sets["challenge"] = [dict(r, augmented=True, perturbation="room-v1")
                             for r in queues["fleurs"][192:256]]
    if stage == "transfer":
        # Do not let the additional speech examples reuse any of the text-only prompts.
        used = {normalize(r["text"]) for part in sets.values() for r in part}
        used.update(normalize(r["text"]) for r in queues["fleurs"])
        sets["transfer"] = transfer(used)
    return sets


def transfer(used: set[str]) -> list[dict]:
    """Prefer naturally longer, connected speech to stronger artificial noise."""
    eligible = {r["id"]: r for r in read(RISK)}
    result = []
    for source, scenario, count in (("parliament", None, 64), ("iv", "Read", 32),
                                    ("iv", "Extempore", 32), ("slr54", None, 32)):
        candidates = []
        with (MAN / f"train_{source}.jsonl").open() as f:
            for line in f:
                r = json.loads(line)
                if r["id"] not in eligible or r.get("scenario") != scenario:
                    continue
                original = eligible[r["id"]]
                if r["audio"] != original["audio"] or training_text(r["text"]) != original["text"]:
                    raise ValueError("Changed transfer recording")
                text = normalize(r["text"])
                n = len(text.split())
                if not (10 <= n <= 35 and 5 < r["duration"] <= 25 and .8 < n/r["duration"] < 2.8):
                    continue
                if text not in used:
                    candidates.append(dict(r, source=original["group"], augmented=False))
                    used.add(text)
        if len(candidates) < count:
            raise ValueError("Too few transfer prompts")
        random.Random(SEED).shuffle(candidates)
        result.extend(candidates[:count])
    random.Random(SEED).shuffle(result)
    return result


def check_reserved(rows: list[dict]) -> None:
    ids = {r["id"] for r in rows}
    prompts = {normalize(r["text"]) for r in rows}
    audio = {digest(r, verify_iv=True) for r in rows}
    if min(len(ids), len(prompts), len(audio)) != len(rows):
        raise ValueError("Duplicate training identifier, recording or prompt")
    holdouts = json.loads(Path("results/selection.json").read_text())["holdouts"]
    if len(holdouts) != 9:
        raise ValueError("Need all nine evaluation manifests")
    for name, fingerprint in holdouts.items():
        path = MAN / f"{name}.jsonl"
        if sha256(path) != fingerprint:
            raise ValueError(f"Changed evaluation inputs for {name}")
        for r in read(path):
            if (r["id"] in ids or normalize(r["text"]) in prompts
                    or (r.get("pcm_sha256") or digest(r)) in audio):
                raise ValueError(f"Training overlap with {name}")


def room_audio(r: dict):
    """Mix a few early reflections and background noise into a speed-perturbed reading."""
    import numpy as np
    import soxr
    from omni import audio

    seed = hashlib.sha256(f"room/{r['id']}/{SEED}".encode()).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(seed, "little"))
    x = audio(r)
    speed = rng.choice([.90, .94, 1.06, 1.10])
    if len(x) / speed > 40 * 16000:
        speed = 1.06
    x = soxr.resample(x, 16000 * speed, 16000)
    y = x.copy()
    for delay in rng.integers(160, 1760, 5):
        y[delay:] += rng.uniform(-0.23, 0.23) * x[:-delay]
    snr = rng.uniform(12., 23.)
    noise = rng.normal(size=len(y)).astype(np.float32)
    noise[1:] += 0.7 * noise[:-1]
    y += noise * (np.linalg.norm(y) / np.linalg.norm(noise)) * 10**(-snr / 20)
    return (y / max(1., np.abs(y).max())).astype(np.float32)


def materialize(rows: list[dict], dest: Path) -> None:
    from omni import augmented_audio

    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = []
    for original in rows:
        r = dict(original)
        r["parent_pcm_sha256"] = digest(r, verify_iv=True)
        if r["augmented"]:
            wave = room_audio(r) if r.get("perturbation") else augmented_audio(r, SEED)
            file = WORK / "audio" / (r["parent_pcm_sha256"] + ".wav")
            file.parent.mkdir(parents=True, exist_ok=True)
            if file.exists():
                import numpy as np
                prev, sr = sf.read(file, dtype="float32")
                if sr != 16000 or not np.array_equal(prev, wave):
                    raise ValueError(f"Different cached augmentation at {file}")
            else:
                sf.write(file, wave, 16000, subtype="FLOAT")
            r.update(audio=str(file), duration=len(wave) / 16000)
        r["audio_sha256"] = sha256(Path(r["audio"]))
        payload.append(json.dumps(r, ensure_ascii=False) + "\n")
    data = "".join(payload).encode()
    if dest.exists() and dest.read_bytes() != data:
        raise ValueError(f"Unexpected previous manifest at {dest}")
    if not dest.exists():
        dest.write_bytes(data)
    print(dest, len(rows), hashlib.sha256(data).hexdigest(),
          dict(Counter(r["source"] + ("_aug" if r["augmented"] else "") for r in rows)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "challenge", "transfer"))
    args = parser.parse_args()
    selected = select(training_pool(), args.stage)
    check_reserved([r for subset in selected.values() for r in subset])
    for shard in range(2):
        group = selected[args.stage][shard::2]
        materialize(group, WORK / f"train-{args.stage}-{shard}.jsonl")
        if args.stage == "pilot":
            materialize(group[:4], WORK / f"smoke-{shard}.jsonl")
