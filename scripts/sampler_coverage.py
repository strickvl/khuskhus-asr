"""Estimate training exposure by replaying the two CPU samplers without loading audio."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from collections import Counter
from itertools import islice
from pathlib import Path


def batch_bytes(ids: list[str]) -> bytes:
    if not ids or any(not item or "\n" in item for item in ids):
        raise ValueError("Invalid recording ID or empty batch")
    return ("\n".join(ids) + "\n\n").encode()


def verify_consumption(plan: dict, directory: Path) -> dict:
    """Compare sampler order with actual optimizer inputs, excluding prefetched batches."""
    observed = [json.loads((directory / f"consumed-{rank}.json").read_text())
                for rank in range(plan["ranks"])]
    for rank, record in enumerate(observed):
        for field in ("steps", "seed", "duration", "mix_sha256", "ranks"):
            if record[field] != plan[field]:
                raise ValueError(f"Different {field} on rank {rank}")
        if record["rank"] != rank or record["batch_ids_sha256"] != plan["batch_ids_sha256"][rank]:
            raise ValueError(f"Batch order or content differs on rank {rank}")
    draws = sum(item["draws"] for item in plan["sources"].values())
    if draws != sum(item["draws"] for item in observed):
        raise ValueError("Number of optimizer inputs differs from sampler replay")
    return {**plan, "verified_optimizer_inputs": observed}


def summarize(inventory, counts):
    result = {}
    for name, ids in inventory.items():
        seen = [i for i in ids if counts[i]]
        result[name] = dict(pool=len(ids), seen=len(seen), draws=sum(counts[i] for i in ids),
                            hours=sum(counts[i] * duration for i, duration in ids.items()) / 3600,
                            unique_hours=sum(ids[i] for i in seen) / 3600,
                            seen_ids_sha256=hashlib.sha256("\n".join(sorted(seen)).encode()).hexdigest())
    if sum(r["draws"] for r in result.values()) != sum(counts.values()):
        raise ValueError("Sampler used an unknown or ambiguous recording ID")
    return result


def replay(mix: Path, duration: float, steps: int, seed: int, workers: int):
    import numpy as np
    from train_nepali import make_dataloaders, torch

    if steps < 1:
        raise ValueError("Expected at least one update")
    inventory = {}
    for source in json.loads(mix.read_text()):
        with gzip.open(source, "rt") as f:
            inventory[Path(source).name.split(".")[0]] = {r["id"]: r["duration"] for r in map(json.loads, f)}
    if len(set().union(*inventory.values())) != sum(map(len, inventory.values())):
        raise ValueError("Duplicate recording ID across sources")
    counts = Counter()
    streams = []
    for rank in (0, 1):
        random.seed(seed + rank)
        np.random.seed(seed + rank)
        torch.manual_seed(seed + rank)
        loader, _ = make_dataloaders(mix, mix.parent / "valid.jsonl.gz", rank, 2, duration, workers, seed,
                                     quadratic_duration=30)
        observed = set()
        digest = hashlib.sha256()
        for batch in islice(iter(loader.sampler), steps):
            ids = [r.recording.id for r in batch]
            counts.update(ids)
            observed.update(ids)
            digest.update(batch_bytes(ids))
        if rank == 0:
            previous = observed
        elif observed & previous:
            raise ValueError("Sampler ranks share recordings")
        streams.append(digest.hexdigest())
    return dict(method="CPU sampler replay before augmentation", ranks=2, steps=steps, duration=duration,
                seed=seed, mix_sha256=hashlib.sha256(mix.read_bytes()).hexdigest(),
                batch_ids_sha256=streams, sources=summarize(inventory, counts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mix", type=Path, required=True)
    p.add_argument("--duration", type=float, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = replay(args.mix, args.duration, args.steps, args.seed, args.workers)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for corpus, data in report["sources"].items():
        print(f"{corpus}: {data['seen']}/{data['pool']} recordings, {data['hours']:.2f} h sampled")
