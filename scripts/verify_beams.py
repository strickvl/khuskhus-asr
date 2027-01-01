"""Verify equality of saved CPU search results, including the ordering and scores."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from rescore import sha256


def verify(before: Path, after: Path) -> dict:
    if before.samefile(after):
        raise ValueError("Provide two separate search runs")
    sources = []
    configs = []
    for path in (before, after):
        config = json.loads(path.with_suffix(".meta.json").read_text())
        digest = config.pop("nbest_sha256")
        if digest != sha256(path):
            raise ValueError(f"Stale beam data for {path}")
        sources.append(digest)
        configs.append(config)
    if configs[0] != configs[1]:
        raise ValueError("Different speech input, model or search settings")

    ids = set()
    options = 0
    content = hashlib.sha256()
    with before.open() as a, after.open() as b:
        for i, pair in enumerate(zip(a, b, strict=True), 1):
            left, right = map(json.loads, pair)
            for record in (left, right):
                record.pop("elapsed_s")
            if left != right or not left["nbest"] or left["id"] in ids:
                raise ValueError(f"Repeated ID, missing path or decoder difference on row {i}")
            options += len(left["nbest"])
            ids.add(left["id"])
            content.update(json.dumps(left, sort_keys=True, allow_nan=False).encode() + b"\n")
    if not ids:
        raise ValueError("No rows checked")
    return dict(search=configs[0], n=len(ids), alternatives=options, inputs_sha256=sources,
                identical_output_sha256=content.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.before, args.after), indent=2))
