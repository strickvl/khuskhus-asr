"""Materialize verified local copies for faster single-file CLI startup."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from fast_rescore import PREFIX_SHA256, _rewrite
from rescore import sha256
from transcribe import DEFAULT_MODEL, ROOT

BUNDLE = ROOT / "models/khuskhus-ne-lm"
OUTPUT = ROOT / "models/khuskhus-ready"
UNPACKED_SHA256 = "f787efb7171e5e9bd922550c91ab99e2b24ec606207212652a9dc3204cb92b2a"


def prepare(dest: Path) -> None:
    pins = json.loads((ROOT / "results/selection.json").read_text())["files"]
    copied = ["lm.onnx", "bpe.model", "trigram.bin"]
    files = [DEFAULT_MODEL, *(BUNDLE / name for name in [*copied, "config.json"])]
    for src in files:
        if sha256(src) != pins[src.relative_to(ROOT).as_posix()]["sha256"]:
            raise ValueError(f"Unexpected released file {src.name}")
    config = json.loads((BUNDLE / "config.json").read_text())
    # The original rescorer binds to the bytes of its acoustic model, even
    # when compressed. Only the hash changes for the identical raw weights.
    if config["asr_sha256"] != sha256(DEFAULT_MODEL):
        raise ValueError("The scoring bundle is for a different recognizer")
    config["asr_sha256"] = UNPACKED_SHA256
    payload = (json.dumps(config, indent=2) + "\n").encode()
    expected = {
        "model.tzf": UNPACKED_SHA256, "lm-prefix.onnx": PREFIX_SHA256,
        "config.json": hashlib.sha256(payload).hexdigest(),
        **{name: pins[f"models/khuskhus-ne-lm/{name}"]["sha256"] for name in copied},
    }

    def check(folder: Path) -> None:
        for name, digest in expected.items():
            path = folder / name
            if not path.is_file() or sha256(path) != digest:
                raise ValueError(f"Unexpected {path}. Choose a new output directory.")

    if dest.exists():
        check(dest)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "ready"
        stage.mkdir()
        with gzip.open(DEFAULT_MODEL, "rb") as src, (stage / "model.tzf").open("xb") as dst:
            shutil.copyfileobj(src, dst)
        for name in copied:
            shutil.copyfile(BUNDLE / name, stage / name)
        (stage / "lm-prefix.onnx").write_bytes(_rewrite((stage / "lm.onnx").read_bytes()))
        (stage / "config.json").write_bytes(payload)
        check(stage)
        stage.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    prepare(args.out)
    print(f"Prepared {args.out / 'model.tzf'} and {args.out / 'lm-prefix.onnx'}")
