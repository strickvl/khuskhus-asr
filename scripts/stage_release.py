"""Assemble a verified inference package locally. This never uploads files."""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from rescore import Rescorer, sha256

MODEL = Path("models/khuskhus-ne.tzf.gz")
LM = Path("models/khuskhus-ne-lm")
NOTICES = ("LICENSE", "MODEL_LICENSE.md", "NOTICE")
CHARTS = ("compact.png", "recordings.png", "speed.png")
RUNTIME = (
    *NOTICES, "scripts/setup.sh", "scripts/transcribe.py", "scripts/nepali.py",
    "scripts/rescore.py", "requirements/runtime.txt", "requirements/rescore.txt",
    "tools/tinyasr-eval/Cargo.toml", "tools/tinyasr-eval/Cargo.lock", "tools/tinyasr-eval/src/main.rs",
    "tools/nbest/Cargo.toml", "tools/nbest/Cargo.lock", "tools/nbest/src/main.rs",
    "tools/nbest/src/trigram.rs", "patches/fusion.patch", "patches/nbest.patch", "patches/tdt.patch",
)
GPU_RUNTIME = (
    *NOTICES, "configs/omni.sha256", "scripts/accurate.py", "scripts/omni.py",
    "scripts/char_fusion.py", "scripts/language_model.py", "scripts/beam_cache.py", "scripts/view_pool.py",
    "scripts/baselines.py", "scripts/nepali.py", "scripts/partition.py", "scripts/score.py",
    "scripts/rescore.py", "scripts/transcribe.py",
)
GPU_TEXT = Path("models/khuskhus-accuracy")
GPU_FILES = tuple(GPU_TEXT / name for name in (
    "settings.json", "best.pt", "bpe.model", "char/best.pt", "char/bpe.model",
))


def stage(destination: Path, *, gpu: bool = False, hub: bool = False):
    if hub and gpu:
        raise ValueError("Choose either the combined Hub package or GPU only")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    selection = json.loads(Path("results/selection.json").read_text())
    expected = {**selection["decoder_hashes"], "scripts/nepali.py": selection["normalizer_sha256"]}
    runtime = set()
    artifacts = []
    card = "accuracy-card.md" if gpu else "model-card.md"
    entries = {Path("README.md"): Path("docs") / card}
    if gpu or hub:
        runtime.update(GPU_RUNTIME)
        expected["scripts/score.py"] = selection["scorer_sha256"]
        artifacts.extend(GPU_FILES)
        entries[Path("requirements/accuracy.txt")] = Path("requirements/accuracy.txt")
    if hub:
        entries[Path("docs/accuracy-card.md")] = Path("docs/accuracy-card.md")
    if not gpu:
        runtime.update(RUNTIME)
        rescorer = Rescorer(LM, MODEL, 1)
        artifacts.extend([MODEL, LM / "config.json", LM / "lm.onnx", LM / "bpe.model"])
        if rescorer.fusion:
            artifacts.append(LM / "trigram.bin")
        for chart in CHARTS:
            entries[Path("charts") / chart] = Path("docs/charts") / chart
    for path in runtime:
        if path not in NOTICES and expected.get(path) != sha256(Path(path)):
            raise ValueError(f"{path} differs from the evaluated runtime")
        entries[Path(path)] = Path(path)
    for path in artifacts:
        if sha256(path) != selection["files"][str(path)]["sha256"]:
            raise ValueError(f"{path} differs from the frozen model")
        entries[path] = path
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        target = Path(temp) / "candidate"
        lines = []
        for name, source in sorted(entries.items()):
            if source.is_symlink() or not source.is_file():
                raise ValueError(f"Expected a local regular file at {source}")
            output = target / name
            output.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source, output)
            if sha256(output) != sha256(source):
                raise ValueError(f"File changed while copying {source}")
            lines.append(f"{sha256(output)}  {name}")
        (target / "SHA256SUMS").write_text("\n".join(lines) + "\n")
        target.rename(destination)
    print(destination, len(lines), "files plus SHA256SUMS")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    kind = p.add_mutually_exclusive_group()
    kind.add_argument("--gpu", action="store_true", help="Package the Nepali text models with the OmniASR decoder")
    kind.add_argument("--hub", action="store_true", help="Include both runtimes and cards in one Hub checkout")
    args = p.parse_args()
    default = "khuskhus-accuracy" if args.gpu else "khuskhus-asr"
    stage(args.out or Path("release") / ("hub" if args.hub else default), gpu=args.gpu, hub=args.hub)
