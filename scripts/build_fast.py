"""Build opt-in TinyASR runtimes in isolation, preserving both release binaries."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party/tinyasr"
# tinyasr c2e03f26442ab2e4b9e14c3919a85eede2f86d84, as fetched by setup.sh
SOURCE_SHA256 = "3cf2ac84390de236ee55480c5d8c21cc2287d3704b0ac61303f03ad03112cc0c"
OUTPUT = ROOT / "tools/fast"
PATCHES = {
    "head": ("exact",),
    "safe": ("exact", "vad"),
    "simd": ("exact", "vad", "simd"),
    "native": ("exact", "vad", "simd"),
}
NBEST = ("nbest", "fusion", "tdt")
EMBEDDED = {
    "models/khuskhus-ready/model.tzf": "f787efb7171e5e9bd922550c91ab99e2b24ec606207212652a9dc3204cb92b2a",
    "upstream/tinyasr/models/silero_vad.onnx": "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
}


def source_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for file in [root / "Cargo.toml", *sorted((root / "src").rglob("*.rs"))]:
        digest.update(str(file.relative_to(root)).encode() + b"\0")
        digest.update(hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()


def stage(work: Path, binary: str, variant: str) -> tuple[Path, Path, dict]:
    embedded = binary == "khuskhus"
    quick = binary == "quick" or embedded
    pieces = binary == "pieces"
    if quick or pieces:
        binary = "nbest"  # Stage a private copy of the pinned runner.
    live = binary in ("live", "paced")
    runner = "tinyasr-eval" if live else binary
    project = work / "tools" / runner
    library = project / "tinyasr" if binary == "nbest" else work / "third_party/tinyasr"
    project.mkdir(parents=True)
    library.mkdir(parents=True)
    shutil.copytree(UPSTREAM / "src", library / "src")
    for name in ("Cargo.toml", "README.md", "LICENSE"):
        shutil.copyfile(UPSTREAM / name, library / name)
    if source_hash(library) != SOURCE_SHA256:
        raise ValueError("Unexpected TinyASR sources. Use the revision in scripts/setup.sh.")
    pins = json.loads((ROOT / "results/selection.json").read_text())["decoder_hashes"]
    for path, digest in pins.items():
        if path.startswith(f"tools/{runner}/"):
            target = work / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, target)
            if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Unexpected runner source {path}")
    changes = (NBEST if binary == "nbest" else ()) + PATCHES[variant]
    if variant == "native" and platform.system() == "Darwin" and platform.machine() == "arm64":
        changes += ("apple-workers",)
    if variant == "native" and binary == "nbest":
        changes += ("search", "trigram-speed")
    if live:
        changes += ("live", "live-runner")
        if variant in ("native", "simd"):
            changes += ("incremental",)
        if binary == "paced":
            changes += ("paced", "paced-runner")
    if quick:
        changes += ("quick-pack", "quick-entry")
    if embedded:
        changes += ("embedded",)
        for path, digest in EMBEDDED.items():
            copied = project / Path(path).name
            shutil.copyfile(ROOT / path, copied)
            if hashlib.sha256(copied.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Incorrect weights for embedded recognition: {path}")
    if pieces:
        changes += ("pieces",)
    fingerprints = {}
    for name in changes:
        path = f"patches/{name}.patch"
        patch = (ROOT / path).read_bytes()
        fingerprints[path] = hashlib.sha256(patch).hexdigest()
        if name in NBEST and fingerprints[path] != pins[path]:
            raise ValueError(f"Unexpected release patch {path}")
        runner_patches = ("trigram-speed", "live-runner", "paced-runner", "quick-entry", "pieces", "embedded")
        destination = project if name in runner_patches else library
        before = source_hash(destination)
        # A caller's TMPDIR may be inside a Git repository. Never let git
        # silently skip hunks outside a path prefix inferred from that repo.
        subprocess.run(
            ["git", "apply", "--no-index", "-"],
            cwd=destination, input=patch, check=True,
            env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(destination.parent.resolve())),
        )
        if source_hash(destination) == before:
            raise ValueError(f"No source changed when applying {path}")
    return project, library, fingerprints


def build(variant: str, binary: str, test: bool, offline: bool) -> None:
    dest = OUTPUT / variant
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        project, library, changes = stage(Path(tmp), binary, variant)
        env = os.environ.copy()
        env.setdefault("RUSTFLAGS", "-C target-cpu=native")
        env["CARGO_TARGET_DIR"] = str(project / "target")
        flags = ["--release", *(["--offline"] if offline else [])]
        if test:
            env["KHUSKHUS_TEST_VAD"] = str(ROOT / "upstream/tinyasr/models/silero_vad.onnx")
            model = ROOT / "models/khuskhus-ready/model.tzf"
            if binary in ("live", "paced") and model.exists():
                env.setdefault("KHUSKHUS_TEST_MODEL", str(model))
            subprocess.run(["cargo", "test", *flags], cwd=library, env=env, check=True)
            subprocess.run(["cargo", "test", "--locked", *flags], cwd=project, env=env, check=True)
        quick = binary in ("quick", "khuskhus")
        if quick:
            flags.extend(["--bin", "quick"])
        subprocess.run(["cargo", "build", "--locked", *flags], cwd=project, env=env, check=True)
        exe = project / "target/release" / ("quick" if quick else project.name)
        metadata = {
            "variant": variant, "runner": binary, "patches": changes,
            "upstream_sha256": SOURCE_SHA256, "source_sha256": source_hash(library),
            "runner_sha256": source_hash(project),
            "rustc": subprocess.check_output(["rustc", "-V"], text=True).strip(),
            "rustflags": env["RUSTFLAGS"], "sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
        }
        if binary == "khuskhus":
            metadata["embedded"] = EMBEDDED
        record = Path(tmp) / f"{binary}.json"
        record.write_text(json.dumps(metadata, indent=2) + "\n")
        exe.replace(dest / binary)
        record.replace(dest / record.name)
        print(f"Built {dest / binary}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=PATCHES, default="native")
    parser.add_argument("--mode", choices=("file", "nbest", "both", "live", "paced", "quick", "pieces", "standalone", "all"),
                        default="both", help="Build one runner, both standard runners, or all including embedded weights")
    parser.add_argument("--test", action="store_true", help="Run the patched library's release tests")
    parser.add_argument("--offline", action="store_true", help="Use cached Cargo dependencies only")
    args = parser.parse_args(argv)
    if args.mode in ("standalone", "all") and not all((ROOT / path).is_file() for path in EMBEDDED):
        parser.error("The standalone build needs the voice detector and prepared weights. Run scripts/prepare_fast.py.")
    if args.mode in ("file", "both", "all"):
        build(args.variant, "tinyasr-eval", args.test, args.offline)
    if args.mode in ("nbest", "both", "all"):
        build(args.variant, "nbest", args.test, args.offline)
    if args.mode in ("live", "all"):
        build(args.variant, "live", args.test, args.offline)
    if args.mode in ("paced", "all"):
        build(args.variant, "paced", args.test, args.offline)
    if args.mode in ("quick", "all"):
        build(args.variant, "quick", args.test, args.offline)
    if args.mode in ("pieces", "all"):
        build(args.variant, "pieces", args.test, args.offline)
    if args.mode in ("standalone", "all"):
        build(args.variant, "khuskhus", args.test, args.offline)


if __name__ == "__main__":
    main()
