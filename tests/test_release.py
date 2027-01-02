"""Public packages must exclude logs, audio, controls and experimental weights."""
import json
import sys
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import download
import stage_release as release


class PackageTests(unittest.TestCase):
    def write_inventory(self, name, files):
        Path(f"configs/{name}-runtime.sha256").write_text(
            "".join(f"{release.sha256(Path(path))}  {path}\n" for path in files)
        )

    def setUp(self):
        work = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(chdir(work))
        self.destination = Path("release/test")
        self.charts = [Path("charts") / name for name in release.CHARTS]
        self.files = [release.MODEL, *map(Path, download.READING), *map(Path, download.INTERVIEW)]
        self.fast = ("scripts/setup_fast.sh", "patches/embedded.patch",
                     "results/selection.json", "results/spoken-choice.json")
        for path in [*map(Path, release.RUNTIME), *map(Path, self.fast), *self.files, Path("docs/model-card.md"),
                     *(Path("docs") / path for path in self.charts),
                     Path("data/test.wav"), Path("models/control-ne.tzf.gz"), Path("logs/private.txt")]:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(path))
        Path("configs").mkdir()
        Path("results/selection.json").write_text(json.dumps({
            "normalizer_sha256": release.sha256(Path("scripts/nepali.py")),
            "decoder_hashes": {n: release.sha256(Path(n)) for n in release.RUNTIME},
            "files": {str(n): {"sha256": release.sha256(n)} for n in self.files if n.parent != release.SPOKEN},
        }))
        Path("results/spoken-choice.json").write_text(json.dumps({
            "files": {Path(n).name: release.sha256(Path(n)) for n in download.INTERVIEW},
        }))
        self.write_inventory("fast", self.fast)
        runtime = patch.object(release, "Rescorer")
        runtime.start().return_value.fusion = True
        self.addCleanup(runtime.stop)

    def test_strict_file_list_and_checksums(self):
        release.stage(self.destination)
        files = {str(f.relative_to(self.destination)) for f in self.destination.rglob("*") if f.is_file()}
        self.assertEqual(files, {*release.RUNTIME, *self.fast, *map(str, self.files + self.charts),
                                 "README.md", "SHA256SUMS"})
        self.assertEqual((self.destination / "README.md").read_text(), "docs/model-card.md")
        lines = (self.destination / "SHA256SUMS").read_text().splitlines()
        self.assertEqual(len(lines), len(files) - 1)
        for line in lines:
            digest, name = line.split("  ", 1)
            self.assertEqual(release.sha256(self.destination / name), digest)
        with self.assertRaises(FileExistsError):
            release.stage(self.destination)

    def test_changed_files_cannot_be_bundled(self):
        for file in ("scripts/transcribe.py", "patches/fusion.patch", "requirements/runtime.txt",
                     "patches/embedded.patch", str(release.MODEL), *download.INTERVIEW):
            path = Path(file)
            path.write_text("changed")
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "differs"):
                release.stage(self.destination)
            self.assertFalse(self.destination.exists())
            path.write_text(file)

    def test_inventory_cannot_add_private_data(self):
        self.write_inventory("fast", (*self.fast, "logs/private.txt"))
        with self.assertRaisesRegex(ValueError, "Unexpected runtime path"):
            release.stage(self.destination)
        self.assertFalse(self.destination.exists())

    def test_model_card_cannot_be_a_link_to_private_notes(self):
        card = Path("docs/model-card.md")
        card.unlink()
        card.symlink_to("../logs/private.txt")
        with self.assertRaisesRegex(ValueError, "regular file"):
            release.stage(self.destination)
        self.assertFalse(self.destination.exists())

    def test_gpu_package_keeps_only_the_selected_text_models(self):
        private = ("data/raw/omni-hf/model.safetensors", "models/khuskhus-accuracy/backup.pt",
                   "data/selector/experimental.pt", "data/selector/test.jsonl")
        selector = ("results/selection.json", "results/selector-frozen.json", "requirements/accuracy.txt",
                    "requirements/selector.txt", "scripts/transcribe_selector.py")
        gpu_files = (*download.GPU_TEXT, *download.STYLE)
        for path in map(Path, (*release.GPU_RUNTIME, *gpu_files, *private, *selector[2:],
                               "docs/accuracy-card.md", "scripts/selector.py")):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(path))
        record = Path("results/selection.json")
        selection = json.loads(record.read_text())
        selection["scorer_sha256"] = release.sha256(Path("scripts/score.py"))
        selection["decoder_hashes"].update({n: release.sha256(Path(n)) for n in release.GPU_RUNTIME})
        selection["files"].update({n: {"sha256": release.sha256(Path(n))} for n in download.GPU_TEXT})
        record.write_text(json.dumps(selection))
        Path("results/selector-frozen.json").write_text(json.dumps({
            "release_sha256": release.sha256(record),
            "code": {"scripts/selector.py": release.sha256(Path("scripts/selector.py"))},
            "models": {"style": {kind: release.sha256(Path(n)) for n, kind in download.STYLE.items()}},
        }))
        self.write_inventory("fast", self.fast)
        self.write_inventory("selector", selector)
        for path in map(Path, ("scripts/score.py", "scripts/selector.py", "scripts/transcribe_selector.py",
                               "models/khuskhus-accuracy/char/best.pt", *download.STYLE)):
            path.write_text("changed")
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "differs"):
                release.stage(self.destination, gpu=True)
            self.assertFalse(self.destination.exists())
            path.write_text(str(path))
        release.stage(self.destination, gpu=True)
        paths = {str(f.relative_to(self.destination)) for f in self.destination.rglob("*") if f.is_file()}
        self.assertEqual(paths, {*release.GPU_RUNTIME, *gpu_files, *selector, "scripts/selector.py",
                                 "README.md", "SHA256SUMS"})
        self.assertEqual((self.destination / "README.md").read_text(), "docs/accuracy-card.md")
        self.assertTrue(paths.isdisjoint(private))
        self.assertNotIn(str(release.MODEL), paths)

        hub = Path("release/hub")
        release.stage(hub, hub=True)
        combined = {str(f.relative_to(hub)) for f in hub.rglob("*") if f.is_file()}
        self.assertEqual(combined, paths | {*release.RUNTIME, *self.fast, *map(str, self.files + self.charts),
                                           "docs/accuracy-card.md"})
        self.assertEqual((hub / "README.md").read_text(), "docs/model-card.md")
        self.assertEqual((hub / "docs/accuracy-card.md").read_text(), "docs/accuracy-card.md")
