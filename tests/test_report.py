"""Reports use the exact outputs that were verified under one selected configuration."""
import json
import sys
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import report
from freeze import reference_hashes


class ReportTests(unittest.TestCase):
    def test_require_matched_gpu_beam_when_character_fusion_is_selected(self):
        selection = {"files": {}, "selection": {"accuracy": {}}}
        needed, _ = report.plan("test_fleurs", selection)
        self.assertIn("accuracy", needed)
        self.assertNotIn("accuracy-control", needed)
        selection["files"]["models/khuskhus-accuracy/char/best.pt"] = {}
        needed, _ = report.plan("test_fleurs", selection)
        self.assertEqual(needed["accuracy-control"], ["control-accuracy-beam"])

    def test_check_lock_transcript_and_matched_parent_on_supplementary_results(self):
        with tempfile.TemporaryDirectory() as work, chdir(work), patch("report.verify"):
            dataset = "test_iv"
            selection = {"files": {}, "selection": {}}
            needed, baselines = report.plan(dataset, selection)
            ref = report.MAN / "test_iv.jsonl"
            ref.parent.mkdir(parents=True)
            ref.write_text(json.dumps(dict(id=1, text="नेपाल", duration=1, scenario="read")) + "\n")

            def save(name, text):
                path = Path("data/preds") / name / ref.name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(dict(id=1, hyp=text)) + "\n")
                return report.sha256(path)

            folder = Path("results/verification")
            folder.mkdir(parents=True)
            for mode, names in needed.items():
                values = {name: save(name, "भारत" if name == "khuskhus" else "नेपाल") for name in names}
                meta = dict(mode=mode, selection_sha256="lock", predictions_sha256=values)
                (folder / f"{mode}-{dataset}.json").write_text(json.dumps(meta))
            for name in baselines:
                save(name, "नेपाल")
            selection["reference_predictions"] = {dataset: reference_hashes(dataset)}
            result = report.report(dataset, selection, "lock")
            self.assertEqual(result["results"]["khuskhus"]["scenario"]["read"]["wer"], 100)
            self.assertNotIn("hyp", json.dumps(result))
            with self.assertRaisesRegex(ValueError, "selection"):
                report.report(dataset, selection, "later")
            save("shrota-web-beam", "भारत")
            with self.assertRaisesRegex(ValueError, "Changed predictions for shrota-web-beam"):
                report.report(dataset, selection, "lock")
            save("shrota-web-beam", "नेपाल")
            selection["reference_predictions"][dataset]["tiny-ne"] = save("tiny-ne", "भारत")
            with self.assertRaisesRegex(ValueError, "parent file"):
                report.report(dataset, selection, "lock")
            save("khuskhus", "नेपाल")
            with self.assertRaisesRegex(ValueError, "Predictions changed"):
                report.report(dataset, selection, "lock")


if __name__ == "__main__":
    unittest.main()
