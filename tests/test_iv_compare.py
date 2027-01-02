import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from iv_compare import components, dev_parts, paired


class SpeakerUncertainty(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"group": recording, "speaker": speaker}
            for recording, speaker in (("x", "A"), ("y", "B"), ("x", "B"), ("z", "D"), ("y", "C"))
        ]

    def test_connections_include_indirect_shared_speakers(self):
        groups = components(self.rows)
        self.assertEqual(groups["A"], groups["C"])
        self.assertNotEqual(groups["A"], groups["D"])
        self.assertEqual(groups, components(self.rows[::-1]))

    def test_interview_halves_keep_groups_intact_and_reject_duplicate_audio(self):
        rows = [
            {"id": i, "group": i, "speaker": str(i), "pcm_sha256": str(i)}
            for i in range(14)
        ]
        rows.append({"id": 14, "group": 1, "speaker": "guest", "pcm_sha256": "14"})
        parts = dev_parts(rows)
        self.assertEqual(sorted(len(v) for v in parts.values()), [7, 8])
        a, b = parts["calibration"], parts["check"]
        self.assertEqual(1 in a, 14 in a)
        rows[b[0]]["pcm_sha256"] = rows[a[0]]["pcm_sha256"]
        with self.assertRaisesRegex(ValueError, "overlap"):
            dev_parts(rows)

    def test_speakers_are_sampled_once_with_all_their_conversations(self):
        after = np.array([[0, 3], [0, 3], [0, 3], [2, 3], [1, 3]])
        before = np.array([[1, 3]] * 5)
        report = paired(self.rows, before, after)
        self.assertEqual(report["groups"], 2)
        self.assertEqual(sorted(report["net_word_savings_by_component"]), [-1, 3])
        self.assertAlmostEqual(report["delta_wer_pp"], -200 / 15)
        self.assertEqual(report["improved"], 1)
        self.assertEqual(report["worsened"], 1)
