"""Only complete raw forms with the same model input and pooled score can tie."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from selector_replay import verify_choice


class ReplayTests(unittest.TestCase):
    def test_formatting_differences_in_a_single_pool(self):
        for a, b in [("१२००", "1200"), ("एक-दुई", "एक दुई")]:
            pool = [{"text": t, "score": -1., "truncated": False} for t in (a, b)]
            self.assertTrue(verify_choice(pool, a, b))
            self.assertFalse(verify_choice(pool, b, b))
            with self.assertRaises(ValueError):
                verify_choice(pool[:1], a, b)

    def test_fails_closed_on_different_words_scores_or_truncation(self):
        a = {"text": "१२", "score": -1., "truncated": False}
        for b in (dict(a, text="१३"), dict(a, text="12", score=-1.01), dict(a, text="12", truncated=True)):
            with self.assertRaises(ValueError):
                verify_choice([a, b], a["text"], b["text"])


if __name__ == "__main__":
    unittest.main()
