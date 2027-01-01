import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from view_pool import pool_views, verify_pool


def option(text, score, truncated=False):
    return dict(text=text, score=score, truncated=truncated)


class PoolTest(unittest.TestCase):
    def test_equal_view_weights_and_raw_text_preserved(self):
        result = pool_views([
            [option("ए", 0), option("बी १।", -math.log(3))],
            [option("बी 1", -1000), option("सी", -1000)],
            [option("बी १", -70), option("बी 1!", -70)],
        ])
        self.assertEqual(len(result), 6)
        self.assertEqual(result[0]["text"], "बी १।")
        self.assertAlmostEqual(math.exp(result[0]["score"]), (0.25 + 0.5 + 1.) / 3)
        self.assertAlmostEqual(math.exp(result[-1]["score"]), 0.5 / 3)
        self.assertEqual(verify_pool(result, 2), 0)
        result[1]["view_score"] += 1
        with self.assertRaisesRegex(ValueError, "Pooled scores"):
            verify_pool(result, 2)

    def test_incomplete_views_do_not_displace_or_dilute_complete_beams(self):
        bad = option("अ", 0, truncated=True)
        done = option("आ", -1000.)
        result = pool_views([[bad, bad], [bad, done], [bad, bad]])
        self.assertEqual(result[0]["text"], "आ")
        self.assertEqual(result[0]["score"], 0.)
        self.assertEqual(verify_pool(result, 2), 2)
        failed = pool_views([[bad, bad]] * 3)
        self.assertTrue(all(c["truncated"] for c in failed))
        self.assertEqual(verify_pool(failed, 2), 3)
        failed[0]["rank"] = 1
        with self.assertRaisesRegex(ValueError, "ranks"):
            verify_pool(failed, 2)

    def test_refuse_wrong_width_or_nonfinite_scores(self):
        good = [option("अ", 0)]
        for groups in ([good] * 2, [good, good, []], [good, good, [option("आ", math.nan)]]):
            with self.assertRaises(ValueError):
                pool_views(groups)
