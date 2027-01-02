"""Checks for the separate podcast evaluation, using no real speech."""
from __future__ import annotations

import hashlib
import io
import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from podcast_bilingual import changes
from podcast_candidates import limits
from podcast_overlap import matches
from podcast_report import latin_overlap, subset
from podcast_vocabulary import coverage
from prepare_podcasts import fingerprint


class PodcastTests(unittest.TestCase):
    def test_bilingual_replay_checks_order_and_raw_wording(self):
        baseline = [{"id": 1, "hyp": "Phone"}, {"id": 2, "hyp": ""}]
        replay = [{"id": 1, "hyp": "phone"}, {"id": 2, "hyp": "फोन"}]
        self.assertEqual(changes(baseline, replay), {"changed": 2, "changed_normalized": 1})
        for invalid in (replay[::-1], replay[1:], [replay[0], {"id": 2, "hyp": None}]):
            with self.assertRaises(ValueError):
                changes(baseline, invalid)

    def test_letter_coverage_counts_occurrences_and_requires_every_character(self):
        labels = Counter(["ok", "ok", "abc", "xमा"])
        table = {"▁", "o", "k", "ab", "c", "x", "म", "ा"}
        stats = coverage(labels, table)
        self.assertEqual(stats["distinct_spellings"], 3)
        self.assertEqual(stats["ascii_only_alphabetic"], 3)
        self.assertEqual(stats["spellable_letter_by_letter"], 3)
        self.assertEqual(stats["longer_pieces_with_latin_letters"], 1)
        with self.assertRaises(ValueError):
            coverage(labels, table - {"▁"})

    def test_padding_is_kept_for_hashing_and_scoring(self):
        for extra in (800, 1600):
            samples = np.arange(16000 + extra, dtype="<i2")
            raw = io.BytesIO()
            sf.write(raw, samples, samplerate=16000, format="WAV")
            digest, duration = fingerprint(raw.getvalue(), 1.)
            self.assertEqual(hashlib.sha256(samples).hexdigest(), digest)
            self.assertEqual(duration, len(samples) / 16000)
            with self.assertRaises(ValueError):
                fingerprint(raw.getvalue(), 1.5)

    def test_no_credit_for_moving_words_between_clips_or_extra_repetitions(self):
        refs = [{"text": "Podcast, NEPAL! २"}, {"text": "स्वागत podcast podcast"}]
        preds = [{"hyp": "podcast podcast नेपाल 2"}, {"hyp": "Nepal PODCAST"}]
        self.assertEqual(
            latin_overlap(refs, preds),
            {"reference": 4, "predicted": 4, "matched_within_clip": 2},
        )

    def test_duplicate_prompts_are_counted_per_recording(self):
        inputs = [["pcm1", "phrase1"], ["pcm2", "phrase1"], ["pcm3", "phrase2"]]
        self.assertEqual(matches(inputs, {"pcm1"}, {"phrase1"}), {"audio": [0], "prompt": [0, 1]})

    def test_best_candidate_cannot_mix_words_from_different_options(self):
        counts = limits("लौ one two two", "लौ एक", ["लौ एक", "लौ ONE", "two two two"])
        self.assertEqual(counts["latin_words"], 3)
        self.assertEqual(counts["selected_matches"], 0)
        self.assertEqual(counts["most_matches"], 2)
        self.assertEqual(counts["fewest_errors"], 2)
        self.assertEqual(counts["selected_errors"], 3)
        empty = limits("test", "", [""])
        self.assertEqual(empty["most_matches"], 0)
        self.assertEqual(empty["fewest_errors"], 1)
        with self.assertRaises(ValueError):
            limits("test", "unseen", ["test"])

    def test_score_is_word_weighted_and_uncertainty_uses_episodes_or_shows(self):
        refs = [{"group": k, "show": "one"} for k in ("ep1", "ep1", "ep2", "excluded")]
        old = np.array([[0, 1, 0, 2], [4, 8, 5, 15], [1, 1, 2, 4], [1000, 1, 1, 4]])
        new = np.array([[1, 1, 1, 2], [1, 8, 2, 15], [1, 1, 2, 4], [1, 1, 1, 4]])
        result = subset(refs, {"file": old, "interview": new}, [0, 1, 2])
        self.assertEqual(result["scores"]["interview"]["wer"], 30.)
        self.assertEqual(result["interview_minus_file_by_episode"]["groups"], 2)
        self.assertEqual(result["interview_minus_file_by_show"]["ci95_pp"], [-20., -20.])
        self.assertEqual(result["episodes_improved"], 1)
        self.assertEqual(result["episodes_tied"], 1)
