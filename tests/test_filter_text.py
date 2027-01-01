"""Verify LM corpus exclusion rules and deterministic UTF-8 output."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.filter_text import prepare


class FilterTextTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        root = Path(work.name)
        self.src, self.dst = root / "ne.txt", root / "clean.txt"
        self.dev, self.test = root / "dev.jsonl", root / "test.jsonl"
        self.dev.write_text(json.dumps({"text": "आज २०८३ साल हो।"}) + "\n")
        self.test.write_text("".join(json.dumps({"text": text}) + "\n" for text in [
            "यो पुस्तक मैले पसल बाट हिजो किनेको थिएँ",
            "स्वास्थ्यसम्बन्धी जनचेतनामूलक कार्यक्रमहरूको विवरण",
        ]))

    def test_remove_normalized_prompts_and_cross_boundary_spans(self):
        before = [f.read_bytes() for f in (self.dev, self.test)]
        self.src.write_text(
            "आज 2083 सा\u200dल हो!\n"
            "उनले आज २०८३ साल हो भन्ने कुरा गरे।\n"
            "नयाँ पुस्तक मैले पसल। बाट हिजो किनेको होइन।\n"
            "हाम्रो स्वास्थ्य सम्बन्धी जनचेतना मूलक कार्यक्रमहरूको विवरण आयो।\n"
            "यहाँ हिजो पानी परेको थियो।\n"
        )
        stats = prepare(self.src, self.dst, [self.dev, self.test], 2)
        self.assertEqual(self.dst.read_text(), "यहाँ हिजो पानी परेको थियो\n")
        self.assertEqual(stats["exact_prompt_lines"], 1)
        self.assertEqual(stats["word_overlap_lines"], 2)
        self.assertEqual(stats["character_overlap_lines"], 1)
        self.assertEqual(before, [f.read_bytes() for f in (self.dev, self.test)])

    def test_dedup_clean_digits_noise_partial_utf8_and_order(self):
        first = "नेपालमा २०८२ साल सुरु भयो"
        second = "मैले GPS प्रयोग गरें"
        self.src.write_bytes((
            f"{first}। {second}!\n"
            "नेपालमा 2082 साल सुरु भयो।\n"
            "वेबसाइट https://example.com मा हेर्नुहोस्।\n"
            "आज यो नम्बर ९८०-१२३-४५६७ मा फोन गर्नुस्।\n"
            "यो यो यो यो यो यो\n"
            "English only sentence here.\n"
            "ठीक छ\n\n"
        ).encode() + b"\xe0\xa4")
        stats = prepare(self.src, self.dst, [self.dev], 1)
        self.assertEqual(self.dst.read_text(), f"{first}\nमैले gps प्रयोग गरें\n")
        self.assertEqual(stats["output_sha256"], hashlib.sha256(self.dst.read_bytes()).hexdigest())
        self.assertEqual(stats["source_sha256"], hashlib.sha256(self.src.read_bytes()).hexdigest())
        self.assertEqual(stats["duplicate_sentences"], 1)
        self.assertEqual(stats["contact_or_markup_lines"], 2)
        self.assertEqual(stats["partial_tail_bytes"], 2)
        self.assertEqual(stats["words"], 9)
        self.assertEqual(stats, prepare(self.src, self.dst, [self.dev], 2))

    def test_do_not_clobber_inputs_or_prior_output_on_error(self):
        self.src.write_bytes("पहिलो वाक्य यही हो।\n".encode() + b"\xff\n")
        self.dst.write_text("previous")
        with self.assertRaises(ValueError):
            prepare(self.src, self.dev, [self.dev], 1)
        with self.assertRaises(UnicodeDecodeError):
            prepare(self.src, self.dst, [self.dev], 1)
        self.assertEqual(self.dst.read_text(), "previous")
        self.test.write_text("")
        with self.assertRaises(ValueError):
            prepare(self.src, self.dst, [self.test], 1)
        self.assertEqual(self.dst.read_text(), "previous")


if __name__ == "__main__":
    unittest.main()
