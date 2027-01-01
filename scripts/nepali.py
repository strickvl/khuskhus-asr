"""Shared orthographic rules. Never delete Devanagari combining marks."""
from __future__ import annotations

import unicodedata as ud

TO_ASCII = str.maketrans("०१२३४५६७८९", "0123456789")
TO_DEVA = str.maketrans("0123456789", "०१२३४५६७८९")


def normalize(text: str) -> str:
    """Fold digit script and case, drop format controls, separate punctuation."""
    text = ud.normalize("NFC", text.casefold()).translate(TO_ASCII)
    chars = []
    for c in text:
        category = ud.category(c)
        if category == "Cf":
            continue
        chars.append(c if category[0] in "LMN" else " ")
    return " ".join("".join(chars).split())


def training_text(text: str) -> str:
    """Use one digit script in the model. Keep Latin acronyms and code-switches."""
    return normalize(text).translate(TO_DEVA)
