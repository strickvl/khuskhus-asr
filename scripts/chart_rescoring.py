# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.10.8"]
# ///
"""Compare the fixed CPU modes within each evaluation, using aggregate counts."""
from __future__ import annotations

import math

from charts import FILE, GRID, INK, MUTED, OUTPUT, RESCORE, label, panel, report, save
from matplotlib.patches import Rectangle


def rates(table, modes):
    rows = [table[k] for k in modes]
    if len({(r["n"], r["words"]) for r in rows}) != 1:
        raise ValueError("Check evaluation populations")
    if any(not math.isclose(r["wer"], 100 * r["word_errors"] / r["words"]) for r in rows):
        raise ValueError("Inconsistent error rate")
    return rows[0]["n"], *(r["wer"] for r in rows)


def results():
    labels = {
        "test_fleurs": "FLEURS", "test_pvspeech": "PVSpeech", "test_slr43": "OpenSLR 43",
        "test_slr54": "OpenSLR 54", "test_iv": "IndicVoices", "test_neptel": "Phone calls",
        "test_nepbench": "Mixed lectures",
    }
    tests = report("interviews")["tests"]
    if set(tests) != set(labels):
        raise ValueError("Check the fixed test set")
    for key, name in labels.items():
        scores = tests[key]["results"]
        yield name, *rates(scores, ("khuskhus", "khuskhus-lm", "khuskhus-spoken"))
    yield "Podcasts", *rates(report("podcasts")["systems"], ("file", "rescore", "interview"))


def figure():
    ax = panel(588, "Which text model helps?",
               "Word error rate  ·  Same speech weights in every mode  ·  Lower is better")
    label(ax, 26, 102, "Test set", 12, MUTED, True)
    for x, name, color in [(242, "Clips", MUTED), (350, "File", INK), (450, "Reading", FILE),
                           (566, "Interview", RESCORE)]:
        label(ax, x, 102, name, 12, color, True, "right")
    label(ax, 765, 102, "Change from file mode (points)", 12, MUTED, True, "center")
    scale = 45
    zero = 803
    for tick in (-4, -2, 0, 2):
        x = zero + tick * scale
        ax.vlines(x, 122, 504, lw=1 if not tick else 0.6, color=GRID if tick else MUTED, zorder=0)
        label(ax, x, 521, f"{tick:+d}".replace("-", "−") if tick else "0", 11, MUTED, False, "center")
    for i, (name, n, plain, reading, interview) in enumerate(results()):
        y = 147 + i * 48
        if name == "Podcasts":
            ax.hlines(y - 24, 26, 914, color=GRID, lw=0.9)
        label(ax, 26, y, name, 14)
        label(ax, 242, y, f"{n:,}", 13, MUTED, False, "right")
        best = min(plain, reading, interview)
        for x, value in ((350, plain), (450, reading), (566, interview)):
            label(ax, x, y, f"{value:.2f}%", 14, INK, math.isclose(value, best), "right")
        for offset, rate, color in ((-12, reading, FILE), (2, interview, RESCORE)):
            delta = rate - plain
            if not -4 <= delta <= 2:
                raise ValueError("Change is outside the axis")
            ax.add_patch(Rectangle((zero, y + offset), scale * delta, 10, color=color, lw=0))
    label(ax, 26, 553, "Bold marks the lowest error rate. Podcasts ran on a Mac. The other seven tests ran on Linux.",
          12, MUTED)
    return ax


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    save(figure(), "second-pass")
