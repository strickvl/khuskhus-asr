# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.10.8"]
# ///
"""Regenerate the public figures with uv run scripts/charts.py. No recordings required."""
import json
from pathlib import Path
from statistics import median

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/charts"
INK, MUTED, GRID = "#13253D", "#496075", "#D7E1E9"
FILE, RESCORE, WORSE, BASE = "#2457AC", "#007669", "#AD471F", "#8497AB"
WIDTH = 940


def report(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def label(ax, x, y, value, size=14, color=INK, bold=False, align="left"):
    ax.text(x, y, value, fontsize=size, color=color, va="center", ha=align,
            weight="bold" if bold else "normal")


def panel(height, title, caption):
    fig = Figure(figsize=(WIDTH / 96, height / 96), dpi=192, facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(height, 0))
    ax.set_axis_off()
    label(ax, 26, 34, title, 19, bold=True)
    label(ax, 26, 67, caption, 13, MUTED)
    ax.hlines(121, 26, WIDTH - 26, color=GRID, lw=0.9)
    return ax


def save(ax, name):
    ax.figure.savefig(OUTPUT / f"{name}.png", metadata={"Software": "KhusKhus"})


def compact():
    scores = report("test_fleurs")["results"]
    files = report("selection")["files"]

    def size(prefix, rescore=False):
        model = files[f"models/{prefix}.tzf.gz"]["bytes"]
        lm = sum(f["bytes"] for name, f in files.items() if name.startswith(f"models/{prefix}-lm/"))
        return model + (lm if rescore else 0)

    # External file inventories are in docs/baselines.md. All exclude voice detectors.
    rows = [
        ("khuskhus", "KhusKhus", size("khuskhus-ne"), FILE),
        ("khuskhus-lm", "KhusKhus + rescoring", size("khuskhus-ne", True), RESCORE),
        ("parent", "TinyASR-ne", size("control-ne"), BASE),
        ("parent-lm", "TinyASR-ne + rescoring", size("control-ne", True), BASE),
        ("shrota-web-beam", "Shrota Swara", 66_239_168, BASE),
        ("shruti", "Shruti Nepali", 29_659_796, BASE),
        ("ratna", "Ratna", 35_097_904, BASE),
    ]
    ax = panel(491, "Compact recognizers on Nepali FLEURS",
               "726 recordings of read speech  ·  Linux CPU  ·  Lower word error is better")
    label(ax, 26, 102, "Recognizer", 12, MUTED, True)
    label(ax, 300, 102, "Word error rate", 12, MUTED, True)
    label(ax, 914, 102, "Model files", 12, MUTED, True, "right")
    for i, (key, name, nbytes, color) in enumerate(sorted(rows, key=lambda row: scores[row[0]]["wer"])):
        y = 149 + i * 46
        rate = scores[key]["wer"]
        ink = color if color != BASE else INK
        label(ax, 26, y, name, 14, ink, color != BASE)
        ax.add_patch(Rectangle((300, y - 10), 7.05 * rate, 20, color=color, lw=0))
        label(ax, 312 + 7.05 * rate, y, f"{rate:.2f}%", 14, ink, True)
        label(ax, 914, y, f"{nbytes / 2**20:.2f} MiB", 14, INK, False, "right")
    label(ax, 26, 466, "Sizes include scoring files where used. TinyASR also uses a 2.10 MiB voice detector.", 12, MUTED)
    save(ax, "compact")


def recordings():
    domains = {
        "pvspeech": "PVSpeech", "fleurs": "FLEURS", "slr43": "OpenSLR 43", "slr54": "OpenSLR 54",
        "nepbench": "Mixed lectures", "neptel": "Phone calls", "iv": "IndicVoices",
    }
    rows = []
    for key, name in domains.items():
        scores = report(f"test_{key}")["results"]
        a, b = scores["khuskhus"], scores["khuskhus-lm"]
        assert (a["n"], a["words"]) == (b["n"], b["words"])
        rows.append((b["wer"] - a["wer"], name, a["n"], a["wer"], b["wer"]))
    ax = panel(494, "When does rescoring help?",
               f"KhusKhus  ·  {sum(r[2] for r in rows):,} recordings  ·  Change in word error rate, in percentage points")
    label(ax, 26, 102, "Test set", 12, MUTED, True)
    for x, name, color in [(253, "Clips", MUTED), (350, "File", FILE), (460, "Rescored", RESCORE)]:
        label(ax, x, 102, name, 12, color, True, "right")
    label(ax, 515, 102, "Fewer errors", 12, RESCORE, True)
    label(ax, 914, 102, "More errors", 12, WORSE, True, "right")
    zero = 741
    ax.vlines(zero, 121, 448, color=MUTED, lw=1)
    for i, (delta, name, n, plain, tuned) in enumerate(sorted(rows)):
        y = 149 + i * 46
        color = RESCORE if delta < 0 else WORSE
        label(ax, 26, y, name)
        label(ax, 253, y, f"{n:,}", 13, MUTED, False, "right")
        label(ax, 350, y, f"{plain:.2f}%", 14, INK, delta > 0, "right")
        label(ax, 460, y, f"{tuned:.2f}%", 14, INK, delta < 0, "right")
        end = zero + 48 * delta
        ax.add_patch(Rectangle((zero, y - 10), end - zero, 20, color=color, lw=0))
        label(ax, end + (-10 if delta < 0 else 10), y, f"{delta:+.2f}".replace("-", "−"),
              13, color, True, "right" if delta < 0 else "left")
    label(ax, 26, 468, "Bold marks the lower error rate in each row. Changes use the unrounded scores.", 12, MUTED)
    save(ax, "recordings")


def speed():
    data = report("cpu-speed")
    ax = panel(319, "How much audio can a CPU transcribe in one second?",
               f"{data['device']}  ·  {data['threads']} threads  ·  {data['clips']} short clips  ·  "
               f"{data['rounds']} rounds after warm-up")
    label(ax, 26, 102, "KhusKhus mode", 12, MUTED, True)
    label(ax, 210, 102, "Median speed", 12, MUTED, True)
    label(ax, 914, 102, "Range", 12, MUTED, True, "right")
    modes = [("compact", "File", FILE), ("fused", "Rescored", RESCORE), ("live", "Live replay", "#60529A")]
    for i, (key, name, color) in enumerate(modes):
        y = 150 + 49 * i
        rates = data["wall_x"][key]
        assert len(rates) == data["rounds"]
        value = median(rates)
        label(ax, 26, y, name, 14, color, True)
        ax.add_patch(Rectangle((210, y - 10), value * 5.85, 20, color=color, lw=0))
        label(ax, 222 + value * 5.85, y, f"{value:.2f}×", 14, color, True)
        label(ax, 914, y, f"{min(rates):.2f}–{max(rates):.2f}×", 14, INK, False, "right")
    label(ax, 26, 292, "Includes file loading and conversion. Live replay feeds 320 ms chunks without waiting.", 12, MUTED)
    save(ax, "speed")


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    compact()
    recordings()
    speed()
