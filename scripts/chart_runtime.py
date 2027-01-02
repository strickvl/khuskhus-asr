# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.10.8"]
# ///
"""Draw the experimental CPU comparison from aggregate results only."""
from __future__ import annotations

from charts import BASE, GRID, INK, MUTED, OUTPUT, RESCORE, label, panel, report, save
from matplotlib.patches import Rectangle


def speed_rows(hosts):
    for host, name in (("arm", "Apple M5 Pro"), ("amd", "Ryzen 9 7950X")):
        if host not in hosts:
            continue
        tests = hosts[host]["timings"]
        for title, run, mode in (
            ("None", "current", "file"),
            ("Read speech", "current", "rescore"),
            ("Interviews", "interview", "interview"),
        ):
            data = tests[run]
            cfg = data["settings"]
            if (data["audio_s"], cfg["threads"], cfg["jobs"], cfg["rounds"], cfg["clips"]) != (220.56, 4, 1, 8, 20):
                raise ValueError("Check speed comparison conditions")
            pair = [data["medians"][mode + "/" + key] for key in ("stock", "native")]
            if any(row["first_changes_vs_stock"] or row["changed_between_rounds"] for row in pair):
                raise ValueError("Compared words differ")
            yield name, title, pair[0]["wall_s"], pair[1]["wall_s"]


def speed(hosts):
    rows = list(speed_rows(hosts))
    height = 197 + len(rows) * 58
    ax = panel(height, "Time to transcribe 3 minutes 41 seconds of speech",
               "20 FLEURS clips  ·  Four threads  ·  Median of eight warm runs  ·  Shorter is faster")
    for x, name in ((26, "Processor"), (230, "Text model"), (730, "Original"), (914, "Optimized")):
        label(ax, x, 102, name, 12, MUTED, True, "right" if x >= 730 else "left")
    scale = 258 / max(max(a, b) for _, _, a, b in rows)
    last = None
    for i, (device, mode, old, new) in enumerate(rows):
        y = 154 + i * 58
        if device != last:
            if last:
                ax.hlines(y - 29, 26, 914, color=GRID, lw=0.9)
            label(ax, 26, y, device, 14, INK, True)
            last = device
        label(ax, 230, y, mode)
        for offset, value, color in ((-13, old, BASE), (2, new, RESCORE)):
            ax.add_patch(Rectangle((373, y + offset), scale * value, 11, color=color, lw=0))
        label(ax, 730, y, f"{old:.2f} s", 14, MUTED, False, "right")
        label(ax, 914, y, f"{new:.2f} s", 14, RESCORE, True, "right")
    label(ax, 26, height - 31, "Both runners used the same weights in each pair. The interview scorer is experimental.",
          12, MUTED)
    return ax


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    data = report("fast")["hosts"]
    if set(data) != {"arm", "amd"}:
        raise ValueError("Expected both processors")
    save(speed(data), "fast")
