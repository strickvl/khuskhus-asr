"""Recompute the highlighted comparisons from the public reports with Python 3.10+.

Run python3 -I -S tests/audit_release.py from a GitHub checkout. No network,
training files or third-party packages are needed. This checks recorded totals
and digests. It cannot verify the original predictions or time the hardware.
"""
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path: str) -> str:
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def read(name: str) -> dict:
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def wer(row: dict, err: str = "word_errors") -> float:
    v = round(row[err] * 100 / row["words"], 2)
    assert v == round(row["wer"], 2)
    return v


def pair(rows: dict, old: str, new: str) -> tuple[float, float, int]:
    before, after = rows[old], rows[new]
    assert before["words"] == after["words"] and before["n"] == after["n"]
    return wer(before), wer(after), before["word_errors"] - after["word_errors"]


def check_sources() -> None:
    hashes = {}
    frozen = read("selector-frozen")
    assert frozen["release_sha256"] == digest("results/selection.json")
    for group in (read("selection")["decoder_hashes"], frozen["code"]):
        for path, expected in group.items():
            assert hashes.setdefault(path, expected) == expected, path
    for name in ("fast", "selector"):
        for line in (ROOT / f"configs/{name}-runtime.sha256").read_text().splitlines():
            expected, path = line.split("  ", 1)
            assert hashes.setdefault(path, expected) == expected, path
    for path, expected in hashes.items():
        assert digest(path) == expected, path
    print(len(hashes), "source, configuration and evaluation files match their recorded digests.")


def check_scores() -> None:
    cpu = read("test_fleurs")["results"]
    assert pair(cpu, "parent", "khuskhus") == (32.66, 23.80, 1187)
    assert pair(cpu, "khuskhus", "khuskhus-lm") == (23.80, 20.85, 394)
    a = read("selector-test")
    assert a["selector_sha256"] == digest("results/selector-frozen.json")
    x, y = "khuskhus-accuracy", "khuskhus-selector-v1"
    main = a["tests"]["test_fleurs"]
    compare = a["overlapping_ltdi"]
    assert compare["n_utterances"] == 334 and main[x]["n"] == main[y]["n"] == 726
    assert len(a["tests"]) == 7
    assert pair(main, x, y) == (18.15, 17.74, 54)
    assert all(pair(rows, x, y)[-1] > 0 for rows in a["tests"].values())
    assert compare[x]["words"] == compare[y]["words"] == 5871
    assert (
        wer(compare[x], "capped_word_errors"),
        wer(compare[y], "capped_word_errors"),
    ) == (17.36, 16.88)
    # Check every integer that rounds to the published percentage.
    target = [n for n in range(5872) if round(100 * n / 5871, 2) == 16.44]
    assert target == [965] and compare[y]["capped_word_errors"] - target[0] + 1 == 27
    assert compare[y]["predictions_sha256"] == main[y]["predictions_sha256"]
    iv = read("interviews")["tests"]["test_iv"]["results"]
    assert pair(iv, "khuskhus", "khuskhus-spoken") == (18.35, 17.47, 546)
    assert iv["khuskhus"]["n"] == 4560 and (
        iv["khuskhus"]["empty"],
        iv["khuskhus-spoken"]["empty"],
    ) == (35, 38)
    ng = read("nepglish")
    assert (
        not ng["meets_targets"]
        and pair(ng["dev_fleurs"], "ng-original", "ng-updated")[-1] == -180
    )
    for title, row, baseline, candidate in [
        ("FLEURS GPU", main, x, y),
        ("IndicVoices interview", iv, "khuskhus", "khuskhus-spoken"),
    ]:
        older, newer, fewer = pair(row, baseline, candidate)
        print(
            f"{title} word error went from {older:.2f}% to {newer:.2f}% ({fewer} fewer errors)."
        )
    gap = compare[y]["capped_word_errors"] - target[0] + 1
    print(f"Beating 16.44% on LTDI would take {gap} more net corrections.")
    print(
        "All seven selector comparisons and the bilingual trade-off agree with the reports."
    )


def check_cpu_time() -> None:
    for host, wanted in (("arm", (2.90, 1.53, 1.90)), ("amd", (3.06, 1.66, 1.85))):
        d = read("fast")["hosts"][host]
        r = d["timings"]["current"]
        assert (
            r["audio_s"] == 220.56
            and r["settings"]["rounds"] == 8
            and r["settings"]["threads"] == 4
        )
        file = [r["medians"]["file/" + k] for k in ("stock", "native")]
        assert (
            file[1]["first_changes_vs_stock"] == 0
            and file[0]["first_output_sha256"] == file[1]["first_output_sha256"]
        )
        before, after = [statistics.median(v["rounds_s"]) for v in file]
        assert tuple(round(t, 2) for t in (before, after, before / after)) == wanted
        assert (
            sum(metrics["matched"] for metrics in d["standalone_check"].values())
            == 1031
        )
        machine = "M5 Pro" if host == "arm" else "Ryzen 9"
        print(
            f"{machine} file decoding fell from {before:.2f} s to {after:.2f} s ({before / after:.2f}x throughput)."
        )
    standalone = read("standalone-threads")
    build = standalone["build"]
    assert all(standalone[k]["build"] == build["sha256"] for k in ("short", "checks", "timing"))
    assert all(digest(path) == expected for path, expected in build["patches"].items())
    matches = standalone["checks"]["matches"]
    assert sum(r["files"] for r in matches.values()) == 1031
    assert sum(r["words"] for r in matches.values()) == 18478
    timing = standalone["timing"]
    for mode in ("standard", "eight"):
        for field in ("wall_s", "cpu_s"):
            totals = [sum(clip[mode][field] for clip in trial.values()) for trial in timing["trials"]]
            assert abs(statistics.median(totals) - timing["medians"][mode][field]) < 1e-6


def check_gpu_runs() -> None:
    speed = read("selector-speed")
    assert speed["selector_sha256"] == digest("results/selector-frozen.json")
    test = read("selector-test")["tests"]["test_fleurs"]["khuskhus-selector-v1"]
    runs = speed["runs"]
    assert {name for name, run in runs.items() if run["n"] == 726} == {
        "test-dual",
        "test-mem",
    }
    assert {v["sha256"] for v in runs.values() if v["n"] == 726} == {
        test["predictions_sha256"]
    }
    assert len({v["sha256"] for v in runs.values() if v["n"] == 305}) == 1
    assert [
        round(runs["dev-" + k]["elapsed_s"]) for k in ("shared", "graphs", "dual")
    ] == [846, 626, 347]
    assert [
        round(runs["test-" + k]["sampled_gpu_process_mib"] / 1024, 2)
        for k in ("dual", "mem")
    ] == [23.50, 10.82]
    print("Both GPU runs recorded the same test output hash as the frozen selector.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python without -O so every check runs.")
    check_sources()
    check_scores()
    check_cpu_time()
    check_gpu_runs()
