"""Combine independent beam searches of the same recording at three speeds."""
from __future__ import annotations

import math

from nepali import normalize


def logsum(scores: list[float]) -> float:
    top = max(scores)
    return top + math.log(math.fsum(math.exp(s - top) for s in scores))


def pool_views(views: list[list[dict]]) -> list[dict]:
    """Average probabilities on the union of complete normalized transcripts.

    Retain the raw text and score of every beam so each search can be checked.
    A view without a completed transcript casts no vote. If all fail, preserve
    the original order and let the caller apply its token-limit policy.
    """
    if len(views) != 3 or not views[0] or len({len(v) for v in views}) != 1:
        raise ValueError("Expected three equally sized nonempty beam lists")
    votes: dict[str, list[float]] = {}
    candidates = []
    active = 0
    for view, options in enumerate(views):
        if not all(math.isfinite(c["score"]) for c in options):
            raise ValueError("Invalid beam score")
        complete = [c["score"] for c in options if not c["truncated"]]
        if complete:
            active += 1
            total = logsum(complete)
        for rank, c in enumerate(options):
            candidates.append(dict(c, view=view, rank=rank, view_score=c["score"]))
            if not c["truncated"]:
                votes.setdefault(normalize(c["text"]), []).append(c["score"] - total)
    if not active:
        return candidates
    scores = {s: logsum(values) - math.log(active) for s, values in votes.items()}
    for c in candidates:
        if not c["truncated"]:
            c["score"] = scores[normalize(c["text"])]
    # Ties prefer the first raw realization, starting with the original speed.
    return sorted(candidates, key=lambda c: (c["truncated"], -c["score"]))


def verify_pool(options: list[dict], beams: int) -> int:
    """Rebuild the pooled list from the stored search results and count failed views."""
    ordered = sorted(options, key=lambda c: (c["view"], c["rank"]))
    if len(ordered) != 3 * beams or beams < 1:
        raise ValueError("Wrong number of pooled candidates")
    groups = []
    for start in range(0, len(ordered), beams):
        group = []
        for c in ordered[start:start + beams]:
            item = {k: v for k, v in c.items() if k not in ("view", "rank", "view_score")}
            item["score"] = c["view_score"]
            group.append(item)
        groups.append(group)
    if options != pool_views(groups):
        raise ValueError("Pooled scores or ranks changed")
    return sum(all(c["truncated"] for c in view) for view in groups)
