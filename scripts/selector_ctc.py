"""Sum CTC paths for exact Unicode strings, including all wordpiece segmentations."""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def marginals(log_probs: np.ndarray, vocabulary: list[str], texts: list[str], blank: int) -> list[float]:
    """Return one log probability per target, sharing states for common prefixes.

    The caller supplies word boundaries (e.g. ▁) and T × V log probabilities.
    All pieces except the blank are literal. A trailing blank may be omitted
    from the vocabulary if its column is present in the probabilities.
    """
    frames = np.asarray(log_probs, dtype=np.float64)
    if frames.ndim != 2 or not 0 <= blank < frames.shape[1]:
        raise ValueError("Expected T × V log probabilities and a valid blank column")
    trailing_blank = len(vocabulary) == blank == frames.shape[1] - 1
    if len(vocabulary) != frames.shape[1] and not trailing_blank:
        raise ValueError("Vocabulary and CTC columns do not match")
    if np.isnan(frames).any() or np.isposinf(frames).any():
        raise ValueError("Invalid CTC log probabilities")
    if not texts:
        return []

    by_piece = defaultdict(list)
    for token, piece in enumerate(vocabulary):
        if token != blank:
            by_piece[piece].append(token)
    sizes = sorted(set(map(len, by_piece)))

    # A state records the exact output prefix and the previous frame's ID.
    # Keep duplicate spellings distinct, since CTC collapses by ID.
    groups: dict[str, range] = {}
    labels, offsets, parents = [], [], []
    for text in texts:
        for end in range(len(text) + 1):
            prefix = text[:end]
            if prefix in groups:
                continue
            first = len(labels)
            for size in sizes:
                if size > end:
                    break
                labels.extend(by_piece.get(prefix[end - size:], ()))
            labels.append(blank)
            group = groups[prefix] = range(first, len(labels))
            for state in group:
                offsets.append(len(parents))
                token = labels[state]
                if token == blank:
                    parents.extend(group)  # A blank leaves the prefix unchanged.
                else:
                    parents.append(state)  # The same token continues without emitting.
                    previous = prefix[:end - len(vocabulary[token])]
                    parents.extend(i for i in groups[previous] if labels[i] != token)

    # Each state's incoming transitions occupy one contiguous run in parents.
    ids, starts, indices = (np.asarray(x, dtype=np.intp) for x in (labels, offsets, parents))
    scores = np.full(len(ids), -np.inf)
    scores[groups[""][-1]] = 0.0  # Before frame zero, the empty prefix ends in blank.
    for frame in frames:
        scores = frame[ids] + np.logaddexp.reduceat(scores[indices], starts)
    return [float(np.logaddexp.reduce(scores[groups[text]])) for text in texts]


def marginal(log_probs: np.ndarray, vocabulary: list[str], text: str, blank: int) -> float:
    """Return log P(text | audio), or negative infinity for an impossible target."""
    return marginals(log_probs, vocabulary, [text], blank)[0]
