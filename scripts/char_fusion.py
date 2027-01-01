"""Supply character probabilities while the optional large model searches its beams."""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from language_model import load_lm
from nepali import training_text


def signature(folder: Path, scale: float, bonus: float) -> dict:
    return {"scale": scale, "bonus": bonus, "algorithm": "add-logp-v1",
            **{name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in ("bpe.model", "best.pt")}}


def load(folder: Path, scale: float, tokenizer, device: str, bonus: float = 0.):
    lm, sp, _ = load_lm(folder / "best.pt", folder / "bpe.model", device)
    if sp.encode("क ख", out_type=str) != ["क", "▁", "ख"]:
        raise ValueError("Beam fusion needs a character model without an initial space")
    vocab = tokenizer.get_vocab()
    mapping = torch.full((len(tokenizer),), sp.unk_id(), dtype=torch.long)
    for symbol, idx in vocab.items():
        if len(symbol) == 1:
            piece = "▁" if symbol == " " else training_text(symbol)
            # Punctuation is absent from the character LM's training text.
            # Consume only letters, numbers, marks and the explicit space.
            mapping[idx] = sp.piece_to_id(piece) if piece else -1
    mapping[tokenizer.eos_token_id] = sp.eos_id()
    if any(mapping[vocab[s]].item() == sp.unk_id() for s in "अकहम "):
        raise ValueError("The speech and character vocabularies do not match")
    return lm, mapping.to(device), sp.bos_id(), scale, bonus


class CharacterFusion:
    """Recompute short beam prefixes so a beam reorder cannot inherit the wrong state."""

    def __init__(self, prompt_length, model, mapping, bos, scale, bonus=0.):
        self.prompt_length = prompt_length
        self.model = model
        self.mapping = mapping
        self.bos = bos
        self.scale = scale
        self.bonus = bonus
        self.active = mapping.ge(0)
        self.ids = mapping.clamp_min(0)

    def __call__(self, input_ids, scores):
        prev = self.mapping[input_ids[:, self.prompt_length:]]
        # Ignore punctuation without synchronizing each beam with the CPU.
        # Map ignored tokens to the unused last column. BOS stays at index 0.
        keep = prev.ge(0)
        ends = keep.long().sum(1)
        prefix = prev.new_zeros((len(prev), prev.shape[1] + 2))
        prefix[:, 0] = self.bos
        prefix.scatter_(1, keep.cumsum(1).masked_fill(~keep, prefix.shape[1] - 1), prev.clamp_min(0))
        # Training and search use the same next-character predictor. Its last
        # input column is reserved for a target, so the discarded marks stay there.
        logits = self.model(prefix)[torch.arange(len(prev), device=prev.device), ends]
        prior = logits.float().log_softmax(-1).index_select(1, self.ids) + self.bonus
        # Preserve evidence across prefixes. Normalizing again would erase
        # the penalty for being confident about an implausible continuation.
        return (scores.float() + self.scale * prior.masked_fill(~self.active, 0.)).to(scores.dtype)


class OriginalSpeedPrior:
    """Keep the other searches independent of the character model."""

    def __init__(self, prior: CharacterFusion, views: int, beams: int):
        self.prior = prior
        self.shape = (-1, views, beams)

    def __call__(self, input_ids, scores):
        original_ids = input_ids.unflatten(0, self.shape)[:, 0]
        result = scores.clone()
        original = result.unflatten(0, self.shape)[:, 0]
        updated = self.prior(original_ids.flatten(0, 1), original.flatten(0, 1))
        original.copy_(updated.reshape_as(original))
        return result
