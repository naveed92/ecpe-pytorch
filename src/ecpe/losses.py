"""Loss functions. All of them take logits and integer class labels."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ecpe.utils import lengths_to_mask


def masked_cross_entropy(logits, targets, mask, negative_weight=1.0, normalizer=None):
    """Cross-entropy summed over the positions where ``mask`` is True.

    Args:
        logits: ``(..., n_class)`` unnormalised scores.
        targets: ``(...)`` integer labels.
        mask: ``(...)`` boolean, False for padded positions.
        negative_weight: weight of the positions whose label is 0.
        normalizer: value the sum is divided by; defaults to the number of valid positions.
    """
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none")
    weight = mask.reshape(-1).to(loss.dtype)
    if negative_weight != 1.0:
        weight = weight * torch.where(targets.reshape(-1) == 0, negative_weight, 1.0)
    if normalizer is None:
        normalizer = mask.sum()
    return (loss * weight).sum() / normalizer


def clause_loss(logits, targets, doc_lens):
    """Mean cross-entropy over the real clauses of each document.

    Args:
        logits: ``(batch, max_doc_len, n_class)``
        targets: ``(batch, max_doc_len)``
        doc_lens: ``(batch,)``
    """
    return masked_cross_entropy(logits, targets, lengths_to_mask(doc_lens, logits.shape[1]))


def pair_grid_loss(logits, targets, doc_lens, negative_weight=1.0):
    """Cross-entropy over the clause-pair grid of each document.

    Negative pairs vastly outnumber positive ones, so they are scaled by
    ``negative_weight``. Following Singh et al. (2021) the sum is divided by the number
    of clauses in the batch rather than the number of pairs.

    Args:
        logits: ``(batch, max_doc_len, max_doc_len, n_class)``
        targets: ``(batch, max_doc_len, max_doc_len)``
        doc_lens: ``(batch,)``
    """
    clause_mask = lengths_to_mask(doc_lens, logits.shape[1])
    mask = clause_mask.unsqueeze(2) & clause_mask.unsqueeze(1)
    return masked_cross_entropy(logits, targets, mask, negative_weight, normalizer=doc_lens.sum())


class E2ELoss(nn.Module):
    """Weighted sum of the emotion, cause and pair losses of the end-to-end model."""

    def __init__(self, emotion_weight=1.0, cause_weight=1.0, pair_weight=2.5, diminish_factor=0.4):
        super().__init__()
        self.emotion_weight = emotion_weight
        self.cause_weight = cause_weight
        self.pair_weight = pair_weight
        self.diminish_factor = diminish_factor

    def forward(self, logits_emotion, logits_cause, logits_pair, y_emotion, y_cause, y_pair, doc_lens):
        return (
            self.emotion_weight * clause_loss(logits_emotion, y_emotion, doc_lens)
            + self.cause_weight * clause_loss(logits_cause, y_cause, doc_lens)
            + self.pair_weight * pair_grid_loss(logits_pair, y_pair, doc_lens, self.diminish_factor)
        )
