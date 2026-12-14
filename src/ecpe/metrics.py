"""Evaluation metrics."""

from __future__ import annotations

import torch


def prf(n_correct, n_predicted, n_gold):
    """Precision, recall and F1 from counts. A ratio with a zero denominator is 0."""
    p = n_correct / n_predicted if n_predicted else 0.0
    r = n_correct / n_gold if n_gold else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def binary_metrics(y_true, y_pred, mask=None):
    """Accuracy, precision, recall and F1 of the positive class.

    Args:
        y_true, y_pred: tensors of 0/1 labels with the same shape.
        mask: optional boolean tensor of that shape; positions where it is False are ignored.
    """
    y_true, y_pred = torch.as_tensor(y_true), torch.as_tensor(y_pred)
    if mask is not None:
        y_true, y_pred = y_true[mask], y_pred[mask]
    n_correct = int(((y_true == 1) & (y_pred == 1)).sum())
    acc = float((y_true == y_pred).float().mean()) if y_true.numel() else 0.0
    return (acc, *prf(n_correct, int((y_pred == 1).sum()), int((y_true == 1).sum())))


def pair_filter_metrics(y_true, y_pred, n_gold):
    """Metrics of a two-step pipeline, before and after the pair filter.

    The candidates are the pairs proposed by the first step. ``y_true`` marks the ones
    that are gold pairs and ``y_pred`` the ones the filter keeps. ``n_gold`` is the
    number of gold pairs in the evaluated documents, including those the first step
    never proposed, so recall is bounded by the first step.

    Returns:
        dict: ``p``, ``r``, ``f1`` after filtering; ``o_p``, ``o_r``, ``o_f1`` for the
        unfiltered candidates; ``keep_rate``, the share of candidates the filter keeps.
    """
    y_true, y_pred = torch.as_tensor(y_true), torch.as_tensor(y_pred)
    n_candidates = y_true.numel()
    n_candidate_gold = int((y_true == 1).sum())
    n_kept = int((y_pred == 1).sum())
    n_correct = int(((y_true == 1) & (y_pred == 1)).sum())

    p, r, f1 = prf(n_correct, n_kept, n_gold)
    o_p, o_r, o_f1 = prf(n_candidate_gold, n_candidates, n_gold)
    keep_rate = n_kept / n_candidates if n_candidates else 0.0
    return {"p": p, "r": r, "f1": f1, "o_p": o_p, "o_r": o_r, "o_f1": o_f1, "keep_rate": keep_rate}
