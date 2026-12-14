import math

import pytest
import torch
import torch.nn.functional as F

from ecpe.losses import E2ELoss, clause_loss, masked_cross_entropy, pair_grid_loss
from ecpe.metrics import binary_metrics, pair_filter_metrics, prf
from ecpe.utils import lengths_to_mask


def test_lengths_to_mask():
    mask = lengths_to_mask(torch.tensor([1, 3, 0]), 4)
    assert mask.tolist() == [[True, False, False, False], [True, True, True, False], [False] * 4]
    assert lengths_to_mask(torch.tensor([2, 1])).shape == (2, 2)


def test_clause_loss_ignores_padded_clauses():
    logits = torch.randn(2, 4, 2)
    targets = torch.randint(0, 2, (2, 4))
    doc_lens = torch.tensor([4, 2])
    loss = clause_loss(logits, targets, doc_lens)

    expected = (
        F.cross_entropy(logits[0], targets[0], reduction="sum")
        + F.cross_entropy(logits[1, :2], targets[1, :2], reduction="sum")
    ) / 6
    assert torch.isclose(loss, expected)

    changed = logits.clone()
    changed[1, 2:] += 50.0
    assert torch.isclose(clause_loss(changed, targets, doc_lens), loss)


def test_masked_cross_entropy_down_weights_negatives():
    logits = torch.zeros(1, 4, 2)  # every position costs log(2)
    targets = torch.tensor([[1, 0, 0, 0]])
    mask = torch.ones(1, 4, dtype=torch.bool)
    loss = masked_cross_entropy(logits, targets, mask, negative_weight=0.5, normalizer=1)
    assert math.isclose(loss.item(), (1 + 3 * 0.5) * math.log(2), rel_tol=1e-6)


def test_pair_grid_loss_only_counts_pairs_inside_the_document():
    logits = torch.zeros(1, 3, 3, 2)
    targets = torch.zeros(1, 3, 3, dtype=torch.long)
    targets[0, 0, 1] = 1
    doc_lens = torch.tensor([2])  # a 2 x 2 grid of valid pairs, normalised by 2 clauses
    loss = pair_grid_loss(logits, targets, doc_lens, negative_weight=1.0)
    assert math.isclose(loss.item(), 4 * math.log(2) / 2, rel_tol=1e-6)

    changed = logits.clone()
    changed[0, 2] += 50.0
    changed[0, :, 2] += 50.0
    assert torch.isclose(pair_grid_loss(changed, targets, doc_lens), loss)


def test_e2e_loss_is_a_weighted_sum_and_differentiable():
    logits_e = torch.randn(2, 3, 2, requires_grad=True)
    logits_c = torch.randn(2, 3, 2, requires_grad=True)
    logits_p = torch.randn(2, 3, 3, 2, requires_grad=True)
    y_e, y_c = torch.randint(0, 2, (2, 3)), torch.randint(0, 2, (2, 3))
    y_p = torch.randint(0, 2, (2, 3, 3))
    doc_lens = torch.tensor([3, 2])

    loss = E2ELoss(2.0, 3.0, 4.0, diminish_factor=0.4)(logits_e, logits_c, logits_p, y_e, y_c, y_p, doc_lens)
    expected = (
        2.0 * clause_loss(logits_e, y_e, doc_lens)
        + 3.0 * clause_loss(logits_c, y_c, doc_lens)
        + 4.0 * pair_grid_loss(logits_p, y_p, doc_lens, 0.4)
    )
    assert torch.isclose(loss, expected)
    loss.backward()
    assert logits_p.grad is not None and logits_p.grad[1, 2].abs().sum() == 0  # padded row


def test_prf():
    assert prf(2, 4, 8) == (0.5, 0.25, pytest.approx(1 / 3))
    assert prf(0, 0, 5) == (0.0, 0.0, 0.0)
    assert prf(0, 3, 0) == (0.0, 0.0, 0.0)


def test_binary_metrics_with_mask():
    y_true = torch.tensor([[1, 0, 1], [1, 1, 0]])
    y_pred = torch.tensor([[1, 1, 0], [0, 1, 1]])
    mask = torch.tensor([[True, True, True], [True, False, False]])
    acc, p, r, f1 = binary_metrics(y_true, y_pred, mask)  # compares [1,0,1,1] with [1,1,0,0]
    assert (acc, p, r) == (0.25, 0.5, pytest.approx(1 / 3))
    assert f1 == pytest.approx(0.4)


def test_pair_filter_metrics():
    # Step 1 proposed 5 candidates, 3 of them gold, out of 6 gold pairs overall.
    y_true = torch.tensor([1, 1, 1, 0, 0])
    y_pred = torch.tensor([1, 1, 0, 1, 0])
    m = pair_filter_metrics(y_true, y_pred, n_gold=6)

    assert (m["o_p"], m["o_r"]) == (0.6, 0.5)
    assert m["p"] == pytest.approx(2 / 3) and m["r"] == pytest.approx(2 / 6)
    assert m["f1"] == pytest.approx(2 * (2 / 3) * (1 / 3) / (2 / 3 + 1 / 3))
    assert m["keep_rate"] == 0.6


def test_pair_filter_metrics_without_candidates():
    empty = torch.zeros(0, dtype=torch.long)
    m = pair_filter_metrics(empty, empty, n_gold=4)
    assert m["f1"] == 0.0 and m["keep_rate"] == 0.0
