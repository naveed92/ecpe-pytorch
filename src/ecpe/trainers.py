"""Training and evaluation loops.

Each trainer pairs with one batch layout from :mod:`ecpe.dataloader`:

==================  =======================================================  ==================
Trainer             Models                                                   Loader
==================  =======================================================  ==================
ClauseTrainer       HBiLstmClassifier                                        doc_dataloader
MultiTaskTrainer    IndependentMultitaskClassifier,                          doc_dataloader
                    InteractiveMultitaskClassifier
PairTrainer         EcpePairClassifier, DqanPairClassifier                   pair_dataloader_*
End2EndTrainer      E2E                                                      e2e_dataloader
==================  =======================================================  ==================
"""

from __future__ import annotations

import copy
import logging
import time

import torch
import torch.nn.functional as F

from ecpe.losses import E2ELoss, clause_loss
from ecpe.metrics import binary_metrics, pair_filter_metrics, prf
from ecpe.utils import lengths_to_mask

logger = logging.getLogger(__name__)


class Trainer:
    """Shared training loop. Subclasses define the loss and the evaluation.

    ``evaluate`` returns a dictionary of metrics that includes ``loss`` and the entry
    named by ``monitor``, which :meth:`fit` uses to pick the best epoch.
    """

    monitor = "f1"

    def __init__(self, model, optimizer, device="cpu"):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device

    def compute_loss(self, batch):
        """Run the model on a batch and return ``(loss, model_outputs)``."""
        raise NotImplementedError

    def evaluate(self, loader):
        raise NotImplementedError

    def _batches(self, loader):
        for batch in loader:
            yield [tensor.to(self.device) for tensor in batch]

    def train_epoch(self, loader):
        """Train for one epoch and return the mean loss per sample."""
        self.model.train()
        total, n_samples = 0.0, 0
        for batch in self._batches(loader):
            loss, _ = self.compute_loss(batch)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total += loss.item() * len(batch[0])
            n_samples += len(batch[0])
        return total / max(n_samples, 1)

    def fit(self, train_loader, test_loader, val_loader=None, epochs=15):
        """Train for ``epochs`` epochs, evaluating after each one.

        The best epoch is the one with the highest monitored metric on ``val_loader``.
        Without a validation loader it is chosen on ``test_loader`` itself, which is the
        protocol of Xia and Ding (2019) and makes ``best`` an optimistic estimate.

        The model is left with the weights of the best epoch.

        Returns:
            dict: ``best_epoch``; ``best``, the test metrics at that epoch; ``last``, the
            test metrics after the final epoch; ``history``, one entry per epoch.
        """
        best_score, best_state, best_epoch, best_metrics = float("-inf"), None, 0, {}
        history = []

        for epoch in range(1, epochs + 1):
            start = time.time()
            train_loss = self.train_epoch(train_loader)
            test_metrics = self.evaluate(test_loader)
            val_metrics = self.evaluate(val_loader) if val_loader is not None else None
            score = (val_metrics or test_metrics)[self.monitor]

            if score > best_score:
                best_score, best_epoch, best_metrics = score, epoch, test_metrics
                best_state = copy.deepcopy(self.model.state_dict())

            history.append({"epoch": epoch, "train_loss": train_loss, "test": test_metrics, "val": val_metrics})
            logger.info(
                "epoch %2d  train loss %.4f  test loss %.4f  test %s %.4f  (best %.4f at epoch %d)  %.1fs",
                epoch,
                train_loss,
                test_metrics["loss"],
                self.monitor,
                test_metrics[self.monitor],
                best_metrics[self.monitor],
                best_epoch,
                time.time() - start,
            )

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return {"best_epoch": best_epoch, "best": best_metrics, "last": history[-1]["test"], "history": history}


class ClauseTrainer(Trainer):
    """Trains a single-task clause classifier on the emotion or the cause labels."""

    def __init__(self, model, optimizer, device="cpu", task="emotion"):
        super().__init__(model, optimizer, device)
        if task not in ("emotion", "cause"):
            raise ValueError(f"task must be 'emotion' or 'cause', got {task!r}")
        self.task = task

    def compute_loss(self, batch):
        x, sen_lens, doc_lens, y_emotion, y_cause = batch
        y = y_emotion if self.task == "emotion" else y_cause
        logits = self.model(x, sen_lens, doc_lens)
        return clause_loss(logits, y, doc_lens), logits

    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        counts = _ClauseCounts()
        total, n_samples = 0.0, 0
        for batch in self._batches(loader):
            loss, logits = self.compute_loss(batch)
            y = batch[3] if self.task == "emotion" else batch[4]
            counts.update(y, logits.argmax(-1), batch[2])
            total += loss.item() * len(y)
            n_samples += len(y)
        return {"loss": total / max(n_samples, 1), **counts.metrics()}


class MultiTaskTrainer(Trainer):
    """Trains a model that predicts emotion and cause clauses together.

    The monitored ``f1`` is the mean of the emotion and cause F1 scores.
    """

    def __init__(self, model, optimizer, device="cpu", emotion_weight=1.0, cause_weight=1.0):
        super().__init__(model, optimizer, device)
        self.emotion_weight = emotion_weight
        self.cause_weight = cause_weight

    def compute_loss(self, batch):
        x, sen_lens, doc_lens, y_emotion, y_cause = batch
        logits_emotion, logits_cause = self.model(x, sen_lens, doc_lens)
        loss = self.emotion_weight * clause_loss(logits_emotion, y_emotion, doc_lens)
        loss = loss + self.cause_weight * clause_loss(logits_cause, y_cause, doc_lens)
        return loss, (logits_emotion, logits_cause)

    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        emotion, cause = _ClauseCounts(), _ClauseCounts()
        total, n_samples = 0.0, 0
        for batch in self._batches(loader):
            loss, (logits_emotion, logits_cause) = self.compute_loss(batch)
            _, _, doc_lens, y_emotion, y_cause = batch
            emotion.update(y_emotion, logits_emotion.argmax(-1), doc_lens)
            cause.update(y_cause, logits_cause.argmax(-1), doc_lens)
            total += loss.item() * len(doc_lens)
            n_samples += len(doc_lens)
        metrics = {"loss": total / max(n_samples, 1)}
        metrics.update({f"emotion_{k}": v for k, v in emotion.metrics().items()})
        metrics.update({f"cause_{k}": v for k, v in cause.metrics().items()})
        metrics["f1"] = (metrics["emotion_f1"] + metrics["cause_f1"]) / 2
        return metrics

    @torch.no_grad()
    def predict_clauses(self, loader):
        """Predicted emotion and cause clauses of every document in ``loader``.

        The loader must not shuffle. Returns one ``(emotion_clauses, cause_clauses)``
        entry per document, with 1-based clause indices: the ``candidates`` argument of
        the pair feature functions.
        """
        self.model.eval()
        candidates = []
        for x, sen_lens, doc_lens, _, _ in self._batches(loader):
            logits_emotion, logits_cause = self.model(x, sen_lens, doc_lens)
            mask = lengths_to_mask(doc_lens, x.shape[1])
            emotion = (logits_emotion.argmax(-1) == 1) & mask
            cause = (logits_cause.argmax(-1) == 1) & mask
            for e_row, c_row in zip(emotion.cpu(), cause.cpu()):
                candidates.append(((e_row.nonzero().flatten() + 1).tolist(), (c_row.nonzero().flatten() + 1).tolist()))
        return candidates


class PairTrainer(Trainer):
    """Trains a pair classifier on candidate pairs.

    Batches hold the model inputs followed by the pair labels. Precision, recall and F1
    are measured against all gold pairs of the evaluated documents (``dataset.n_gold``),
    so they describe the whole two-step pipeline when the candidates come from a
    first-step model. See :func:`ecpe.metrics.pair_filter_metrics`.
    """

    def compute_loss(self, batch):
        *features, y = batch
        logits = self.model(*features)
        return F.cross_entropy(logits, y), logits

    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        y_true, y_pred = [], []
        total = 0.0
        for batch in self._batches(loader):
            loss, logits = self.compute_loss(batch)
            y_true.append(batch[-1].cpu())
            y_pred.append(logits.argmax(-1).cpu())
            total += loss.item() * len(batch[-1])
        y_true = torch.cat(y_true) if y_true else torch.zeros(0, dtype=torch.long)
        y_pred = torch.cat(y_pred) if y_pred else torch.zeros(0, dtype=torch.long)
        metrics = pair_filter_metrics(y_true, y_pred, loader.dataset.n_gold)
        metrics["loss"] = total / max(len(y_true), 1)
        metrics["candidate_acc"] = binary_metrics(y_true, y_pred)[0]
        return metrics


class End2EndTrainer(Trainer):
    """Trains the end-to-end model. The monitored ``f1`` is the pair F1."""

    def __init__(self, model, optimizer, device="cpu", criterion=None):
        super().__init__(model, optimizer, device)
        self.criterion = criterion if criterion is not None else E2ELoss()

    def compute_loss(self, batch):
        x, sen_lens, doc_lens, distance, y_emotion, y_cause, y_pair = batch
        outputs = self.model(x, sen_lens, doc_lens, distance)
        return self.criterion(*outputs, y_emotion, y_cause, y_pair, doc_lens), outputs

    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        emotion, cause = _ClauseCounts(), _ClauseCounts()
        n_correct = n_predicted = 0
        total, n_samples = 0.0, 0
        for batch in self._batches(loader):
            loss, (logits_emotion, logits_cause, logits_pair) = self.compute_loss(batch)
            _, _, doc_lens, _, y_emotion, y_cause, y_pair = batch
            emotion.update(y_emotion, logits_emotion.argmax(-1), doc_lens)
            cause.update(y_cause, logits_cause.argmax(-1), doc_lens)

            clause_mask = lengths_to_mask(doc_lens, y_pair.shape[1])
            pair_mask = clause_mask.unsqueeze(2) & clause_mask.unsqueeze(1)
            predicted = (logits_pair.argmax(-1) == 1) & pair_mask
            n_predicted += int(predicted.sum())
            n_correct += int((predicted & (y_pair == 1)).sum())

            total += loss.item() * len(doc_lens)
            n_samples += len(doc_lens)

        p, r, f1 = prf(n_correct, n_predicted, loader.dataset.n_gold)
        metrics = {"loss": total / max(n_samples, 1), "p": p, "r": r, "f1": f1}
        metrics.update({f"emotion_{k}": v for k, v in emotion.metrics().items()})
        metrics.update({f"cause_{k}": v for k, v in cause.metrics().items()})
        return metrics


class _ClauseCounts:
    """Accumulates clause-level prediction counts over batches, ignoring padded clauses."""

    def __init__(self):
        self.n_correct = self.n_predicted = self.n_gold = self.n_equal = self.n_clauses = 0

    def update(self, y_true, y_pred, doc_lens):
        mask = lengths_to_mask(doc_lens, y_true.shape[1])
        y_true, y_pred = y_true[mask], y_pred[mask]
        self.n_correct += int(((y_true == 1) & (y_pred == 1)).sum())
        self.n_predicted += int((y_pred == 1).sum())
        self.n_gold += int((y_true == 1).sum())
        self.n_equal += int((y_true == y_pred).sum())
        self.n_clauses += y_true.numel()

    def metrics(self):
        p, r, f1 = prf(self.n_correct, self.n_predicted, self.n_gold)
        return {"acc": self.n_equal / max(self.n_clauses, 1), "p": p, "r": r, "f1": f1}
