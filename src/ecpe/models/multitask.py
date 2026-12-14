"""Joint emotion and cause clause classifiers: the first step of the two-step approach
of Xia and Ding (2019).

Both models share one clause encoder and return ``(logits_emotion, logits_cause)``,
each of shape ``(batch, max_doc_len, n_class)``.
"""

from __future__ import annotations

import torch
from torch import nn

from ecpe.models.components import LstmDocEncoder, LstmSentEncoder

TASKS = ("emotion", "cause")


def predict(logits_emotion, logits_cause):
    return torch.argmax(logits_emotion, dim=-1), torch.argmax(logits_cause, dim=-1)


class IndependentMultitaskClassifier(nn.Module):
    """Indep: emotion and cause clauses are classified by two independent document encoders."""

    def __init__(
        self,
        emb_matrix,
        s_lstm_dim=100,
        d_lstm_dim=100,
        n_class=2,
        p_dropout=0.2,
        p_dropout_out=0.0,
        freeze_embeddings=True,
    ):
        super().__init__()
        self.sent_encoder = LstmSentEncoder(emb_matrix, s_lstm_dim, p_dropout, freeze_embeddings)
        dim = self.sent_encoder.output_dim
        self.emotion_encoder = LstmDocEncoder(dim, d_lstm_dim, p_dropout_out, n_class)
        self.cause_encoder = LstmDocEncoder(dim, d_lstm_dim, p_dropout_out, n_class)

    def forward(self, x, sent_lens, doc_lens):
        clauses = self.sent_encoder(x, sent_lens)
        return self.emotion_encoder(clauses, doc_lens), self.cause_encoder(clauses, doc_lens)

    predict = staticmethod(predict)


class InteractiveMultitaskClassifier(nn.Module):
    """Inter-EC and Inter-CE: the prediction of one task is fed to the encoder of the other.

    With ``first="emotion"`` (Inter-EC) emotion clauses are predicted first and their
    class probabilities are appended to the clause vectors used for cause extraction.
    ``first="cause"`` (Inter-CE) does the reverse.
    """

    def __init__(
        self,
        emb_matrix,
        s_lstm_dim=100,
        d_lstm_dim=100,
        n_class=2,
        p_dropout=0.2,
        p_dropout_out=0.0,
        first="emotion",
        freeze_embeddings=True,
    ):
        super().__init__()
        if first not in TASKS:
            raise ValueError(f"first must be one of {TASKS}, got {first!r}")
        self.first = first
        self.sent_encoder = LstmSentEncoder(emb_matrix, s_lstm_dim, p_dropout, freeze_embeddings)
        dim = self.sent_encoder.output_dim
        self.first_encoder = LstmDocEncoder(dim, d_lstm_dim, p_dropout_out, n_class)
        self.second_encoder = LstmDocEncoder(dim + n_class, d_lstm_dim, p_dropout_out, n_class)

    def forward(self, x, sent_lens, doc_lens):
        clauses = self.sent_encoder(x, sent_lens)
        logits_first = self.first_encoder(clauses, doc_lens)
        with_prediction = torch.cat([clauses, torch.softmax(logits_first, dim=-1)], dim=-1)
        logits_second = self.second_encoder(with_prediction, doc_lens)
        if self.first == "emotion":
            return logits_first, logits_second
        return logits_second, logits_first

    predict = staticmethod(predict)
