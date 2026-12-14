"""End-to-end network of Singh et al. (2021), https://aclanthology.org/2021.wassa-1.9."""

from __future__ import annotations

import torch
from torch import nn

from ecpe.models.components import LstmDocEncoder, LstmSentEncoder, make_position_embedding
from ecpe.models.multitask import TASKS


class E2E(nn.Module):
    """Extract emotion clauses, cause clauses and their pairs jointly.

    Clauses are encoded once. A first document encoder labels the clauses for one task
    and its class probabilities are appended to the clause vectors given to a second
    encoder for the other task. Every ``(emotion clause, cause clause)`` combination is
    then scored from the two contextual clause states and an embedding of their distance.

    ``first="cause"`` is the E2E-PextC variant of the paper and ``first="emotion"`` is
    E2E-PextE.
    """

    def __init__(
        self,
        emb_matrix,
        n_hidden=100,
        embedding_dim_pos=50,
        n_class=2,
        p_dropout=0.2,
        p_dropout_clause=0.0,
        p_dropout_pair=0.0,
        first="emotion",
        freeze_embeddings=True,
    ):
        super().__init__()
        if first not in TASKS:
            raise ValueError(f"first must be one of {TASKS}, got {first!r}")
        self.first = first

        self.sent_encoder = LstmSentEncoder(emb_matrix, n_hidden, p_dropout, freeze_embeddings)
        dim = self.sent_encoder.output_dim
        self.first_encoder = LstmDocEncoder(dim, n_hidden, p_dropout_clause, n_class)
        self.second_encoder = LstmDocEncoder(dim + n_class, n_hidden, p_dropout_clause, n_class)

        self.pos_embedding = make_position_embedding(embedding_dim_pos)
        self.pair_dropout = nn.Dropout(p_dropout_pair)
        self.pair_hidden = nn.Linear(2 * dim + embedding_dim_pos, n_hidden // 2)
        self.pair_out = nn.Linear(n_hidden // 2, n_class)

    def forward(self, x, sent_lens, doc_lens, distance):
        """
        Args:
            x: ``(batch, max_doc_len, max_sent_len)`` word ids.
            sent_lens: ``(batch, max_doc_len)`` clause lengths.
            doc_lens: ``(batch,)`` number of clauses per document.
            distance: ``(batch, max_doc_len, max_doc_len)`` clipped relative positions,
                see :func:`ecpe.pair_features.get_pair_features_e2e`.

        Returns:
            ``(logits_emotion, logits_cause, logits_pair)`` of shapes
            ``(batch, max_doc_len, n_class)`` twice and
            ``(batch, max_doc_len, max_doc_len, n_class)``. ``logits_pair[b, i, j]``
            scores clause ``i`` as the emotion and clause ``j`` as its cause.
        """
        clauses = self.sent_encoder(x, sent_lens)
        h_first, logits_first = self.first_encoder(clauses, doc_lens, output_hidden=True)
        with_prediction = torch.cat([clauses, torch.softmax(logits_first, dim=-1)], dim=-1)
        h_second, logits_second = self.second_encoder(with_prediction, doc_lens, output_hidden=True)

        if self.first == "emotion":
            h_emotion, logits_emotion, h_cause, logits_cause = h_first, logits_first, h_second, logits_second
        else:
            h_emotion, logits_emotion, h_cause, logits_cause = h_second, logits_second, h_first, logits_first

        n = x.shape[1]
        pairs = torch.cat(
            [
                h_emotion.unsqueeze(2).expand(-1, -1, n, -1),
                h_cause.unsqueeze(1).expand(-1, n, -1, -1),
                self.pos_embedding(distance),
            ],
            dim=-1,
        )
        logits_pair = self.pair_out(torch.relu(self.pair_hidden(self.pair_dropout(pairs))))
        return logits_emotion, logits_cause, logits_pair

    @staticmethod
    def predict(logits_emotion, logits_cause, logits_pair):
        return tuple(torch.argmax(logits, dim=-1) for logits in (logits_emotion, logits_cause, logits_pair))
