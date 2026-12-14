"""Pair classifiers: the second step of the two-step approach.

Both decide whether a candidate ``(emotion clause, cause clause)`` pair is a true
emotion-cause pair and return logits of shape ``(n_pairs, 2)``.
"""

from __future__ import annotations

import torch
from torch import nn

from ecpe.models.components import (
    LstmSentEncoder,
    WordAttention,
    make_position_embedding,
    make_word_embedding,
)
from ecpe.utils import lengths_to_mask


class EcpePairClassifier(nn.Module):
    """Pair filter of Xia and Ding (2019).

    The two clauses are encoded independently, concatenated with an embedding of their
    relative position and classified by a linear layer.
    """

    def __init__(
        self,
        emb_matrix,
        s_lstm_dim=100,
        embedding_dim_pos=50,
        p_dropout=0.5,
        p_dropout_out=0.0,
        freeze_embeddings=True,
    ):
        super().__init__()
        self.sent_encoder = LstmSentEncoder(emb_matrix, s_lstm_dim, p_dropout, freeze_embeddings)
        self.pos_embedding = make_position_embedding(embedding_dim_pos)
        self.dropout = nn.Dropout(p_dropout_out)
        self.pred_layer = nn.Linear(2 * self.sent_encoder.output_dim + embedding_dim_pos, 2)

    def forward(self, x, sent_lens, distance):
        """
        Args:
            x: ``(n_pairs, 2, max_sent_len)`` word ids of the emotion and cause clause.
            sent_lens: ``(n_pairs, 2)`` clause lengths.
            distance: ``(n_pairs,)`` relative position of the cause clause, plus 100.
        """
        clauses = self.sent_encoder(x, sent_lens)  # (n_pairs, 2, 2 * s_lstm_dim)
        features = torch.cat([clauses.flatten(1), self.pos_embedding(distance)], dim=-1)
        return self.pred_layer(self.dropout(features))

    @staticmethod
    def predict(logits):
        return torch.argmax(logits, dim=-1)


class DqanPairClassifier(nn.Module):
    """A compact take on the dual-questioning attention network of Sun et al. (2021).

    Every clause of the document is encoded and tagged with its position relative to
    the candidate emotion clause and to the candidate cause clause. The emotion clause
    and the cause clause then each question the whole document through multi-head
    attention, and the two attended vectors are classified together.

    This follows the idea of the paper, not its exact architecture.
    """

    def __init__(
        self,
        emb_matrix,
        n_hidden=200,
        n_head=4,
        embedding_dim_pos=50,
        p_dropout=0.5,
        p_dropout_out=0.2,
        freeze_embeddings=True,
    ):
        super().__init__()
        self.d_model = n_hidden + 2 * embedding_dim_pos
        if self.d_model % n_head:
            raise ValueError(f"n_hidden + 2 * embedding_dim_pos = {self.d_model} must be divisible by n_head")

        self.word_embedding = make_word_embedding(emb_matrix, freeze_embeddings)
        self.pos_embedding = make_position_embedding(embedding_dim_pos)
        self.dropout = nn.Dropout(p_dropout)
        self.word_proj = nn.Linear(self.word_embedding.embedding_dim, n_hidden)
        self.attention = WordAttention(n_hidden)
        self.mha_layer = nn.MultiheadAttention(self.d_model, n_head, batch_first=True)
        self.batch_norm = nn.BatchNorm1d(self.d_model)
        self.dropout_out = nn.Dropout(p_dropout_out)
        self.out_layer = nn.Linear(2 * self.d_model, 2)

    def forward(self, x, sent_lens, doc_lens, pair, dis1, dis2):
        """
        Args:
            x: ``(n_pairs, max_doc_len, max_sent_len)`` word ids of the pair's document.
            sent_lens: ``(n_pairs, max_doc_len)`` clause lengths.
            doc_lens: ``(n_pairs,)`` number of clauses in the document.
            pair: ``(n_pairs, 2)`` 0-based indices of the emotion and cause clause.
            dis1, dis2: ``(n_pairs, max_doc_len)`` positions of every clause relative to
                the emotion clause and to the cause clause, plus 100.
        """
        n_pairs, max_doc_len, max_sent_len = x.shape

        # Clause vectors: project the word embeddings, then pool them with attention.
        # Padded clauses are given length 1; the document mask hides them below.
        words = self.word_proj(self.dropout(self.word_embedding(x.reshape(-1, max_sent_len))))
        word_mask = lengths_to_mask(sent_lens.reshape(-1).clamp(min=1), max_sent_len)
        clauses = self.attention(words, word_mask).reshape(n_pairs, max_doc_len, -1)

        context = torch.cat([clauses, self.pos_embedding(dis1), self.pos_embedding(dis2)], dim=-1)
        padding_mask = ~lengths_to_mask(doc_lens, max_doc_len)

        rows = torch.arange(n_pairs, device=x.device)
        emotion_query = context[rows, pair[:, 0]].unsqueeze(1)  # (n_pairs, 1, d_model)
        cause_query = context[rows, pair[:, 1]].unsqueeze(1)

        emotion_out, _ = self.mha_layer(emotion_query, context, context, key_padding_mask=padding_mask)
        cause_out, _ = self.mha_layer(cause_query, context, context, key_padding_mask=padding_mask)
        emotion_out = self.batch_norm(emotion_out.squeeze(1))
        cause_out = self.batch_norm(cause_out.squeeze(1))

        return self.out_layer(self.dropout_out(torch.cat([emotion_out, cause_out], dim=-1)))

    @staticmethod
    def predict(logits):
        return torch.argmax(logits, dim=-1)
