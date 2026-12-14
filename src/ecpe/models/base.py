"""Single-task clause classifier."""

from __future__ import annotations

import torch
from torch import nn

from ecpe.models.components import LstmDocEncoder, LstmSentEncoder


class HBiLstmClassifier(nn.Module):
    """Hierarchical BiLSTM that labels every clause of a document.

    A word-level BiLSTM with attention encodes each clause and a clause-level BiLSTM
    classifies it in context. Train it on emotion labels or on cause labels.
    """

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
        self.doc_encoder = LstmDocEncoder(self.sent_encoder.output_dim, d_lstm_dim, p_dropout_out, n_class)

    def forward(self, x, sent_lens, doc_lens):
        """
        Args:
            x: ``(batch, max_doc_len, max_sent_len)`` word ids.
            sent_lens: ``(batch, max_doc_len)`` clause lengths.
            doc_lens: ``(batch,)`` number of clauses per document.

        Returns:
            Logits of shape ``(batch, max_doc_len, n_class)``.
        """
        return self.doc_encoder(self.sent_encoder(x, sent_lens), doc_lens)

    @staticmethod
    def predict(logits):
        return torch.argmax(logits, dim=-1)
