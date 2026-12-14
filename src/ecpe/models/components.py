"""Building blocks shared by the models: embeddings, attention and the two BiLSTM encoders."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from ecpe.utils import lengths_to_mask


def make_word_embedding(emb_matrix, freeze=True):
    """Word embedding initialised from ``emb_matrix``; row 0 is the padding vector.

    The vectors stay fixed unless ``freeze`` is False. The reference implementations keep
    them fixed, and fine-tuning them overfits quickly on corpora of this size.
    """
    weights = torch.as_tensor(emb_matrix, dtype=torch.float32)
    return nn.Embedding.from_pretrained(weights, freeze=freeze, padding_idx=0)


def make_position_embedding(dim, n_positions=200):
    """Trainable embedding of relative clause positions; index 0 is reserved for padding."""
    embedding = nn.Embedding(n_positions + 1, dim, padding_idx=0)
    nn.init.normal_(embedding.weight, mean=0.0, std=0.1)
    with torch.no_grad():
        embedding.weight[0].zero_()
    return embedding


class WordAttention(nn.Module):
    """Attention pooling over the tokens of a clause.

    Each token is scored with ``v . tanh(W h + b)``; the scores are normalised over the
    real tokens of the clause and used to average the token states.
    """

    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.score = nn.Linear(dim, 1, bias=False)

    def forward(self, h, mask):
        # h: (n, max_sent_len, dim), mask: (n, max_sent_len), True for real tokens.
        scores = self.score(torch.tanh(self.proj(h))).squeeze(-1)
        weights = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
        return torch.bmm(weights.unsqueeze(1), h).squeeze(1)  # (n, dim)


class LstmSentEncoder(nn.Module):
    """Encode clauses with a word-level BiLSTM followed by attention pooling.

    Accepts word ids of shape ``(..., max_sent_len)`` with matching lengths ``(...)`` and
    returns clause vectors of shape ``(..., 2 * s_lstm_dim)``. Padded clauses, whose
    length is 0, are skipped and get a zero vector.
    """

    def __init__(self, emb_matrix, s_lstm_dim=100, p_dropout=0.2, freeze_embeddings=True):
        super().__init__()
        self.output_dim = 2 * s_lstm_dim
        self.embedding = make_word_embedding(emb_matrix, freeze_embeddings)
        self.dropout = nn.Dropout(p_dropout)
        self.lstm = nn.LSTM(self.embedding.embedding_dim, s_lstm_dim, bidirectional=True, batch_first=True)
        self.attention = WordAttention(self.output_dim)

    def forward(self, x, sent_lens):
        flat_x = x.reshape(-1, x.shape[-1])
        flat_lens = sent_lens.reshape(-1)
        out = torch.zeros(flat_x.shape[0], self.output_dim, device=x.device)

        keep = flat_lens > 0
        if keep.any():
            lens = flat_lens[keep]
            max_len = int(lens.max())
            embedded = self.dropout(self.embedding(flat_x[keep, :max_len]))
            packed = pack_padded_sequence(embedded, lens.cpu(), batch_first=True, enforce_sorted=False)
            h, _ = pad_packed_sequence(self.lstm(packed)[0], batch_first=True, total_length=max_len)
            out[keep] = self.attention(h, lengths_to_mask(lens, max_len))

        return out.reshape(*x.shape[:-1], self.output_dim)


class LstmDocEncoder(nn.Module):
    """Contextualise clause vectors with a document-level BiLSTM and classify each clause.

    ``forward`` returns logits of shape ``(batch, max_doc_len, n_class)``, preceded by
    the BiLSTM states ``(batch, max_doc_len, 2 * d_lstm_dim)`` when ``output_hidden`` is set.
    """

    def __init__(self, input_dim=200, d_lstm_dim=100, p_dropout=0.0, n_class=2):
        super().__init__()
        self.output_dim = 2 * d_lstm_dim
        self.lstm = nn.LSTM(input_dim, d_lstm_dim, bidirectional=True, batch_first=True)
        self.dropout = nn.Dropout(p_dropout)
        self.pred_layer = nn.Linear(self.output_dim, n_class)

    def forward(self, x, doc_lens, output_hidden=False):
        packed = pack_padded_sequence(x, doc_lens.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = pad_packed_sequence(self.lstm(packed)[0], batch_first=True, total_length=x.shape[1])
        logits = self.pred_layer(self.dropout(h))
        return (h, logits) if output_hidden else logits
