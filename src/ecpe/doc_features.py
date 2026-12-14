"""Document-level features: padded word ids and per-clause emotion and cause labels."""

from __future__ import annotations

import numpy as np

from ecpe.data import OOV_TOKEN


def encode_clauses(doc, word2id, max_doc_len, max_sen_len, oov_token=OOV_TOKEN):
    """Map the clauses of a document to padded word ids.

    Returns:
        x (numpy.ndarray): ``(max_doc_len, max_sen_len)`` word ids, 0 where padded.
        sen_lens (numpy.ndarray): ``(max_doc_len,)`` clause lengths, 0 for padded clauses.
    """
    x = np.zeros((max_doc_len, max_sen_len), dtype=np.int64)
    sen_lens = np.zeros(max_doc_len, dtype=np.int64)
    oov_id = word2id[oov_token]
    for i, sent in enumerate(doc["sentences"][:max_doc_len]):
        tokens = sent["tokens"][:max_sen_len]
        sen_lens[i] = len(tokens)
        x[i, : len(tokens)] = [word2id.get(token, oov_id) for token in tokens]
    return x, sen_lens


def get_doc_features(doc, word2id, max_doc_len=75, max_sen_len=45, oov_token=OOV_TOKEN):
    """Extract the features of one document.

    Documents longer than ``max_doc_len`` clauses and clauses longer than
    ``max_sen_len`` tokens are truncated.

    Returns:
        x (numpy.ndarray): ``(max_doc_len, max_sen_len)`` word ids.
        y_emotion (numpy.ndarray): ``(max_doc_len,)``, 1 where the clause is an emotion clause.
        y_cause (numpy.ndarray): ``(max_doc_len,)``, 1 where the clause is a cause clause.
        sen_lens (numpy.ndarray): ``(max_doc_len,)`` clause lengths.
        doc_len (int): number of clauses, at most ``max_doc_len``.
        pairs (list[tuple]): gold ``(emotion_clause, cause_clause)`` pairs, 1-based.
    """
    x, sen_lens = encode_clauses(doc, word2id, max_doc_len, max_sen_len, oov_token)
    doc_len = min(len(doc["sentences"]), max_doc_len)

    y_emotion = np.zeros(max_doc_len, dtype=np.int64)
    y_cause = np.zeros(max_doc_len, dtype=np.int64)
    for emotion, cause in doc["pairs"]:
        if emotion <= max_doc_len:
            y_emotion[emotion - 1] = 1
        if cause <= max_doc_len:
            y_cause[cause - 1] = 1

    return x, y_emotion, y_cause, sen_lens, doc_len, doc["pairs"]


def get_doc_features_batch(docs, word2id, max_doc_len=75, max_sen_len=45, oov_token=OOV_TOKEN):
    """Extract and stack the features of several documents.

    Returns the same values as :func:`get_doc_features` with a leading dimension of
    ``len(docs)``; ``doc_lens`` is an array and ``pairs`` a list with one entry per document.
    """
    features = [get_doc_features(doc, word2id, max_doc_len, max_sen_len, oov_token) for doc in docs]
    x, y_emotion, y_cause, sen_lens, doc_lens, pairs = zip(*features)
    x, y_emotion, y_cause, sen_lens = (np.stack(a) for a in (x, y_emotion, y_cause, sen_lens))
    return x, y_emotion, y_cause, sen_lens, np.array(doc_lens, dtype=np.int64), list(pairs)
