"""Clause-pair features for the pair models.

Three feature sets are built here, one per model:

- :func:`get_pair_features_ecpe` for the pair filter of Xia and Ding (2019)
- :func:`get_pair_features_dqan` for the dual-questioning attention network of Sun et al. (2021)
- :func:`get_pair_features_e2e` for the end-to-end network of Singh et al. (2021)

A pair is always ``(emotion_clause, cause_clause)`` with 1-based clause indices.
Relative positions are shifted by :data:`DISTANCE_OFFSET` so they can index an
embedding table; index 0 is reserved for padding.
"""

from __future__ import annotations

import numpy as np

from ecpe.data import OOV_TOKEN
from ecpe.doc_features import encode_clauses

DISTANCE_OFFSET = 100
E2E_MAX_DISTANCE = 10  # the end-to-end model shares one embedding beyond this distance


def make_pair_id(doc_id, emotion, cause):
    """Encode a pair of 1-based clause indices and its document id as one integer."""
    return doc_id * 10000 + emotion * 100 + cause


def gold_pair_ids(docs):
    """Ids of every gold emotion-cause pair in ``docs``."""
    return {make_pair_id(doc["doc_id"], e, c) for doc in docs for e, c in doc["pairs"]}


def gold_candidates(doc):
    """The gold emotion clauses and gold cause clauses of a document, 1-based and sorted."""
    emotions = sorted({e for e, _ in doc["pairs"]})
    causes = sorted({c for _, c in doc["pairs"]})
    return emotions, causes


def _candidate_pairs(docs, candidates, max_doc_len):
    """Yield ``(doc, emotion, cause)`` for the Cartesian product of each document's candidates."""
    if max_doc_len >= 100:
        raise ValueError("max_doc_len must be below 100 for pair ids to be unique")
    if candidates is None:
        candidates = [gold_candidates(doc) for doc in docs]
    if len(candidates) != len(docs):
        raise ValueError("candidates must hold one (emotions, causes) entry per document")
    for doc, (emotions, causes) in zip(docs, candidates):
        n = min(len(doc["sentences"]), max_doc_len)
        for emotion in emotions:
            for cause in causes:
                if emotion <= n and cause <= n:
                    yield doc, emotion, cause


def get_pair_features_ecpe(docs, word2id, max_doc_len=75, max_sen_len=45, oov_token=OOV_TOKEN, candidates=None):
    """Features for the pair filter of Xia and Ding (2019), https://aclanthology.org/P19-1096.

    Candidate pairs are the Cartesian product of each document's emotion clauses and
    cause clauses. By default these are the gold clauses, which is how the filter is
    trained. To evaluate a two-step pipeline pass ``candidates``, one
    ``(emotion_clauses, cause_clauses)`` entry per document holding the clauses predicted
    in the first step.

    Returns:
        pair_ids (list[int]): id of each candidate pair, see :func:`make_pair_id`.
        y_pair (numpy.ndarray): ``(n_pairs,)``, 1 where the candidate is a gold pair.
        x_pair (numpy.ndarray): ``(n_pairs, 2, max_sen_len)`` word ids of the emotion and cause clause.
        sen_lens (numpy.ndarray): ``(n_pairs, 2)`` lengths of the two clauses.
        distance (numpy.ndarray): ``(n_pairs,)`` cause index minus emotion index, plus 100.
    """
    gold = gold_pair_ids(docs)
    encoded = {}
    pair_ids, y_pair, x_pair, sen_lens, distance = [], [], [], [], []

    for doc, emotion, cause in _candidate_pairs(docs, candidates, max_doc_len):
        doc_id = doc["doc_id"]
        if doc_id not in encoded:
            encoded[doc_id] = encode_clauses(doc, word2id, max_doc_len, max_sen_len, oov_token)
        x, lens = encoded[doc_id]

        pair_id = make_pair_id(doc_id, emotion, cause)
        pair_ids.append(pair_id)
        y_pair.append(int(pair_id in gold))
        x_pair.append(x[[emotion - 1, cause - 1]])
        sen_lens.append(lens[[emotion - 1, cause - 1]])
        distance.append(cause - emotion + DISTANCE_OFFSET)

    return (
        pair_ids,
        np.array(y_pair, dtype=np.int64),
        np.array(x_pair, dtype=np.int64).reshape(-1, 2, max_sen_len),
        np.array(sen_lens, dtype=np.int64).reshape(-1, 2),
        np.array(distance, dtype=np.int64),
    )


def get_pair_features_dqan(docs, word2id, max_doc_len=75, max_sen_len=45, oov_token=OOV_TOKEN, candidates=None):
    """Features for the dual-questioning attention network, https://arxiv.org/abs/2104.07221.

    Candidates are chosen as in :func:`get_pair_features_ecpe`, but every pair carries
    its whole document so the model can attend over the context.

    Returns:
        pair_ids (list[int]): id of each candidate pair.
        y_pair (numpy.ndarray): ``(n_pairs,)``, 1 where the candidate is a gold pair.
        x_pair (numpy.ndarray): ``(n_pairs, max_doc_len, max_sen_len)`` word ids of the document.
        pair_idx (numpy.ndarray): ``(n_pairs, 2)`` 0-based indices of the emotion and cause clause.
        sen_lens (numpy.ndarray): ``(n_pairs, max_doc_len)`` clause lengths of the document.
        doc_lens (numpy.ndarray): ``(n_pairs,)`` number of clauses in the document.
        related_dis1 (numpy.ndarray): ``(n_pairs, max_doc_len)`` position of every clause
            relative to the emotion clause, plus 100.
        related_dis2 (numpy.ndarray): ``(n_pairs, max_doc_len)`` position of every clause
            relative to the cause clause, plus 100.
    """
    gold = gold_pair_ids(docs)
    encoded = {}
    positions = np.arange(max_doc_len, dtype=np.int64)
    pair_ids, y_pair, x_pair, pair_idx, sen_lens, doc_lens, dis1, dis2 = [], [], [], [], [], [], [], []

    for doc, emotion, cause in _candidate_pairs(docs, candidates, max_doc_len):
        doc_id = doc["doc_id"]
        if doc_id not in encoded:
            encoded[doc_id] = encode_clauses(doc, word2id, max_doc_len, max_sen_len, oov_token)
        x, lens = encoded[doc_id]

        pair_id = make_pair_id(doc_id, emotion, cause)
        pair_ids.append(pair_id)
        y_pair.append(int(pair_id in gold))
        x_pair.append(x)
        pair_idx.append([emotion - 1, cause - 1])
        sen_lens.append(lens)
        doc_lens.append(min(len(doc["sentences"]), max_doc_len))
        dis1.append(positions - (emotion - 1) + DISTANCE_OFFSET)
        dis2.append(positions - (cause - 1) + DISTANCE_OFFSET)

    return (
        pair_ids,
        np.array(y_pair, dtype=np.int64),
        np.array(x_pair, dtype=np.int64).reshape(-1, max_doc_len, max_sen_len),
        np.array(pair_idx, dtype=np.int64).reshape(-1, 2),
        np.array(sen_lens, dtype=np.int64).reshape(-1, max_doc_len),
        np.array(doc_lens, dtype=np.int64),
        np.array(dis1, dtype=np.int64).reshape(-1, max_doc_len),
        np.array(dis2, dtype=np.int64).reshape(-1, max_doc_len),
    )


def get_pair_features_e2e(docs, max_doc_len=75):
    """Pair labels and distances for the end-to-end network of Singh et al. (2021),
    https://aclanthology.org/2021.wassa-1.9.

    Every pair of clauses in a document is a candidate, laid out as a grid whose rows
    are emotion clauses and whose columns are cause clauses.

    Returns:
        y_pair (numpy.ndarray): ``(len(docs), max_doc_len, max_doc_len)``, 1 where
            ``(row + 1, column + 1)`` is a gold pair.
        distance (numpy.ndarray): same shape; column minus row, clipped to ±10, plus 100.
            0 outside the document.
    """
    y_pair = np.zeros((len(docs), max_doc_len, max_doc_len), dtype=np.int64)
    distance = np.zeros((len(docs), max_doc_len, max_doc_len), dtype=np.int64)
    idx = np.arange(max_doc_len)
    relative = np.clip(idx[None, :] - idx[:, None], -E2E_MAX_DISTANCE, E2E_MAX_DISTANCE) + DISTANCE_OFFSET

    for k, doc in enumerate(docs):
        n = min(len(doc["sentences"]), max_doc_len)
        distance[k, :n, :n] = relative[:n, :n]
        for emotion, cause in doc["pairs"]:
            if emotion <= n and cause <= n:
                y_pair[k, emotion - 1, cause - 1] = 1

    return y_pair, distance
