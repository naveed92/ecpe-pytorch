import numpy as np
import pytest

from ecpe.doc_features import get_doc_features, get_doc_features_batch
from ecpe.pair_features import (
    get_pair_features_dqan,
    get_pair_features_e2e,
    get_pair_features_ecpe,
    make_pair_id,
)

WORD2ID = {"PAD": 0, "a": 1, "b": 2, "c": 3, "OOV": 4}


def make_doc(doc_id, clauses, pairs):
    sentences = [
        {"sent_id": i, "tokens": tokens, "emotion": "null", "phrase": "null"}
        for i, tokens in enumerate(clauses, start=1)
    ]
    return {"doc_id": doc_id, "pairs": pairs, "sentences": sentences}


@pytest.fixture
def docs():
    return [
        make_doc(1, [["a"], ["b", "c"], ["a", "b", "c", "zzz"], ["c"]], [(3, 2), (3, 4)]),
        make_doc(2, [["a", "a"], ["b"]], [(1, 1)]),
    ]


def test_doc_features(docs):
    x, y_emotion, y_cause, sen_lens, doc_len, pairs = get_doc_features(docs[0], WORD2ID, max_doc_len=5, max_sen_len=3)

    assert x.shape == (5, 3)
    assert x.tolist() == [[1, 0, 0], [2, 3, 0], [1, 2, 3], [3, 0, 0], [0, 0, 0]]  # third clause truncated
    assert sen_lens.tolist() == [1, 2, 3, 1, 0]
    assert doc_len == 4
    assert y_emotion.tolist() == [0, 0, 1, 0, 0]
    assert y_cause.tolist() == [0, 1, 0, 1, 0]
    assert pairs == [(3, 2), (3, 4)]


def test_unknown_words_map_to_oov(docs):
    x, *_ = get_doc_features(docs[0], WORD2ID, max_doc_len=4, max_sen_len=4)
    assert x[2].tolist() == [1, 2, 3, WORD2ID["OOV"]]


def test_doc_features_truncate_long_documents(docs):
    x, y_emotion, y_cause, sen_lens, doc_len, _ = get_doc_features(docs[0], WORD2ID, max_doc_len=3, max_sen_len=3)
    assert doc_len == 3 and x.shape == (3, 3)
    assert y_emotion.tolist() == [0, 0, 1]
    assert y_cause.tolist() == [0, 1, 0]  # the cause in clause 4 falls outside


def test_doc_features_batch_shapes(docs):
    x, y_emotion, y_cause, sen_lens, doc_lens, pairs = get_doc_features_batch(docs, WORD2ID, 5, 3)
    assert x.shape == (2, 5, 3)
    assert y_emotion.shape == y_cause.shape == sen_lens.shape == (2, 5)
    assert doc_lens.tolist() == [4, 2]
    assert len(pairs) == 2


def test_ecpe_pair_features_use_gold_clauses_by_default(docs):
    pair_ids, y, x, sen_lens, distance = get_pair_features_ecpe(docs, WORD2ID, max_doc_len=5, max_sen_len=3)

    # Document 1: emotion {3} x causes {2, 4}; document 2: emotion {1} x cause {1}.
    assert pair_ids == [make_pair_id(1, 3, 2), make_pair_id(1, 3, 4), make_pair_id(2, 1, 1)]
    assert y.tolist() == [1, 1, 1]
    assert x.shape == (3, 2, 3)
    assert x[0].tolist() == [[1, 2, 3], [2, 3, 0]]  # emotion clause 3, then cause clause 2
    assert sen_lens.tolist() == [[3, 2], [3, 1], [2, 2]]
    assert distance.tolist() == [99, 101, 100]


def test_ecpe_pair_features_with_predicted_candidates(docs):
    candidates = [([1, 3], [2]), ([], [1])]
    pair_ids, y, x, _, distance = get_pair_features_ecpe(docs, WORD2ID, 5, 3, candidates=candidates)

    assert pair_ids == [make_pair_id(1, 1, 2), make_pair_id(1, 3, 2)]
    assert y.tolist() == [0, 1]  # only (3, 2) is a gold pair
    assert distance.tolist() == [101, 99]


def test_pair_features_without_candidates_are_empty_but_well_shaped(docs):
    pair_ids, y, x, sen_lens, distance = get_pair_features_ecpe(docs, WORD2ID, 5, 3, candidates=[([], []), ([], [])])
    assert pair_ids == [] and y.shape == (0,) and x.shape == (0, 2, 3) and sen_lens.shape == (0, 2)

    features = get_pair_features_dqan(docs, WORD2ID, 5, 3, candidates=[([], []), ([], [])])
    assert features[2].shape == (0, 5, 3) and features[3].shape == (0, 2)


def test_dqan_pair_features(docs):
    pair_ids, y, x, pair_idx, sen_lens, doc_lens, dis1, dis2 = get_pair_features_dqan(docs, WORD2ID, 5, 3)

    assert len(pair_ids) == 3 and y.tolist() == [1, 1, 1]
    assert x.shape == (3, 5, 3) and sen_lens.shape == (3, 5)
    assert pair_idx.tolist() == [[2, 1], [2, 3], [0, 0]]
    assert doc_lens.tolist() == [4, 4, 2]
    assert dis1[0].tolist() == [98, 99, 100, 101, 102]  # relative to emotion clause 3
    assert dis2[0].tolist() == [99, 100, 101, 102, 103]  # relative to cause clause 2


def test_e2e_pair_features(docs):
    y_pair, distance = get_pair_features_e2e(docs, max_doc_len=5)

    assert y_pair.shape == distance.shape == (2, 5, 5)
    assert np.argwhere(y_pair[0]).tolist() == [[2, 1], [2, 3]]
    assert np.argwhere(y_pair[1]).tolist() == [[0, 0]]
    assert distance[0, 2, 1] == 99 and distance[0, 0, 3] == 103
    assert np.all(distance[0, 4, :] == 0) and np.all(distance[1, 2:, :] == 0)  # outside the document


def test_e2e_distance_is_clipped():
    doc = make_doc(1, [["a"]] * 30, [(1, 30)])
    _, distance = get_pair_features_e2e([doc], max_doc_len=30)
    assert distance[0, 0, 29] == 110 and distance[0, 29, 0] == 90
