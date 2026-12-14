import json
from pathlib import Path

import numpy as np
import pytest

from ecpe.data import (
    N_FOLDS,
    OOV_TOKEN,
    PAD_TOKEN,
    build_vocabulary,
    load_data,
    load_w2v,
    split_by_fold,
)

REPO_DATA = Path(__file__).resolve().parents[1] / "data"


def test_load_data_parses_both_pair_line_styles(tmp_path):
    path = tmp_path / "corpus.txt"
    path.write_text(
        "1 3\n"
        " (2, 2), (2, 3),\n"
        "1,null,null,That day Jobs walked in\n"
        "2,surprise,was startled by,who was startled , by his hair\n"
        "3,null,null,and attire .\n"
        "7 2\n"
        " (2,1)\n"
        "1,null,null,当 我 看到\n"
        "2,happiness,激动,激动 地 说\n",
        encoding="utf-8",
    )
    docs = load_data(path)

    assert [doc["doc_id"] for doc in docs] == [1, 7]
    assert docs[0]["pairs"] == [(2, 2), (2, 3)]
    assert docs[1]["pairs"] == [(2, 1)]

    clause = docs[0]["sentences"][1]
    assert clause["sent_id"] == 2
    assert clause["emotion"] == "surprise"
    assert clause["phrase"] == "was startled by"
    # Commas inside the clause text are kept, and tokens are lower-cased.
    assert clause["tokens"] == ["who", "was", "startled", ",", "by", "his", "hair"]
    assert docs[0]["sentences"][0]["tokens"][:3] == ["that", "day", "jobs"]
    assert docs[1]["sentences"][0]["tokens"] == ["当", "我", "看到"]


def test_load_data_rejects_truncated_document(tmp_path):
    path = tmp_path / "corpus.txt"
    path.write_text("1 3\n (1,1)\n1,null,null,only one clause\n", encoding="utf-8")
    with pytest.raises(ValueError, match="truncated"):
        load_data(path)


def test_vocabulary_is_deterministic_and_reserves_pad_and_oov(data_dir):
    docs = load_data(data_dir / "en" / "all_data_pair.txt")
    words, word2id, id2word = build_vocabulary(docs)

    assert words[0] == PAD_TOKEN and word2id[PAD_TOKEN] == 0
    assert words[-1] == OOV_TOKEN and word2id[OOV_TOKEN] == len(words) - 1
    assert words[1:-1] == sorted(words[1:-1])
    assert all(word2id[word] == i and id2word[i] == word for i, word in enumerate(words))
    assert build_vocabulary(list(reversed(docs)))[0] == words


@pytest.mark.parametrize("header", [True, False])
def test_embedding_rows_line_up_with_word_ids(tmp_path, header):
    vocabulary = [PAD_TOKEN, "apple", "banana", "cherry", OOV_TOKEN]
    rows = ["cherry 3 3 3", "unused 9 9 9", "apple 1 1 1"]
    if header:
        rows.insert(0, "3 3")
    path = tmp_path / "w2v.txt"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    embedding = load_w2v(path, vocabulary)

    assert embedding.shape == (5, 3) and embedding.dtype == np.float32
    assert np.array_equal(embedding[0], [0, 0, 0])
    assert np.array_equal(embedding[1], [1, 1, 1])
    assert np.array_equal(embedding[3], [3, 3, 3])
    # Words without a vector are random but reproducible.
    assert np.all(np.abs(embedding[[2, 4]]) <= 0.1) and np.any(embedding[2] != 0)
    assert np.array_equal(embedding, load_w2v(path, vocabulary))


def test_split_by_fold(data_dir):
    docs = load_data(data_dir / "en" / "all_data_pair.txt")
    folds = json.loads((data_dir / "en" / "cv_folds.json").read_text())
    splits = split_by_fold(docs, folds, 1)

    assert [len(splits[name]) for name in ("train", "val", "test")] == [16, 4, 4]
    assert {doc["doc_id"] for doc in splits["test"]} == set(folds["fold_1_test"])
    with pytest.raises(ValueError):
        split_by_fold(docs, folds, 3)


@pytest.mark.parametrize("lang, has_val", [("cn", False), ("en", True)])
def test_committed_folds_are_real_cross_validation_splits(lang, has_val):
    folds = json.loads((REPO_DATA / lang / "cv_folds.json").read_text())
    test_sets = []
    for k in range(1, N_FOLDS + 1):
        train, test = set(folds[f"fold_{k}_train"]), set(folds[f"fold_{k}_test"])
        val = set(folds.get(f"fold_{k}_val", []))
        assert train and test and bool(val) == has_val
        assert not (train & test) and not (train & val) and not (val & test)
        test_sets.append(frozenset(test))

    assert len(set(test_sets)) == N_FOLDS, "every fold must hold out different documents"
    if lang == "cn":  # the Chinese folds partition the corpus
        assert sum(len(t) for t in test_sets) == len(frozenset().union(*test_sets))
