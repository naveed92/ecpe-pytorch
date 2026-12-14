"""A tiny synthetic corpus written in the same text formats as the real ones."""

import json

import numpy as np
import pytest

from ecpe.data import CORPUS_FILE, EMBEDDING_FILE, FOLDS_FILE

EMOTION_WORDS = ["happy", "sad", "angry"]
CAUSE_WORDS = ["won", "lost", "insulted"]
FILLER_WORDS = ["the", "day", "was", "long", "and", "we", "walked", "home"]
DIM = 8


def make_documents(n_docs=24, seed=0):
    """Documents whose emotion clause holds an emotion word and whose cause clause,
    always the previous one, holds a cause word."""
    rng = np.random.default_rng(seed)
    docs = []
    for doc_id in range(1, n_docs + 1):
        n_clauses = int(rng.integers(3, 7))
        emotion = int(rng.integers(2, n_clauses + 1))
        cause = emotion - 1
        kind = int(rng.integers(len(EMOTION_WORDS)))
        clauses = []
        for i in range(1, n_clauses + 1):
            words = list(rng.choice(FILLER_WORDS, size=int(rng.integers(2, 6))))
            if i == emotion:
                words.append(EMOTION_WORDS[kind])
            if i == cause:
                words.append(CAUSE_WORDS[kind])
            clauses.append(words)
        docs.append((doc_id, [(emotion, cause)], emotion, EMOTION_WORDS[kind], clauses))
    return docs


def write_corpus(path, documents, pair_style="cn"):
    lines = []
    for doc_id, pairs, emotion, keyword, clauses in documents:
        lines.append(f"{doc_id} {len(clauses)}")
        if pair_style == "cn":
            lines.append(" " + ", ".join(f"({e},{c})" for e, c in pairs))
        else:  # the English corpus writes "(2, 2)," with a trailing comma
            lines.append(" " + " ".join(f"({e}, {c})," for e, c in pairs))
        for i, words in enumerate(clauses, start=1):
            tag = f"{keyword},{keyword}" if i == emotion else "null,null"
            lines.append(f"{i},{tag},{' '.join(words)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def data_dir(tmp_path):
    """A data directory with a 24-document ``en`` corpus, word vectors and two folds."""
    lang_dir = tmp_path / "en"
    lang_dir.mkdir()
    documents = make_documents()
    write_corpus(lang_dir / CORPUS_FILE, documents, pair_style="en")

    rng = np.random.default_rng(1)
    known = EMOTION_WORDS + CAUSE_WORDS + FILLER_WORDS[:-1]  # "home" has no vector
    rows = [f"{word} " + " ".join(f"{v:.4f}" for v in rng.normal(size=DIM)) for word in known]
    (lang_dir / EMBEDDING_FILE).write_text("\n".join(rows) + "\n", encoding="utf-8")

    ids = [doc[0] for doc in documents]
    folds = {
        "fold_1_train": ids[:16],
        "fold_1_val": ids[16:20],
        "fold_1_test": ids[20:],
        "fold_2_train": ids[8:],
        "fold_2_val": ids[4:8],
        "fold_2_test": ids[:4],
    }
    (lang_dir / FOLDS_FILE).write_text(json.dumps(folds), encoding="utf-8")
    return tmp_path
