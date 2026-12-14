"""Corpus parsing, vocabulary, pre-trained word vectors and cross-validation folds."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

LANGUAGES = ("cn", "en")
PAD_TOKEN = "PAD"
OOV_TOKEN = "OOV"

CORPUS_FILE = "all_data_pair.txt"
EMBEDDING_FILE = "w2v_200.txt"
FOLDS_FILE = "cv_folds.json"
N_FOLDS = 10

_PAIR_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")


def load_data(input_path):
    """Read a corpus in the ECPE text format.

    Each document is a header line ``<doc_id> <n_clauses>``, a line listing the gold
    ``(emotion_clause, cause_clause)`` pairs, then one line per clause::

        1 3
         (2, 2),
        1,null,null,That day Jobs walked into the lobby ...
        2,surprise,was startled by,who was startled by his unkempt hair and attire
        3,null,null,that he would n't leave until they gave him a job .

    Clause indices are 1-based. Tokens are lower-cased.

    Returns:
        list[dict]: one dictionary per document with keys ``doc_id`` (int), ``pairs``
        (list of ``(emotion_clause, cause_clause)`` tuples) and ``sentences``, a list of
        dictionaries with keys ``sent_id`` (int), ``tokens`` (list[str]), ``emotion`` (the
        emotion category or ``"null"``) and ``phrase`` (the emotion keyword or ``"null"``).
    """
    with open(input_path, encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f]

    docs = []
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue

        header = lines[i].split()
        if len(header) != 2:
            raise ValueError(f"{input_path}:{i + 1}: expected '<doc_id> <n_clauses>', got {lines[i]!r}")
        doc_id, doc_len = int(header[0]), int(header[1])
        clause_lines = lines[i + 2 : i + 2 + doc_len]
        if len(clause_lines) != doc_len:
            raise ValueError(f"{input_path}: document {doc_id} is truncated")

        pairs = [(int(e), int(c)) for e, c in _PAIR_RE.findall(lines[i + 1])]
        sentences = []
        for line in clause_lines:
            # Only the first three commas are separators; the clause text may contain more.
            sent_id, emotion, phrase, text = line.split(",", 3)
            sentences.append(
                {
                    "sent_id": int(sent_id),
                    "tokens": text.lower().split(),
                    "emotion": emotion.strip(),
                    "phrase": phrase.strip(),
                }
            )

        docs.append({"doc_id": doc_id, "pairs": pairs, "sentences": sentences})
        i += 2 + doc_len

    logger.info("Loaded %d documents from %s", len(docs), input_path)
    return docs


def build_vocabulary(docs, pad_token=PAD_TOKEN, oov_token=OOV_TOKEN):
    """Build a vocabulary from every token in ``docs``.

    Words are sorted, so the same corpus always yields the same ids. The padding token
    gets id 0 and the out-of-vocabulary token the last id.

    Returns:
        (words, word2id, id2word): the word list, where ``words[i]`` has id ``i``, and
        the two lookup dictionaries.
    """
    tokens = {token for doc in docs for sent in doc["sentences"] for token in sent["tokens"]}
    tokens -= {pad_token, oov_token}
    words = [pad_token] + sorted(tokens) + [oov_token]
    word2id = {word: i for i, word in enumerate(words)}
    id2word = dict(enumerate(words))
    return words, word2id, id2word


def load_w2v(embedding_path, vocabulary, seed=0):
    """Build the embedding matrix for ``vocabulary`` from a word2vec text file.

    The file holds one ``word v1 v2 ...`` row per word, optionally preceded by a
    ``<n_words> <dim>`` header line.

    Returns:
        numpy.ndarray: float32 array of shape ``(len(vocabulary), dim)`` whose row ``i``
        is the vector of ``vocabulary[i]``. Row 0 (padding) is zero. Words without a
        pre-trained vector, and the out-of-vocabulary token in the last row, are drawn
        from U(-0.1, 0.1) with the given seed.
    """
    wanted = set(vocabulary)
    vectors = {}
    with open(embedding_path, encoding="utf-8") as f:
        first = f.readline().rstrip("\n")
        if not re.fullmatch(r"\d+ \d+", first):  # no header: the first line is a vector
            f.seek(0)
        for line in f:
            word, _, values = line.rstrip("\n").partition(" ")
            if word in wanted:
                vectors[word] = np.array(values.split(), dtype=np.float32)

    if not vectors:
        raise ValueError(f"No vocabulary word has a vector in {embedding_path}")
    dim = len(next(iter(vectors.values())))

    rng = np.random.default_rng(seed)
    embedding = rng.uniform(-0.1, 0.1, size=(len(vocabulary), dim)).astype(np.float32)
    embedding[0] = 0.0
    for i, word in enumerate(vocabulary):
        if word in vectors:
            embedding[i] = vectors[word]

    logger.info(
        "Embeddings: %d of %d words have a pre-trained vector in %s",
        len(vectors),
        len(vocabulary),
        embedding_path,
    )
    return embedding


def load_folds(folds_path):
    """Load the cross-validation splits: ``fold_<k>_<split>`` mapped to lists of document ids."""
    with open(folds_path, encoding="utf-8") as f:
        return json.load(f)


def split_by_fold(docs, folds, fold_id):
    """Split ``docs`` into the train, validation and test documents of one fold.

    Returns:
        dict: ``{"train": [...], "val": [...], "test": [...]}``. ``val`` is empty when
        the corpus has no validation split (the Chinese corpus).
    """
    if f"fold_{fold_id}_test" not in folds:
        raise ValueError(f"Unknown fold {fold_id!r}; folds are numbered 1 to {N_FOLDS}")
    splits = {}
    for name in ("train", "val", "test"):
        ids = set(folds.get(f"fold_{fold_id}_{name}", []))
        splits[name] = [doc for doc in docs if doc["doc_id"] in ids]
    return splits


def corpus_paths(data_dir, lang):
    """Paths of the corpus, embedding and fold files of a language under ``data_dir``."""
    if lang not in LANGUAGES:
        raise ValueError(f"lang must be one of {LANGUAGES}, got {lang!r}")
    root = Path(data_dir) / lang
    return root / CORPUS_FILE, root / EMBEDDING_FILE, root / FOLDS_FILE
