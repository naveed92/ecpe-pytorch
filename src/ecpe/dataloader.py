"""PyTorch DataLoaders for the ECPE models.

Every batch is a tuple whose last entries are the labels. Its layout is given in the
docstring of the method that builds the loader and matches the trainer of the same
model in :mod:`ecpe.trainers`.
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset

from ecpe.data import build_vocabulary, corpus_paths, load_data, load_folds, load_w2v, split_by_fold
from ecpe.doc_features import get_doc_features_batch
from ecpe.pair_features import (
    get_pair_features_dqan,
    get_pair_features_e2e,
    get_pair_features_ecpe,
    gold_pair_ids,
)


class EcpeDataset(TensorDataset):
    """A TensorDataset that also records ``n_gold``, the number of gold pairs in the
    documents it was built from. Pair recall is measured against this number, so pairs
    lost to truncation or never proposed as candidates still count as misses."""

    def __init__(self, *arrays, n_gold):
        super().__init__(*(torch.as_tensor(a) for a in arrays))
        self.n_gold = n_gold


class TrimCollate:
    """Stack samples into a batch and cut the padding the batch does not need.

    ``axes`` holds, per field, the meaning of each dimension after the batch dimension:
    ``"D"`` for clauses of a document, ``"L"`` for tokens of a clause, anything else is
    left alone. Clause dimensions are cut to the longest document of the batch and token
    dimensions to its longest clause.
    """

    def __init__(self, axes, doc_lens_field, sen_lens_field):
        self.axes = axes
        self.doc_lens_field = doc_lens_field
        self.sen_lens_field = sen_lens_field

    def __call__(self, samples):
        batch = [torch.stack(field) for field in zip(*samples)]
        limits = {
            "D": int(batch[self.doc_lens_field].max()),
            "L": max(int(batch[self.sen_lens_field].max()), 1),
        }
        trimmed = []
        for tensor, axes in zip(batch, self.axes):
            index = (slice(None), *(slice(0, limits[axis]) if axis in limits else slice(None) for axis in axes))
            trimmed.append(tensor[index])
        return tuple(trimmed)


class EcpeDataloaderFactory:
    """Load a corpus once and build DataLoaders for any model and fold.

    Attributes:
        lang (str): ``"cn"`` or ``"en"``.
        docs (list[dict]): the parsed corpus, see :func:`ecpe.data.load_data`.
        vocabulary, word2id, id2word: see :func:`ecpe.data.build_vocabulary`.
        emb_matrix (numpy.ndarray): word vectors aligned with the vocabulary.
        folds (dict): cross-validation splits.
    """

    def __init__(self, lang="en", data_dir="data", seed=0):
        self.lang = lang
        corpus_path, embedding_path, folds_path = corpus_paths(data_dir, lang)
        for path in (corpus_path, embedding_path):
            if not path.exists():
                raise FileNotFoundError(f"{path} not found. Run `python -m ecpe.download --lang {lang}` first.")

        self.docs = load_data(corpus_path)
        self.vocabulary, self.word2id, self.id2word = build_vocabulary(self.docs)
        self.emb_matrix = load_w2v(embedding_path, self.vocabulary, seed=seed)
        self.folds = load_folds(folds_path)

    def split_docs(self, fold_id=1):
        """The documents of a fold as ``{"train": [...], "val": [...], "test": [...]}``.
        ``val`` is empty for the Chinese corpus."""
        return split_by_fold(self.docs, self.folds, fold_id)

    def get_docs_by_fold(self, fold_id=1):
        """The ``(train_docs, test_docs)`` of a fold."""
        splits = self.split_docs(fold_id)
        return splits["train"], splits["test"]

    # Loaders over an explicit list of documents

    def doc_dataloader(self, docs, max_doc_len=75, max_sen_len=45, batch_size=32, shuffle=False):
        """Clause-level loader. Batches are ``(x, sen_lens, doc_lens, y_emotion, y_cause)``."""
        x, y_emotion, y_cause, sen_lens, doc_lens, _ = get_doc_features_batch(
            docs, self.word2id, max_doc_len, max_sen_len
        )
        dataset = EcpeDataset(x, sen_lens, doc_lens, y_emotion, y_cause, n_gold=_count_pairs(docs))
        collate = TrimCollate(["DL", "D", "", "D", "D"], doc_lens_field=2, sen_lens_field=1)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)

    def pair_dataloader_ecpe(self, docs, max_doc_len=75, max_sen_len=45, batch_size=32, shuffle=False, candidates=None):
        """Loader for :class:`ecpe.models.EcpePairClassifier`.
        Batches are ``(x_pair, sen_lens, distance, y_pair)``."""
        _, y, x, sen_lens, distance = get_pair_features_ecpe(
            docs, self.word2id, max_doc_len, max_sen_len, candidates=candidates
        )
        dataset = EcpeDataset(x, sen_lens, distance, y, n_gold=_count_pairs(docs))
        # Step 1 may propose no pair at all, and an empty dataset cannot be shuffled.
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle and len(dataset) > 0)

    def pair_dataloader_dqan(
        self, docs, max_doc_len=75, max_sen_len=45, batch_size=128, shuffle=False, candidates=None
    ):
        """Loader for :class:`ecpe.models.DqanPairClassifier`. Batches are
        ``(x_pair, sen_lens, doc_lens, pair_idx, related_dis1, related_dis2, y_pair)``."""
        _, y, x, pair_idx, sen_lens, doc_lens, dis1, dis2 = get_pair_features_dqan(
            docs, self.word2id, max_doc_len, max_sen_len, candidates=candidates
        )
        dataset = EcpeDataset(x, sen_lens, doc_lens, pair_idx, dis1, dis2, y, n_gold=_count_pairs(docs))
        collate = TrimCollate(["DL", "D", "", "", "D", "D", ""], doc_lens_field=2, sen_lens_field=1)
        # The model uses batch normalisation, which cannot train on a batch of one pair.
        drop_last = shuffle and len(dataset) % batch_size == 1
        shuffle = shuffle and len(dataset) > 0
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, drop_last=drop_last)

    def e2e_dataloader(self, docs, max_doc_len=75, max_sen_len=45, batch_size=32, shuffle=False):
        """Loader for :class:`ecpe.models.E2E`. Batches are
        ``(x, sen_lens, doc_lens, distance, y_emotion, y_cause, y_pair)``."""
        x, y_emotion, y_cause, sen_lens, doc_lens, _ = get_doc_features_batch(
            docs, self.word2id, max_doc_len, max_sen_len
        )
        y_pair, distance = get_pair_features_e2e(docs, max_doc_len)
        dataset = EcpeDataset(x, sen_lens, doc_lens, distance, y_emotion, y_cause, y_pair, n_gold=_count_pairs(docs))
        collate = TrimCollate(["DL", "D", "", "DD", "D", "D", "DD"], doc_lens_field=2, sen_lens_field=1)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)

    # Train and test loaders of one cross-validation fold

    def build_doc_dataloader(self, fold_id=1, max_sen_len=45, max_doc_len=75, batch_size=32):
        """``(train_loader, test_loader)`` of clause-level batches for a fold."""
        return self._build(self.doc_dataloader, fold_id, max_doc_len, max_sen_len, batch_size)

    def build_pair_dataloader_ecpe(self, fold_id=1, max_sen_len=45, max_doc_len=75, batch_size=32):
        """``(train_loader, test_loader)`` for the pair filter of Xia and Ding (2019),
        with the gold emotion and cause clauses as candidates."""
        return self._build(self.pair_dataloader_ecpe, fold_id, max_doc_len, max_sen_len, batch_size)

    def build_pair_dataloader_dqan(self, fold_id=1, max_sen_len=45, max_doc_len=75, batch_size=128):
        """``(train_loader, test_loader)`` for the dual-questioning attention network,
        with the gold emotion and cause clauses as candidates."""
        return self._build(self.pair_dataloader_dqan, fold_id, max_doc_len, max_sen_len, batch_size)

    def build_pair_dataloader_e2e(self, fold_id=1, max_sen_len=45, max_doc_len=75, batch_size=32):
        """``(train_loader, test_loader)`` for the end-to-end network."""
        return self._build(self.e2e_dataloader, fold_id, max_doc_len, max_sen_len, batch_size)

    def _build(self, make_loader, fold_id, max_doc_len, max_sen_len, batch_size):
        train_docs, test_docs = self.get_docs_by_fold(fold_id)
        train_loader = make_loader(train_docs, max_doc_len, max_sen_len, batch_size, shuffle=True)
        test_loader = make_loader(test_docs, max_doc_len, max_sen_len, batch_size, shuffle=False)
        return train_loader, test_loader


def _count_pairs(docs):
    return len(gold_pair_ids(docs))
