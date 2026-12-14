"""End-to-end checks on the synthetic corpus: every pipeline runs and learns its pattern."""

import argparse

import pytest
import torch

from ecpe.dataloader import EcpeDataloaderFactory, TrimCollate
from ecpe.models import (
    E2E,
    DqanPairClassifier,
    EcpePairClassifier,
    HBiLstmClassifier,
    InteractiveMultitaskClassifier,
)
from ecpe.train import main, parse_folds
from ecpe.trainers import ClauseTrainer, End2EndTrainer, MultiTaskTrainer, PairTrainer
from ecpe.utils import set_seed

SHAPE = {"max_doc_len": 8, "max_sen_len": 8}


@pytest.fixture
def factory(data_dir):
    set_seed(0)
    return EcpeDataloaderFactory("en", data_dir)


def adam(model):
    return torch.optim.Adam(model.parameters(), lr=0.02)


def test_factory_loads_corpus_and_aligned_embeddings(factory):
    assert len(factory.docs) == 24
    assert factory.emb_matrix.shape == (len(factory.vocabulary), 8)
    train, test = factory.get_docs_by_fold(1)
    assert (len(train), len(test)) == (16, 4)
    assert len(factory.split_docs(1)["val"]) == 4


def test_factory_reports_missing_data(tmp_path):
    with pytest.raises(FileNotFoundError, match="ecpe.download"):
        EcpeDataloaderFactory("en", tmp_path)


def test_batches_are_trimmed_to_their_longest_document(factory):
    train_loader, test_loader = factory.build_pair_dataloader_e2e(1, batch_size=4, **SHAPE)
    for x, sen_lens, doc_lens, distance, y_emotion, y_cause, y_pair in test_loader:
        d, length = int(doc_lens.max()), int(sen_lens.max())
        assert x.shape == (len(doc_lens), d, length)
        assert sen_lens.shape == y_emotion.shape == y_cause.shape == (len(doc_lens), d)
        assert distance.shape == y_pair.shape == (len(doc_lens), d, d)
    assert test_loader.dataset.n_gold == 4


def test_trim_collate_leaves_other_dimensions_alone():
    collate = TrimCollate(["DL", "", ""], doc_lens_field=1, sen_lens_field=2)
    sample = (torch.ones(6, 9), torch.tensor(2), torch.tensor(3))
    x, doc_lens, sen_lens = collate([sample, sample])
    assert x.shape == (2, 2, 3) and doc_lens.shape == (2,)


def test_single_task_trainer_learns_emotion_clauses(factory):
    train_loader, test_loader = factory.build_doc_dataloader(1, batch_size=8, **SHAPE)
    model = HBiLstmClassifier(factory.emb_matrix, 16, 16, p_dropout=0.0)
    result = ClauseTrainer(model, adam(model), task="emotion").fit(train_loader, test_loader, epochs=25)
    assert result["best"]["f1"] >= 0.75


def test_multitask_trainer_and_two_step_pipeline(factory):
    splits = factory.split_docs(1)
    train_loader = factory.doc_dataloader(splits["train"], batch_size=8, shuffle=True, **SHAPE)
    test_loader = factory.doc_dataloader(splits["test"], batch_size=8, **SHAPE)
    val_loader = factory.doc_dataloader(splits["val"], batch_size=8, **SHAPE)

    model = InteractiveMultitaskClassifier(factory.emb_matrix, 16, 16, p_dropout=0.0)
    trainer = MultiTaskTrainer(model, adam(model))
    result = trainer.fit(train_loader, test_loader, val_loader, epochs=25)

    assert len(result["history"]) == 25 and result["history"][0]["val"] is not None
    assert result["history"][-1]["train_loss"] < result["history"][0]["train_loss"]
    assert result["best"]["emotion_f1"] >= 0.75 and result["best"]["cause_f1"] >= 0.75

    # Step 2 is evaluated on the clauses predicted by step 1.
    candidates = trainer.predict_clauses(test_loader)
    assert len(candidates) == len(splits["test"])
    assert all(max(e + c, default=0) <= len(doc["sentences"]) for (e, c), doc in zip(candidates, splits["test"]))

    pair_train = factory.pair_dataloader_ecpe(splits["train"], batch_size=8, shuffle=True, **SHAPE)
    pair_test = factory.pair_dataloader_ecpe(splits["test"], batch_size=8, candidates=candidates, **SHAPE)
    pair_model = EcpePairClassifier(factory.emb_matrix, 16, embedding_dim_pos=8, p_dropout=0.0)
    pair_result = PairTrainer(pair_model, adam(pair_model)).fit(pair_train, pair_test, epochs=5)

    assert pair_test.dataset.n_gold == 4
    assert pair_result["best"]["r"] <= pair_result["best"]["o_r"] + 1e-9  # the filter cannot add pairs
    assert pair_result["best"]["f1"] >= 0.5


def test_fit_restores_the_best_epoch(factory):
    train_loader, test_loader = factory.build_doc_dataloader(1, batch_size=8, **SHAPE)
    model = InteractiveMultitaskClassifier(factory.emb_matrix, 16, 16, p_dropout=0.0)
    trainer = MultiTaskTrainer(model, adam(model))
    result = trainer.fit(train_loader, test_loader, epochs=6)

    best_f1 = max(entry["test"]["f1"] for entry in result["history"])
    assert result["best"]["f1"] == best_f1
    assert trainer.evaluate(test_loader)["f1"] == pytest.approx(best_f1)


def test_dqan_pair_trainer_runs(factory):
    train_loader, test_loader = factory.build_pair_dataloader_dqan(1, batch_size=8, **SHAPE)
    model = DqanPairClassifier(factory.emb_matrix, n_hidden=16, n_head=2, embedding_dim_pos=8)
    result = PairTrainer(model, adam(model)).fit(train_loader, test_loader, epochs=2)
    # With gold candidates every candidate is a true pair.
    assert result["best"]["o_p"] == 1.0 and result["best"]["o_r"] == 1.0


def test_end_to_end_trainer_learns_pairs(factory):
    train_loader, test_loader = factory.build_pair_dataloader_e2e(1, batch_size=8, **SHAPE)
    model = E2E(factory.emb_matrix, n_hidden=16, embedding_dim_pos=8, p_dropout=0.0)
    result = End2EndTrainer(model, adam(model)).fit(train_loader, test_loader, epochs=40)
    assert result["best"]["f1"] >= 0.7
    assert {"p", "r", "emotion_f1", "cause_f1", "loss"} <= result["best"].keys()


def test_parse_folds():
    assert parse_folds("3") == [3]
    assert parse_folds("1-3") == [1, 2, 3]
    assert parse_folds("1,4-5") == [1, 4, 5]
    with pytest.raises(argparse.ArgumentTypeError):
        parse_folds("0-2")


@pytest.mark.parametrize(
    "argv",
    [
        ["clause", "--model", "indep"],
        ["two-step", "--model", "inter-ce", "--pair-model", "dqan", "--pair-epochs", "1"],
        ["e2e", "--first", "cause"],
    ],
)
def test_command_line_runs_every_experiment(data_dir, tmp_path, argv):
    output = tmp_path / "results.json"
    common = [
        "--lang",
        "en",
        "--data-dir",
        str(data_dir),
        "--folds",
        "1-2",
        "--epochs",
        "1",
        "--hidden",
        "8",
        "--max-doc-len",
        "8",
        "--max-sen-len",
        "8",
        "--output",
        str(output),
    ]
    summary = main(argv + common)

    assert set(summary) == {"best", "last"} and "f1" in summary["best"]
    assert output.exists()
