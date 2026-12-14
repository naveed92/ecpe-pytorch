"""Run ECPE experiments with cross-validation.

Three experiments are available::

    python -m ecpe.train clause   --model inter-ec --lang cn
    python -m ecpe.train two-step --model inter-ec --pair-model ecpe --lang cn
    python -m ecpe.train e2e      --first emotion --lang en --folds 1-3

``clause`` trains an emotion and cause clause classifier. ``two-step`` trains that
classifier, proposes pairs from its predictions and trains a pair filter on top.
``e2e`` trains the end-to-end network. Results are reported per fold and averaged.
"""

from __future__ import annotations

import argparse
import json
import logging

import torch

from ecpe.data import LANGUAGES, N_FOLDS
from ecpe.dataloader import EcpeDataloaderFactory
from ecpe.losses import E2ELoss
from ecpe.models import (
    E2E,
    DqanPairClassifier,
    EcpePairClassifier,
    IndependentMultitaskClassifier,
    InteractiveMultitaskClassifier,
)
from ecpe.trainers import End2EndTrainer, MultiTaskTrainer, PairTrainer
from ecpe.utils import get_device, set_seed

logger = logging.getLogger("ecpe.train")

# Defaults follow the reference implementations of the respective papers.
DEFAULTS = {
    "clause": {"epochs": 15, "batch_size": 32, "l2": 1e-5, "hidden": 100},
    "ecpe": {"epochs": 10, "batch_size": 32, "l2": 1e-5, "hidden": 100},
    "dqan": {"epochs": 10, "batch_size": 128, "l2": 1e-5, "hidden": 200},
    "e2e": {"epochs": 15, "batch_size": 32, "l2": 1e-4, "hidden": 100},
}


def parse_folds(spec):
    """Parse ``"3"``, ``"1-5"`` or ``"1,4,7"`` into a list of fold numbers."""
    folds = []
    for part in spec.split(","):
        first, _, last = part.partition("-")
        folds.extend(range(int(first), int(last or first) + 1))
    if not folds or min(folds) < 1 or max(folds) > N_FOLDS:
        raise argparse.ArgumentTypeError(f"folds must lie between 1 and {N_FOLDS}, got {spec!r}")
    return folds


def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--lang", choices=LANGUAGES, default="cn")
    common.add_argument("--data-dir", default="data")
    common.add_argument("--folds", type=parse_folds, default=list(range(1, N_FOLDS + 1)), help="e.g. 1, 1-5 or 1,4,7")
    common.add_argument("--epochs", type=int, help="training epochs of the main model")
    common.add_argument("--batch-size", type=int)
    common.add_argument("--hidden", type=int, help="LSTM hidden size")
    common.add_argument("--lr", type=float, default=0.005)
    common.add_argument("--l2", type=float, help="weight decay")
    common.add_argument("--max-doc-len", type=int, default=75, help="clauses kept per document")
    common.add_argument("--max-sen-len", type=int, default=45, help="tokens kept per clause")
    common.add_argument(
        "--finetune-embeddings",
        action="store_true",
        help="update the word vectors during training instead of keeping them fixed",
    )
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    common.add_argument("--output", help="write the results to this JSON file")

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tasks = parser.add_subparsers(dest="task", required=True)

    clause = tasks.add_parser("clause", parents=[common], help="emotion and cause clause extraction")
    clause.add_argument("--model", choices=("indep", "inter-ec", "inter-ce"), default="inter-ec")

    two_step = tasks.add_parser("two-step", parents=[common], help="clause extraction followed by pair filtering")
    two_step.add_argument("--model", choices=("indep", "inter-ec", "inter-ce"), default="inter-ec")
    two_step.add_argument("--pair-model", choices=("ecpe", "dqan"), default="ecpe")
    two_step.add_argument("--pair-epochs", type=int, help="training epochs of the pair filter")
    two_step.add_argument(
        "--pair-train-candidates",
        choices=("predicted", "gold"),
        default="predicted",
        help="train the pair filter on the clauses step 1 predicts for the training documents, or on gold clauses",
    )

    e2e = tasks.add_parser("e2e", parents=[common], help="end-to-end pair extraction")
    e2e.add_argument("--first", choices=("emotion", "cause"), default="emotion", help="task predicted first")
    return parser


def _setting(args, name, group):
    """The value of a command-line option, or the default of the model group if it was not given."""
    value = getattr(args, name)
    return value if value is not None else DEFAULTS[group][name]


def _optimizer(model, args, group):
    return torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=_setting(args, "l2", group))


def _loaders(make_loader, splits, args, batch_size, **kwargs):
    """Train, test and validation loaders for one fold; the last is None without validation data."""
    shape = (args.max_doc_len, args.max_sen_len, batch_size)
    extra = {name: {key: value[name] for key, value in kwargs.items()} for name in splits}
    train = make_loader(splits["train"], *shape, shuffle=True, **extra["train"])
    test = make_loader(splits["test"], *shape, shuffle=False, **extra["test"])
    val = make_loader(splits["val"], *shape, shuffle=False, **extra["val"]) if splits["val"] else None
    return train, test, val


def train_clause_model(factory, splits, args, device):
    hidden = _setting(args, "hidden", "clause")
    freeze = not args.finetune_embeddings
    if args.model == "indep":
        model = IndependentMultitaskClassifier(factory.emb_matrix, hidden, hidden, freeze_embeddings=freeze)
    else:
        first = "emotion" if args.model == "inter-ec" else "cause"
        model = InteractiveMultitaskClassifier(
            factory.emb_matrix, hidden, hidden, first=first, freeze_embeddings=freeze
        )

    loaders = _loaders(factory.doc_dataloader, splits, args, _setting(args, "batch_size", "clause"))
    trainer = MultiTaskTrainer(model, _optimizer(model, args, "clause"), device)
    result = trainer.fit(*loaders, epochs=_setting(args, "epochs", "clause"))
    return result, trainer, loaders


def run_clause(factory, splits, args, device):
    result, _, _ = train_clause_model(factory, splits, args, device)
    return {"best_epoch": result["best_epoch"], "best": result["best"], "last": result["last"]}


def run_two_step(factory, splits, args, device):
    logger.info("Step 1: %s clause extraction", args.model)
    clause_result, clause_trainer, (_, test_loader, val_loader) = train_clause_model(factory, splits, args, device)

    # The pair filter is always evaluated on the clauses step 1 predicts. Like the
    # original implementation it is also trained on them by default, so that it sees
    # realistic negative pairs; None stands for the gold clauses.
    candidates = {"train": None, "test": clause_trainer.predict_clauses(test_loader), "val": None}
    if val_loader is not None:
        candidates["val"] = clause_trainer.predict_clauses(val_loader)
    if args.pair_train_candidates == "predicted":
        ordered_train = factory.doc_dataloader(splits["train"], args.max_doc_len, args.max_sen_len, 128)
        candidates["train"] = clause_trainer.predict_clauses(ordered_train)

    group = args.pair_model
    hidden, freeze = DEFAULTS[group]["hidden"], not args.finetune_embeddings
    if group == "ecpe":
        model = EcpePairClassifier(factory.emb_matrix, hidden, freeze_embeddings=freeze)
        make_loader = factory.pair_dataloader_ecpe
    else:
        model = DqanPairClassifier(factory.emb_matrix, hidden, freeze_embeddings=freeze)
        make_loader = factory.pair_dataloader_dqan

    logger.info("Step 2: %s pair filter", group)
    loaders = _loaders(make_loader, splits, args, DEFAULTS[group]["batch_size"], candidates=candidates)
    trainer = PairTrainer(model, _optimizer(model, args, group), device)
    result = trainer.fit(*loaders, epochs=args.pair_epochs or DEFAULTS[group]["epochs"])
    return {
        "best_epoch": result["best_epoch"],
        "best": result["best"],
        "last": result["last"],
        "clause": clause_result["best"],
    }


def run_e2e(factory, splits, args, device):
    freeze = not args.finetune_embeddings
    model = E2E(factory.emb_matrix, _setting(args, "hidden", "e2e"), first=args.first, freeze_embeddings=freeze)
    loaders = _loaders(factory.e2e_dataloader, splits, args, _setting(args, "batch_size", "e2e"))
    trainer = End2EndTrainer(model, _optimizer(model, args, "e2e"), device, E2ELoss())
    result = trainer.fit(*loaders, epochs=_setting(args, "epochs", "e2e"))
    return {"best_epoch": result["best_epoch"], "best": result["best"], "last": result["last"]}


RUNNERS = {"clause": run_clause, "two-step": run_two_step, "e2e": run_e2e}


def mean_metrics(fold_results, key):
    """Average every metric under ``key`` over the folds."""
    names = fold_results[0][key].keys()
    return {name: sum(result[key][name] for result in fold_results) / len(fold_results) for name in names}


def _format(metrics):
    return "  ".join(f"{name} {value:.4f}" for name, value in metrics.items() if name != "loss")


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    device = get_device(args.device)

    set_seed(args.seed)
    factory = EcpeDataloaderFactory(args.lang, args.data_dir, seed=args.seed)

    fold_results = []
    for fold in args.folds:
        splits = factory.split_docs(fold)
        selection = "validation" if splits["val"] else "test"
        logger.info(
            "\n=== fold %d: %d train, %d val, %d test documents; best epoch chosen on the %s set ===",
            fold,
            len(splits["train"]),
            len(splits["val"]),
            len(splits["test"]),
            selection,
        )
        set_seed(args.seed + fold)
        result = RUNNERS[args.task](factory, splits, args, device)
        result["fold"] = fold
        fold_results.append(result)
        logger.info("fold %d best (epoch %d): %s", fold, result["best_epoch"], _format(result["best"]))

    summary = {key: mean_metrics(fold_results, key) for key in ("best", "last")}
    logger.info("\n=== mean over %d fold(s) ===", len(fold_results))
    logger.info("best epoch:  %s", _format(summary["best"]))
    logger.info("last epoch:  %s", _format(summary["last"]))

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump({"args": vars(args), "mean": summary, "folds": fold_results}, f, indent=2)
        logger.info("Results written to %s", args.output)
    return summary


if __name__ == "__main__":
    main()
