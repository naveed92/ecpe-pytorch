# Emotion Cause Pair Extraction in Pytorch

[![CI](https://github.com/naveed92/ecpe-pytorch/actions/workflows/ci.yml/badge.svg)](https://github.com/naveed92/ecpe-pytorch/actions/workflows/ci.yml)
[![Docs](https://github.com/naveed92/ecpe-pytorch/actions/workflows/docs.yml/badge.svg)](https://naveed92.github.io/ecpe-pytorch/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

PyTorch implementations of three approaches to **Emotion-Cause Pair Extraction (ECPE)**,
with data loading for the Chinese and English benchmark corpora and a command line that
runs each experiment under 10-fold cross-validation.

ECPE takes a document split into clauses and extracts every pair of an emotion clause
and the clause that states its cause. Unlike emotion cause extraction, the emotions are
not given as input. The task was introduced by
[Xia and Ding (2019)](https://aclanthology.org/P19-1096/).

```
1  That day Jobs walked into the lobby of the video game manufacturer Atari and told the personnel director
2  who was startled by his unkempt hair and attire          <- emotion (surprise) and its cause
3  that he would n't leave until they gave him a job .

pairs: (2, 2)
```

## Models

| Approach | Paper | Classes | Command |
| --- | --- | --- | --- |
| Two-step: joint emotion and cause clause extraction (Indep, Inter-EC, Inter-CE), then a pair filter | [Xia and Ding, 2019](https://aclanthology.org/P19-1096/) | `IndependentMultitaskClassifier`, `InteractiveMultitaskClassifier`, `EcpePairClassifier` | `two-step --pair-model ecpe` |
| Two-step with an attention-based pair filter | [Sun et al., 2021](https://arxiv.org/abs/2104.07221) | `DqanPairClassifier` | `two-step --pair-model dqan` |
| End-to-end: clauses and pairs extracted jointly (E2E-PextE, E2E-PextC) | [Singh et al., 2021](https://aclanthology.org/2021.wassa-1.9/) | `E2E` | `e2e` |

These are independent re-implementations, not the authors' code. The two-step and
end-to-end models follow the papers closely. `DqanPairClassifier` keeps the idea of the
dual-questioning attention network, in which the emotion clause and the cause clause
each attend over the whole document, but not its exact architecture.

## Results

Means and standard deviations over the 10 folds, one run per fold with `--seed 0` and
the default settings. Every row can be reproduced with the command in
[Running experiments](#running-experiments); the per-fold numbers are in
[`results/`](results).

**Chinese corpus** (best epoch chosen on the test fold, as in Xia and Ding, 2019)

| Model | Pair P | Pair R | Pair F1 | Pair F1, last epoch | Emotion F1 | Cause F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Two-step, Inter-EC + ECPE filter | 0.675 ± 0.081 | 0.559 ± 0.066 | 0.610 ± 0.065 | 0.605 ± 0.062 | 0.812 ± 0.040 | 0.649 ± 0.068 |
| Two-step, Inter-EC + DQAN filter | 0.671 ± 0.080 | 0.559 ± 0.065 | 0.608 ± 0.064 | 0.598 ± 0.067 | 0.812 ± 0.040 | 0.649 ± 0.068 |
| End-to-end, emotion first (E2E-PextE) | 0.638 ± 0.093 | 0.615 ± 0.070 | 0.624 ± 0.071 | 0.590 ± 0.064 | 0.809 ± 0.032 | 0.617 ± 0.076 |
| End-to-end, cause first (E2E-PextC) | 0.641 ± 0.066 | 0.608 ± 0.076 | 0.623 ± 0.063 | 0.587 ± 0.061 | 0.807 ± 0.032 | 0.602 ± 0.071 |

**English corpus** (best epoch chosen on the validation split)

| Model | Pair P | Pair R | Pair F1 | Pair F1, last epoch | Emotion F1 | Cause F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Two-step, Inter-EC + ECPE filter | 0.556 ± 0.054 | 0.404 ± 0.033 | 0.467 ± 0.033 | 0.462 ± 0.035 | 0.702 ± 0.031 | 0.565 ± 0.021 |
| Two-step, Inter-EC + DQAN filter | 0.535 ± 0.049 | 0.414 ± 0.034 | 0.466 ± 0.034 | 0.465 ± 0.035 | 0.702 ± 0.031 | 0.565 ± 0.021 |
| End-to-end, emotion first (E2E-PextE) | 0.526 ± 0.049 | 0.482 ± 0.045 | 0.500 ± 0.023 | 0.472 ± 0.027 | 0.698 ± 0.031 | 0.515 ± 0.053 |
| End-to-end, cause first (E2E-PextC) | 0.518 ± 0.049 | 0.477 ± 0.024 | 0.495 ± 0.028 | 0.478 ± 0.037 | 0.699 ± 0.027 | 0.527 ± 0.041 |

How to read these:

- **Against the papers.** Xia and Ding report a pair F1 of 0.613 for Inter-EC on the
  Chinese corpus, and Singh et al. report 0.502 for E2E-PextE on the English corpus;
  the corresponding rows here are 0.610 and 0.500. The two-step pipeline scores 0.467 on
  the English corpus, above the 0.437 that Singh et al. report for it.
- **The differences between models are small** compared with the spread across folds,
  and each number comes from a single seed. The tables do not establish a ranking.
- **Selection inflates the Chinese numbers.** "Pair F1" picks the best epoch per fold;
  on the Chinese corpus that choice is made on the test fold. "Pair F1, last epoch"
  involves no selection and is the fairer figure for comparing the two corpora.
- **The DQAN filter is not the published DQAN** (see [Models](#models)), so its row says
  nothing about that paper's results.
- For the two-step rows, emotion and cause F1 are those of the step-1 clause model,
  which is why they are identical for both filters.

## Quick start

```bash
git clone https://github.com/naveed92/ecpe-pytorch.git
cd ecpe-pytorch
pip install -e .

python -m ecpe.download                        # corpora and word vectors, about 105 MB
python -m ecpe.train e2e --lang en --folds 1   # one fold of the end-to-end model
```

Python 3.10 or newer and PyTorch are required. A GPU is not: on a 10-core laptop CPU
an epoch takes roughly 7 to 12 seconds, and a 10-fold run of one model 20 to 45 minutes.

## Running experiments

```bash
# Emotion and cause clause extraction only
python -m ecpe.train clause --model inter-ec --lang cn

# Two-step pipeline: clause extraction, then a pair filter over the predicted clauses
python -m ecpe.train two-step --model inter-ec --pair-model ecpe --lang cn
python -m ecpe.train two-step --model inter-ec --pair-model dqan --lang en

# End-to-end network
python -m ecpe.train e2e --first emotion --lang en --output results/my_run.json
```

After `pip install`, `ecpe-train` and `ecpe-download` are available as commands too.

| Option | Default | Meaning |
| --- | --- | --- |
| `--lang` | `cn` | `cn` or `en` |
| `--folds` | `1-10` | Folds to run, such as `1`, `1-5` or `1,4,7` |
| `--model` | `inter-ec` | Clause model of `clause` and `two-step`: `indep`, `inter-ec` or `inter-ce` |
| `--pair-model` | `ecpe` | Pair filter of `two-step`: `ecpe` or `dqan` |
| `--pair-train-candidates` | `predicted` | Train the pair filter on the clauses step 1 predicts for the training documents, as the original implementation does, or on `gold` clauses |
| `--first` | `emotion` | Task the `e2e` model predicts first: `emotion` (E2E-PextE) or `cause` (E2E-PextC) |
| `--epochs`, `--batch-size`, `--hidden`, `--lr`, `--l2` | per model | Training settings; the defaults follow the reference implementations |
| `--pair-epochs` | 10 | Epochs of the pair filter in `two-step` |
| `--max-doc-len`, `--max-sen-len` | 75, 45 | Clauses per document and tokens per clause kept |
| `--finetune-embeddings` | off | Update the word vectors during training |
| `--seed` | 0 | Random seed; fold `k` uses `seed + k` |
| `--device` | `auto` | `auto` uses CUDA when available, otherwise the CPU |
| `--output` | | Write per-fold and mean results to a JSON file |

## Using the library

```python
import torch

from ecpe.dataloader import EcpeDataloaderFactory
from ecpe.models import E2E
from ecpe.trainers import End2EndTrainer

factory = EcpeDataloaderFactory(lang="en", data_dir="data")  # corpus, vocabulary, embeddings, folds
train_loader, test_loader = factory.build_pair_dataloader_e2e(fold_id=1)

model = E2E(factory.emb_matrix, first="emotion")
optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
result = End2EndTrainer(model, optimizer).fit(train_loader, test_loader, epochs=15)

print(result["best_epoch"], result["best"]["f1"])
```

The factory builds loaders for every model:

| Method | Batches | Model |
| --- | --- | --- |
| `build_doc_dataloader` | `x, sen_lens, doc_lens, y_emotion, y_cause` | clause classifiers |
| `build_pair_dataloader_ecpe` | `x_pair, sen_lens, distance, y_pair` | `EcpePairClassifier` |
| `build_pair_dataloader_dqan` | `x_pair, sen_lens, doc_lens, pair_idx, related_dis1, related_dis2, y_pair` | `DqanPairClassifier` |
| `build_pair_dataloader_e2e` | `x, sen_lens, doc_lens, distance, y_emotion, y_cause, y_pair` | `E2E` |

Each takes a fold number and returns `(train_loader, test_loader)`. The methods without
the `build_` prefix take a list of documents instead, which is how the validation split
and the candidates of a two-step pipeline are passed. `factory.docs` holds the parsed
corpus if you only need the data; see [data/README.md](data/README.md) for its format.

The [API reference](https://naveed92.github.io/ecpe-pytorch/) documents every module and
is rebuilt from the docstrings on each push to `main`.

## Data

The corpora and their 200-dimensional word vectors are downloaded from the repositories
of their authors, [NUSTM/ECPE](https://github.com/NUSTM/ECPE) for Chinese and
[Aaditya-Singh/E2E-ECPE](https://github.com/Aaditya-Singh/E2E-ECPE) for English, at
pinned commits and with checksum verification. Only the cross-validation splits are
stored here. [data/README.md](data/README.md) describes the files, their statistics and
their provenance.

|  | Chinese | English |
| --- | --- | --- |
| Documents | 1,945 | 2,843 |
| Emotion-cause pairs | 2,167 | 3,215 |
| Folds | 10, train and test | 10, train, validation and test |

Neither source repository states a license for its data. The MIT license of this
repository covers the code and split files, not the corpora.

## Evaluation protocol

- **Pair metrics** are precision, recall and F1 over emotion-cause pairs. Recall is
  measured against every gold pair of the evaluated documents, including pairs a
  two-step pipeline never proposes and pairs cut off by `--max-doc-len`.
- **Clause metrics** are precision, recall and F1 of the emotion clauses and of the
  cause clauses.
- **Model selection.** With a validation split (English) the reported epoch is the one
  with the best validation F1. Without one (Chinese) it is the epoch with the best
  *test* F1, which is the protocol of Xia and Ding (2019) and overestimates performance.
  The results therefore also include the scores after the last epoch, which involve no
  selection.
- **Two-step pipeline.** The pair filter is evaluated on the Cartesian product of the
  emotion and cause clauses predicted in step 1. `o_p`, `o_r` and `o_f1` in the output
  are the scores of those candidates before filtering and `keep_rate` is the share the
  filter keeps.

## Project layout

```
src/ecpe/
├── data.py            corpus parser, vocabulary, word vectors, folds
├── download.py        fetches the corpora (python -m ecpe.download)
├── doc_features.py    clause-level features and labels
├── pair_features.py   pair features for each pair model
├── dataloader.py      EcpeDataloaderFactory
├── models/
│   ├── components.py  word attention, clause encoder, document encoder
│   ├── base.py        HBiLstmClassifier, a single-task clause classifier
│   ├── multitask.py   Indep, Inter-EC and Inter-CE
│   ├── pair.py        EcpePairClassifier, DqanPairClassifier
│   └── e2e.py         E2E
├── losses.py          masked cross-entropy losses
├── metrics.py         precision, recall, F1
├── trainers.py        training and evaluation loops
└── train.py           experiments (python -m ecpe.train)
data/                  cross-validation splits; downloads land here
results/               JSON output of the runs reported above
scripts/               build_cv_folds.py, summarize_results.py
tests/                 unit tests and small end-to-end training tests
```

## Development

```bash
pip install -e ".[dev]"
pytest          # runs in a few seconds on a synthetic corpus, no download needed
ruff check . && ruff format --check .
```

To preview the API reference locally, run `pip install -e ".[docs]"` and then
`pdoc ecpe --docformat google`.

## History

This repository merges two earlier ones, `ecpe_experiments` (models and notebooks) and
`ecpe_datasets` (data and loaders), and keeps the commit history of both. The data
files and the notebooks were removed in the process, and the experiments moved from the
notebooks to `ecpe.train`. Code written against the old repositories needs these
changes:

| Before | Now |
| --- | --- |
| `from src.data import ...`, `from ecpe_data.data import ...` | `from ecpe.data import ...` |
| `from models.pair import ...` | `from ecpe.models import ...` |
| `build_vocabulary(path_to_clause_keywords)` | `build_vocabulary(docs)` |
| One-hot labels of shape `(..., 2)` | Class indices |
| `model.loss(...)` | Functions in `ecpe.losses`, applied by the trainers |
| Dropout arguments named `keep_prob` | Drop probabilities named `p_dropout` |

The merge also fixed defects that affect results, so numbers produced with the old
repositories should not be compared with the ones above:

- All ten folds in `cv_folds.json` were the same split. They are now rebuilt from the
  fold files published with each corpus, and the English validation split, previously
  unused, is used for model selection.
- The embedding matrix had twice as many rows as the vocabulary, so words were not
  paired with their pre-trained vectors.
- Dropout stayed active during evaluation, and the end-to-end and attention models
  received keep probabilities where drop probabilities were expected.
- The vocabulary order changed from run to run, which made saved models unusable.
- The pair loaders of `EcpeDataloaderFactory` silently dropped part of the data.
- Word attention was missing its non-linearity, and word vectors were fine-tuned
  although the reference implementations keep them fixed.

## Citation

If you use this code, please cite the papers behind the models and corpora you use.

```bibtex
@inproceedings{xia-ding-2019-emotion,
    title = "Emotion-Cause Pair Extraction: A New Task to Emotion Analysis in Texts",
    author = "Xia, Rui and Ding, Zixiang",
    booktitle = "Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics",
    year = "2019",
    pages = "1003--1012",
    url = "https://aclanthology.org/P19-1096/"
}

@inproceedings{singh-etal-2021-end,
    title = "An End-to-End Network for Emotion-Cause Pair Extraction",
    author = "Singh, Aaditya and Hingane, Shreeshail and Wani, Saim and Modi, Ashutosh",
    booktitle = "Proceedings of the Eleventh Workshop on Computational Approaches to Subjectivity, Sentiment and Social Media Analysis",
    year = "2021",
    pages = "84--91",
    url = "https://aclanthology.org/2021.wassa-1.9/"
}

@inproceedings{sun-etal-2021-dual,
    title = "A Dual-Questioning Attention Network for Emotion-Cause Pair Extraction with Context Awareness",
    author = "Sun, Qixuan and Yin, Yaqi and Yu, Hong",
    booktitle = "International Joint Conference on Neural Networks (IJCNN)",
    year = "2021",
    note = "arXiv:2104.07221"
}

@inproceedings{gui-etal-2016-event,
    title = "Event-Driven Emotion Cause Extraction with Corpus Construction",
    author = "Gui, Lin and Wu, Dongyin and Xu, Ruifeng and Lu, Qin and Zhou, Yu",
    booktitle = "Proceedings of the 2016 Conference on Empirical Methods in Natural Language Processing",
    year = "2016",
    pages = "1639--1649",
    url = "https://aclanthology.org/D16-1170/"
}
```

## License

The code is released under the [MIT License](LICENSE). The corpora are not covered by
it; see [Data](#data).
