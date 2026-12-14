# Data

This directory holds the cross-validation splits. The corpora and word vectors are not
stored in this repository; download them from their authors' repositories with

```bash
python -m ecpe.download          # or: ecpe-download --lang en
```

which leaves the directory looking like this:

```
data/
├── cn/
│   ├── all_data_pair.txt   corpus            (downloaded, 1.4 MB)
│   ├── w2v_200.txt         word vectors      (downloaded, 83 MB)
│   └── cv_folds.json       10-fold splits    (in this repository)
└── en/
    ├── all_data_pair.txt   corpus            (downloaded, 1.3 MB)
    ├── w2v_200.txt         word vectors      (downloaded, 21 MB)
    └── cv_folds.json       10-fold splits    (in this repository)
```

Every download is pinned to a commit and checked against a SHA-256 digest, see
[`src/ecpe/download.py`](../src/ecpe/download.py).

## Corpora

|                               | Chinese (`cn`)                              | English (`en`)                                   |
| ----------------------------- | ------------------------------------------- | ------------------------------------------------ |
| Introduced by                 | [Xia and Ding, 2019][ecpe]                  | [Singh et al., 2021][e2e]                        |
| Built on                      | emotion cause corpus of [Gui et al., 2016][gui] | NTCIR-13 emotion cause extraction corpus     |
| Downloaded from               | [NUSTM/ECPE][ecpe-repo]                     | [Aaditya-Singh/E2E-ECPE][e2e-repo]               |
| Documents                     | 1,945                                       | 2,843                                            |
| Emotion-cause pairs           | 2,167                                       | 3,215                                            |
| Documents with several pairs  | 199                                         | 306                                              |
| Clauses per document          | 14.8 on average, 73 at most                 | 7.7 on average, 41 at most                       |
| Tokens per clause             | 5.9 on average, 43 at most                  | 8.4 on average, 151 at most                      |
| Vocabulary with a word vector | 12,156 of 24,094 words                      | 12,194 of 12,807 words                           |
| Splits per fold               | train, test                                 | train, validation, test                          |

## Licensing

Neither source repository states a license for its data, and both corpora derive from
earlier resources with their own terms. The MIT license of this repository covers the
code and the split files only. Check with the original authors before redistributing
the corpora or using them outside research, and cite their papers when you use them.

## `all_data_pair.txt`

One block per document. The first line holds the document id and the number of
clauses, the second line the gold `(emotion clause, cause clause)` pairs, and each
following line one clause as `index,emotion category,emotion keyword,tokens`. Clause
indices start at 1 and tokens are separated by spaces.

```
1 3
 (2, 2),
1,null,null,That day Jobs walked into the lobby of the video game manufacturer Atari and told the personnel director
2,surprise,was startled by,who was startled by his unkempt hair and attire
3,null,null,that he would n't leave until they gave him a job .
```

`ecpe.data.load_data` turns this into

```python
{
    "doc_id": 1,
    "pairs": [(2, 2)],
    "sentences": [
        {"sent_id": 1, "tokens": ["that", "day", "jobs", ...], "emotion": "null", "phrase": "null"},
        {"sent_id": 2, "tokens": ["who", "was", "startled", ...], "emotion": "surprise", "phrase": "was startled by"},
        {"sent_id": 3, "tokens": ["that", "he", "would", "n't", ...], "emotion": "null", "phrase": "null"},
    ],
}
```

Tokens are lower-cased on loading. A document can have several pairs, and one clause
can be both an emotion and a cause.

## `w2v_200.txt`

200-dimensional word vectors in word2vec text format: one `word v1 ... v200` line per
word. The Chinese file starts with a `<words> <dimensions>` header line and the English
file does not; the loader accepts both. Words of the corpus without a vector are
initialised at random.

## `cv_folds.json`

A JSON object mapping `fold_<k>_train`, `fold_<k>_test` and, for English,
`fold_<k>_val` to lists of document ids, for `k` from 1 to 10. They are the splits
published with each corpus, reduced to ids by
[`scripts/build_cv_folds.py`](../scripts/build_cv_folds.py).

- The Chinese folds partition the corpus: every document is in exactly one test set.
- The English folds each hold out 284 documents for testing and another 284 for
  validation. The ten test sets are disjoint and cover 2,840 of the 2,843 documents.
- Document 1807 appears in two Chinese fold files but not in the Chinese corpus file,
  and is left out.

[ecpe]: https://aclanthology.org/P19-1096/
[e2e]: https://aclanthology.org/2021.wassa-1.9/
[gui]: https://aclanthology.org/D16-1170/
[ecpe-repo]: https://github.com/NUSTM/ECPE
[e2e-repo]: https://github.com/Aaditya-Singh/E2E-ECPE
