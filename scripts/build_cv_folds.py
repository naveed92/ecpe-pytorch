"""Rebuild data/<lang>/cv_folds.json from the fold files published with each corpus.

The original repositories ship every fold as a full copy of its documents. This script
reads only the document ids from those files, at the same pinned commits as
``ecpe.download``, and stores them as ``fold_<k>_<split>`` lists. The result is
committed, so this only needs to be run to verify or regenerate it::

    python -m ecpe.download
    python scripts/build_cv_folds.py
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from ecpe.data import CORPUS_FILE, FOLDS_FILE, LANGUAGES, N_FOLDS, load_data
from ecpe.download import SOURCES

SPLITS = {"cn": ("train", "test"), "en": ("train", "val", "test")}


def fold_doc_ids(url):
    """Document ids of a fold file, in file order."""
    request = urllib.request.Request(url, headers={"User-Agent": "ecpe-download"})
    with urllib.request.urlopen(request, timeout=60) as response:
        lines = response.read().decode("utf-8").split("\n")

    ids = []
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        doc_id, doc_len = (int(field) for field in lines[i].split())
        ids.append(doc_id)
        i += 2 + doc_len  # skip the pair line and the clauses
    return ids


def build_folds(lang, data_dir):
    known = {doc["doc_id"] for doc in load_data(Path(data_dir) / lang / CORPUS_FILE)}
    folds = {}
    for k in range(1, N_FOLDS + 1):
        for split in SPLITS[lang]:
            ids = fold_doc_ids(f"{SOURCES[lang]['base_url']}fold{k}_{split}.txt")
            unknown = sorted(set(ids) - known)
            if unknown:
                print(f"{lang} fold {k} {split}: dropping ids missing from {CORPUS_FILE}: {unknown}")
            folds[f"fold_{k}_{split}"] = [doc_id for doc_id in ids if doc_id in known]

        parts = [set(folds[f"fold_{k}_{split}"]) for split in SPLITS[lang]]
        if sum(len(part) for part in parts) != len(set().union(*parts)):
            raise ValueError(f"{lang} fold {k}: a document appears in more than one split")
    return folds


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lang", nargs="+", choices=LANGUAGES, default=list(LANGUAGES))
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    for lang in args.lang:
        folds = build_folds(lang, args.data_dir)
        path = Path(args.data_dir) / lang / FOLDS_FILE
        with open(path, "w", encoding="utf-8") as f:
            json.dump(folds, f, separators=(",", ":"))
            f.write("\n")
        sizes = {split: len(folds[f"fold_1_{split}"]) for split in SPLITS[lang]}
        print(f"Wrote {path}: {N_FOLDS} folds, fold 1 sizes {sizes}")


if __name__ == "__main__":
    main()
