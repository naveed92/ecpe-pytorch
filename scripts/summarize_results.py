"""Print the results table of the README from the JSON files written by ``ecpe.train``.

python scripts/summarize_results.py results/*.json
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def describe(args):
    if args["task"] == "e2e":
        return f"End-to-end, {args['first']} first"
    if args["task"] == "two-step":
        return f"Two-step, {args['model']} + {args['pair_model']} filter"
    return f"Clause extraction, {args['model']}"


def mean_std(values):
    spread = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):.3f} ± {spread:.3f}"


def main(paths):
    rows = []
    for path in sorted(paths):
        result = json.loads(Path(path).read_text(encoding="utf-8"))
        folds = result["folds"]
        clause = [fold.get("clause", fold["best"]) for fold in folds]
        pair = result["args"]["task"] != "clause"  # the clause task has no pair metrics
        rows.append(
            (
                result["args"]["lang"],
                describe(result["args"]),
                mean_std([fold["best"]["p"] for fold in folds]) if pair else "",
                mean_std([fold["best"]["r"] for fold in folds]) if pair else "",
                mean_std([fold["best"]["f1"] for fold in folds]) if pair else "",
                mean_std([fold["last"]["f1"] for fold in folds]) if pair else "",
                mean_std([c["emotion_f1"] for c in clause]),
                mean_std([c["cause_f1"] for c in clause]),
                str(len(folds)),
            )
        )

    header = ("Corpus", "Model", "Pair P", "Pair R", "Pair F1", "Pair F1, last epoch", "Emotion F1", "Cause F1")
    header += ("Folds",)
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join(" --- " for _ in header) + "|")
    for row in rows:
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main(sys.argv[1:])
