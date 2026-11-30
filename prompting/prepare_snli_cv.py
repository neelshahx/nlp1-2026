"""Build cross-validation sets for SNLI prompting experiments.

Same pickle layout as the course's cross_validation_sets.pkl:
    [ {fold: {"training": [((premise, hypothesis), label), ...],
              "validation": [((premise, hypothesis), label), ...]}} ]

Running an LLM on all 550k SNLI pairs is far too slow, so each fold gets:
  - validation: a class-balanced sample of the fold (default 200 per class = 600 pairs)
  - training:   a class-balanced pool from the other folds, used only to pick
                few-shot demonstrations (default 2,000 per class)

Usage:
    python prepare_snli_cv.py
"""
import argparse
import os
import pickle
import random

from datasets import load_dataset


def balanced_sample(items, per_class, rng):
    by_label = {0: [], 1: [], 2: []}
    for item in items:
        by_label[item[1]].append(item)
    out = []
    for label in (0, 1, 2):
        out += rng.sample(by_label[label], per_class)
    rng.shuffle(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k_folds", type=int, default=5)
    ap.add_argument("--eval_per_class", type=int, default=200)
    ap.add_argument("--pool_per_class", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default="data/snli_cv_sets.pkl")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    ds = load_dataset("stanfordnlp/snli")["train"].filter(lambda ex: ex["label"] != -1)
    pairs = [((p, h), y) for p, h, y in zip(ds["premise"], ds["hypothesis"], ds["label"])]
    rng.shuffle(pairs)
    folds = [pairs[i::args.k_folds] for i in range(args.k_folds)]

    sets = {}
    for i in range(args.k_folds):
        others = [x for j, f in enumerate(folds) if j != i for x in f]
        sets[i] = {
            "validation": balanced_sample(folds[i], args.eval_per_class, rng),
            "training": balanced_sample(others, args.pool_per_class, rng),
        }
        print(f"fold {i}: {len(sets[i]['validation'])} eval pairs, "
              f"{len(sets[i]['training'])} demo-pool pairs")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump([sets], f)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
