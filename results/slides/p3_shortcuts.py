"""Slide 5 (why LoRA is robust): do Systems lean on SNLI's annotation shortcuts? Two views, both as in P2.

    PYTHONPATH=. uv run python results/slides/p3_shortcuts.py [--full] [--bda]

1. Hard Pairs: SNLI dev Pairs that P2's hypothesis-only model (GloVe LSTM, mean over its fold models) gets wrong,
   i.e. where the hypothesis alone does not give the Label away (Gururangan et al., 2018). Accuracy on easy vs hard
   Pairs per System, with a bootstrap interval for the gap. Valid on SNLI only: MNLI has its own artifacts.
2. --bda: P2's Bayesian data analysis (``nli.analysis.fit_bda``): correctness ~ System intercept + per-System
   weights on gold Label, lengths, word overlap, negation and SNLI cue words. On SNLI dev it uses P2's 900 analysis
   items (300 per Label, same seed), on MNLI each full genre; cue words always come from SNLI train, so on MNLI the
   weights say whether a System still reacts to SNLI's shortcuts.
"""

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import testsets_summary as T  # noqa: E402

from dario import robustness as rb  # noqa: E402

HYP_ONLY = "results/snli-glove-bowman-lstm-combiner=hypothesis_only-865f2705/predictions"
SYSTEMS = ["Qwen prompt", "Qwen LoRA", "Llama LoRA", "P2 GloVe GRU", "P2 ensemble"]
FEATURES = ["hypothesis_len", "premise_len", "overlap", "negation", "cue_gold", "cue_misleading"]
DIFFERENCES = [("Qwen LoRA", "P2 GloVe GRU"), ("Llama LoRA", "P2 ensemble"), ("Qwen LoRA", "Qwen prompt")]


def hard_ids() -> set[str]:
    """SNLI dev ids the hypothesis-only fold ensemble (mean probability) gets wrong."""
    frames = [pd.read_csv(f) for f in sorted(glob.glob(f"{HYP_ONLY}/*-dev.csv"))]
    probs = pd.concat(frames).groupby("id")[rb.PROB_COLUMNS].mean()
    label = frames[0].set_index("id")["label"].loc[probs.index]
    return set(probs.index[probs.to_numpy().argmax(axis=1) != label.to_numpy()])


def hard_table(preds: pd.DataFrame, hard: set[str], n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Per System: accuracy on easy and hard Pairs and the gap, with a bootstrap interval over Pairs."""
    rng = np.random.default_rng(seed)
    rows = []
    for system, df in preds.groupby("system", sort=False):
        per_item = (df["pred"] == df["label"]).groupby(df["id"]).mean()
        is_hard = per_item.index.isin(hard)
        easy, hardv = per_item[~is_hard].to_numpy(), per_item[is_hard].to_numpy()
        gaps = [rng.choice(easy, len(easy)).mean() - rng.choice(hardv, len(hardv)).mean() for _ in range(n_boot)]
        rows.append({"system": system, "easy": easy.mean(), "hard": hardv.mean(), "gap": easy.mean() - hardv.mean(),
                     "gap_low": np.quantile(gaps, 0.025), "gap_high": np.quantile(gaps, 0.975),
                     "n_hard": int(is_hard.sum()), "n": len(per_item)})
    return pd.DataFrame(rows)


def bda(preds: pd.DataFrame, pairs: pd.DataFrame, ids) -> None:
    """Fit P2's BDA model on ``ids`` and print accuracy and the weight differences in DIFFERENCES."""
    from nli import analysis, data
    from nli.tokenizers import build_tokenizer

    snli = data.load_snli()
    tokenizer = build_tokenizer({"kind": "wordlevel", "min_frequency": 1}).train(data.texts(snli["train"]))
    cues = analysis.cue_words(snli["train"], tokenizer, top_n=15, smoothing=100.0)
    features = analysis.item_features(pairs, tokenizer).join(analysis.cue_features(pairs, tokenizer, cues)).loc[ids]
    table = preds[preds["id"].isin(ids)].rename(columns={"replicate": "seed"}).assign(fold=0)
    table["correct"] = (table["pred"] == table["label"]).astype(int)
    table["system_id"] = pd.Categorical(table["system"], categories=SYSTEMS).codes
    mcmc, posterior = analysis.fit_bda(table, features, FEATURES, num_chains=2)
    print("diagnostics:", analysis.diagnostics(mcmc))
    for a, b in DIFFERENCES:
        print(f"\nweights {a} − {b} (logit, standardised features; p_positive = P(difference > 0))")
        print(analysis.weight_differences(posterior, a, b).round(3).to_string(index=False))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="the -full Test sets")
    ap.add_argument("--bda", action="store_true", help="also fit the BDA model (slow)")
    a = ap.parse_args(argv)
    suffix = "-full" if a.full else ""
    dev = f"snli-dev{suffix}"
    sets = T.load_testsets([dev] + ([f"mnli-fiction{suffix}", f"mnli-telephone{suffix}"] if a.bda else []))
    preds = T.collect(sets)
    preds = preds[preds["system"].isin(SYSTEMS)]
    hard = hard_ids()
    print(f"hypothesis-only ensemble: {len(hard)} hard SNLI dev Pairs; on {dev}:")
    print(hard_table(preds[preds["testset"] == dev], hard).round(3).to_string(index=False))
    if a.bda:
        from nli import analysis, data

        p2_items = analysis.analysis_ids(data.load_snli()["dev"], n_per_label=300, seed=0)
        for name, pairs in sets.items():
            ids = pairs["id"][pairs["id"].isin(p2_items)] if name.startswith("snli-dev") else pairs["id"]
            print(f"\n=== BDA on {name}: {len(ids)} Pairs")
            bda(preds[preds["testset"] == name], pairs, ids.to_numpy())


if __name__ == "__main__":
    main()
