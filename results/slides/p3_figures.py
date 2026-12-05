"""Slide 5 and 6 figures: accuracy vs Coverage under Abstention per Test set, and the LoRA vs P2 learning curve.

    PYTHONPATH=. uv run python results/slides/p3_figures.py      # from the repo root
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dario import robustness as rb
from dario.lora_results import read_adapters
from results.slides import testsets_summary as ts

FIGS = Path("results/slides/figures")
COLOURS = {"Qwen prompt, Top Label": "#a0aec0", "Qwen LoRA": "#2b6cb0", "Llama LoRA": "#6b46c1",
           "P2 ensemble": "#dd6b20"}
LABELS = {"Qwen prompt, Top Label": "Qwen prompt"}
PANELS = {"snli-dev-full": "SNLI dev", "MNLI": "MNLI (fiction + telephone)", "sick": "SICK"}
THRESHOLD = 0.8
MIN_COVERAGE = 0.05  # below this SICK has under 30 answered Pairs per replicate: noise
P2_GRU = {44_000: "lc-train_fraction=0.1-d01a3213", 110_000: "lc-train_fraction=0.25-dc5aade0",
          220_000: "lc-train_fraction=0.5-ebee8de6", 440_000: "freeze_embeddings=False-dc7ea50d"}


def style() -> None:
    plt.rcParams.update({"font.family": "Helvetica", "font.size": 13, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 200, "savefig.transparent": True})


def coverage_figure(out: Path) -> pd.DataFrame:
    """One panel per Test set: accuracy on answered Pairs vs Coverage as the threshold rises; dot at 0.8."""
    testsets = ts.load_testsets(["snli-dev-full", "mnli-fiction-full", "mnli-telephone-full", "sick"])
    preds = ts.collect(testsets)
    preds = preds[preds.system.isin(COLOURS)].copy()
    preds["testset"] = preds.testset.replace({"mnli-fiction-full": "MNLI", "mnli-telephone-full": "MNLI"})
    curve = rb.coverage_curve(preds, np.round(np.arange(0.34, 1.0, 0.01), 2)).dropna(subset=["accuracy"])
    curve = curve[curve.coverage >= MIN_COVERAGE]
    fig, axes = plt.subplots(1, len(PANELS), figsize=(10, 4.4), sharey=True)
    for ax, (testset, name) in zip(axes, PANELS.items()):
        for system, colour in COLOURS.items():
            c = curve[(curve.system == system) & (curve.testset == testset)].sort_values("threshold")
            if c.empty:
                continue
            ax.plot(c.coverage, c.accuracy, color=colour, lw=2, label=LABELS.get(system, system))
            at = c[np.isclose(c.threshold.astype(float), THRESHOLD)]
            ax.plot(at.coverage, at.accuracy, "o", color=colour, ms=6)
        ax.set(title=name, xlabel="Coverage", xlim=(1.02, 0), ylim=(0.55, 1.0))
    axes[0].set_ylabel("accuracy on answered Pairs")
    axes[0].legend(frameon=False, fontsize=11, loc="lower left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return curve[np.isclose(curve.threshold.astype(float), THRESHOLD)]


def lora_curve(lora_root: Path = Path("prompting/lora"), preds_root: Path = Path("prompting/predictions/snli")):
    """Qwen r16 all-layer adapters: mean and std of accuracy over seeds x Samples, per training Pairs."""
    ad = read_adapters(lora_root)
    ad = ad[(ad.model == "qwen-0.5b-instruct") & (ad.r == 16) & (ad.targets == "all") & (ad.length == "e1.0")]
    runs = sorted(preds_root.glob("qwen-0.5b-instruct-lora-r16_a32_all_*_e1.0_seed*_score_seed0"))
    preds = pd.concat([rb.read_adapter_run(d, lora_root) for d in runs])
    rows = []
    for n, group in ad.groupby("n_train"):
        p = preds[preds.system.isin(group.system)]
        accs = (p.pred == p.label).groupby(p.replicate).mean()
        rows.append({"pairs": n, "mean": accs.mean(), "std": accs.std(ddof=1)})
    return pd.DataFrame(rows)


def p2_curve(root: Path = Path("results")) -> pd.DataFrame:
    """P2 GloVe GRU: mean and std of CV accuracy over folds x seeds, per training Pairs."""
    rows = []
    for n, suffix in P2_GRU.items():
        f = pd.read_csv(root / f"snli-glove-bowman-gru-{suffix}" / "folds.csv")
        acc = f.loc[f.metric == "accuracy", "value"]
        rows.append({"pairs": n, "mean": acc.mean(), "std": acc.std(ddof=1)})
    return pd.DataFrame(rows)


def learning_figure(out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Accuracy vs training Pairs (log scale), Qwen LoRA vs P2 GRU, ±1 std bands."""
    lora, p2 = lora_curve(), p2_curve()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for df, colour, label in [(lora, COLOURS["Qwen LoRA"], "Qwen LoRA r16 (held-out Samples)"),
                              (p2, COLOURS["P2 ensemble"], "P2 GloVe GRU (CV folds)")]:
        ax.fill_between(df.pairs, df["mean"] - df["std"], df["mean"] + df["std"], color=colour, alpha=.15, lw=0)
        ax.plot(df.pairs, df["mean"], "o-", color=colour, lw=2, label=label)
    ax.set_xscale("log")
    ticks = [1_000, 10_000, 100_000, 500_000]
    ax.set_xticks(ticks, [f"{t // 1000}k" for t in ticks])
    ax.minorticks_off()
    ax.set(xlabel="training Pairs", ylabel="accuracy", ylim=(0.55, 0.95))
    ax.legend(frameon=False, fontsize=11, loc="center left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return lora, p2


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", choices=["coverage", "learning"], default=None)
    a = ap.parse_args(argv)
    style()
    if a.only in (None, "learning"):
        lora, p2 = learning_figure(FIGS / "p3_learning_curve.png")
        print("LoRA\n", lora.round(3).to_string(index=False), "\nP2 GRU\n", p2.round(3).to_string(index=False))
    if a.only in (None, "coverage"):
        at = coverage_figure(FIGS / "p3_coverage.png")
        print(at[["system", "testset", "coverage", "accuracy"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
