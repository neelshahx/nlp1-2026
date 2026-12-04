"""Slide 5 figure: accuracy vs Coverage under Abstention for prompted Qwen (Constrained decoder) on the Samples."""

import argparse

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dario import robustness as rb

RUN = "prompting/predictions/snli/qwen-0.5b-instruct_yesno_expert_k0_score_seed0"
OUT = "results/slides/figures/abstention_samples.png"
BLUE, GREY = "#2b6cb0", "#a0aec0"
MARKED = (0.6, 0.8, 0.9)


def plot(preds, out: str) -> None:
    """Save the accuracy-vs-Coverage curve with the no-Abstention point and marked thresholds."""
    plt.rcParams.update({"font.family": "Helvetica", "font.size": 13, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 200})
    curve = rb.coverage_curve(preds, np.round(np.arange(0.34, 0.94, 0.01), 2)).dropna(subset=["accuracy"])
    off = rb.selective_summary(preds).iloc[0]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.fill_between(curve.coverage, curve.accuracy - curve.accuracy_sd, curve.accuracy + curve.accuracy_sd,
                    color=BLUE, alpha=.15, lw=0)
    ax.plot(curve.coverage, curve.accuracy, color=BLUE, lw=2, label="Qwen-0.5B, Yes / Maybe / No, expert")
    for t in MARKED:
        r = curve[np.isclose(curve.threshold.astype(float), t)]
        if r.empty:
            continue
        r = r.iloc[0]
        ax.plot(r.coverage, r.accuracy, "o", color=BLUE)
        ax.annotate(f"threshold {t:.1f}", (r.coverage, r.accuracy), textcoords="offset points", xytext=(6, -14),
                    fontsize=10, color=BLUE)
    ax.axhline(off.accuracy, color=GREY, lw=1, ls="--", label="no Abstention")
    ax.plot(off.coverage, off.accuracy, "o", color=GREY)
    ax.set(xlabel="Coverage (share of Pairs answered)", ylabel="accuracy on answered Pairs", xlim=(1.02, 0))
    ax.legend(frameon=False, fontsize=11, loc="upper left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """Print the selective summary (Abstention off unless ``--abstain``) and save the figure."""
    ap = argparse.ArgumentParser(description="PYTHONPATH=. uv run python results/slides/abstention_figure.py "
                                             "[--abstain THRESHOLD]  # from the repo root")
    ap.add_argument("--run", default=RUN, help="Constrained-decoder run on the Samples")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--abstain", type=float, default=None, metavar="THRESHOLD",
                    help="abstain below this renormalised top Label probability (default: off)")
    args = ap.parse_args(argv)

    preds = rb.read_llm_samples(args.run, "qwen")
    for r in rb.selective_summary(preds, args.abstain).itertuples():
        print(f"{r.system} {r.testset} threshold={r.threshold}: coverage={r.coverage:.3f} accuracy={r.accuracy:.3f}")
    plot(preds, args.out)
    print(args.out)


if __name__ == "__main__":
    main()
