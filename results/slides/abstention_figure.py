"""Slide 5 figure: accuracy vs Coverage under Abstention for prompted Qwen (Constrained decoder) on the Samples.

    PYTHONPATH=. uv run python results/slides/abstention_figure.py            # from the repo root
"""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dario import robustness as rb

RUN = "prompting/predictions/snli/qwen-0.5b-instruct_yesno_expert_k0_score_seed0"
OUT = "results/slides/figures/abstention_samples.png"
A, GREY = "#2b6cb0", "#a0aec0"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 13, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200})

preds = rb.read_llm_samples(RUN, "qwen")
curve = rb.coverage_curve(preds, np.round(np.arange(0.34, 0.94, 0.01), 2)).dropna(subset=["accuracy"])
fig, ax = plt.subplots(figsize=(6.4, 4))
ax.fill_between(curve.coverage, curve.accuracy - curve.accuracy_sd, curve.accuracy + curve.accuracy_sd,
                color=A, alpha=.15, lw=0)
ax.plot(curve.coverage, curve.accuracy, color=A, lw=2, label="Qwen-0.5B, Yes / Maybe / No, expert")
for t in (0.6, 0.8, 0.9):
    r = curve[np.isclose(curve.threshold.astype(float), t)].iloc[0]
    ax.plot(r.coverage, r.accuracy, "o", color=A)
    ax.annotate(f"threshold {t:.1f}", (r.coverage, r.accuracy), textcoords="offset points", xytext=(6, -14),
                fontsize=10, color=A)
ax.axhline(curve.accuracy.iloc[0], color=GREY, lw=1, ls="--", label="no Abstention")
ax.set(xlabel="Coverage (share of Pairs answered)", ylabel="accuracy on answered Pairs", xlim=(1.02, 0))
ax.legend(frameon=False, fontsize=11, loc="upper left")
fig.tight_layout(); fig.savefig(OUT); plt.close(fig)
print(OUT)
