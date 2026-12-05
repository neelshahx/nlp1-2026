"""Slide 3 tables (rank x training Pairs accuracy grid, cost table) and the Adapter loss figure."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from dario.robustness import ROPE, SAMPLES, AdapterConfig, read_adapter_run, read_llm_samples, rope_compare

MISSING = "[ ]"
SBU_PER_GPU_HOUR = 128  # one A100 slice on Snellius
RESOURCES = ["trainable_params", "total_params", "peak_gpu_mem_gb", "train_seconds"]


def short(x: float) -> str:
    """Accuracy-style number without the leading zero (.770)."""
    return f"{x:.3f}".replace("0.", ".", 1)


def show(template: str, *values: float) -> str:
    """``template`` filled with ``values``, or the placeholder when any is missing."""
    return MISSING if any(pd.isna(v) for v in values) else template.format(*values)


def accuracy(predictions: pd.DataFrame, system: str, testset: str = SAMPLES) -> str:
    """Mean ± std of a System's accuracy over its replicates (seeds x Samples), or a placeholder."""
    df = predictions[(predictions["system"] == system) & (predictions["testset"] == testset)]
    if df.empty:
        return MISSING
    accs = (df["pred"] == df["label"]).groupby(df["replicate"]).mean()
    return short(accs.mean()) if len(accs) < 2 else f"{short(accs.mean())} ± {short(accs.std(ddof=1))}"


def markdown(header: list[str], rows: list[list[str]]) -> str:
    """A markdown table."""
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(r) + " |" for r in lines)


def accuracy_grid(
    predictions: pd.DataFrame, adapters: pd.DataFrame, ranks=(4, 16, 64), pairs=(1000, 10000, 50000),
    testset: str = SAMPLES,
) -> str:
    """Rank x training Pairs grid of accuracy for ``adapters`` runs that differ only in rank and training Pairs."""
    def cell(r: int, n: int) -> str:
        systems = adapters.loc[(adapters["r"] == r) & (adapters["n_train"] == n), "system"].unique()
        if len(systems) > 1:
            raise ValueError(f"r={r}, n_train={n}: several Systems in one cell: {list(systems)}")
        return accuracy(predictions, systems[0], testset) if len(systems) else MISSING

    header = ["Rank r"] + [f"{n // 1000}k pairs" for n in pairs]
    return markdown(header, [[str(r)] + [cell(r, n) for n in pairs] for r in ranks])


def read_adapters(lora_root: Path | str) -> pd.DataFrame:
    """One row per Adapter run (``<lora_root>/<run>/meta.json``): System, config, seed and recorded resources."""
    rows = []
    for path in sorted(Path(lora_root).glob("*/meta.json")):
        meta = json.loads(path.read_text())
        config = AdapterConfig.from_settings(meta["settings"])
        rows.append({"system": config.system, **asdict(config), "seed": meta["settings"]["seed"], "run": meta["run"],
                     **{c: meta.get(c) for c in RESOURCES}})
    columns = ["system", *AdapterConfig.__dataclass_fields__, "seed", "run", *RESOURCES]
    return pd.DataFrame(rows, columns=columns).astype({c: float for c in RESOURCES})


def adapter_cost_row(runs: pd.DataFrame, predictions: pd.DataFrame, system: str) -> list[str]:
    """Trained params, peak GPU memory, train time and training SBU (means over seeds) and accuracy for one System."""
    m = runs[RESOURCES].mean()
    secs = m["train_seconds"]
    return [system,
            show("{:.2f}M ({:.2f}%)", m["trainable_params"] / 1e6, 100 * m["trainable_params"] / m["total_params"]),
            show("{:.1f} GB", m["peak_gpu_mem_gb"]), show("{:.1f} min", secs / 60),
            show("{:.1f}", secs / 3600 * SBU_PER_GPU_HOUR), accuracy(predictions, system)]


def cost_table(adapters: pd.DataFrame, predictions: pd.DataFrame, baselines: list[str]) -> str:
    """Per-System cost table for slide 3: prompted ``baselines`` first, then every Adapter System in ``adapters``."""
    header = ["System", "Trained params", "Peak GPU memory", "Train time", "training SBU", "Accuracy"]
    rows = [[s, "0", MISSING, "0", "0", accuracy(predictions, s)] for s in baselines]
    rows += [adapter_cost_row(runs, predictions, s) for s, runs in adapters.groupby("system", sort=True)]
    return markdown(header, rows)


def plot_losses(lora_root: Path | str, runs: list[str]) -> plt.Figure:
    """Training and held-out loss over steps from each run's ``log_history.json``."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for run in runs:
        log = pd.DataFrame(json.loads((Path(lora_root) / run / "log_history.json").read_text()))
        prefix = f"{run}: " if len(runs) > 1 else ""
        train = log.dropna(subset=["loss"]) if "loss" in log else log.iloc[:0]
        held = log.dropna(subset=["eval_loss"]).drop_duplicates("step", keep="last")
        (line,) = ax.plot(train["step"], train["loss"], marker="o", label=f"{prefix}train")
        ax.plot(held["step"], held["eval_loss"], marker="o", linestyle="--", color=line.get_color(),
                label=f"{prefix}held-out")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.legend()
    fig.tight_layout()
    return fig


def rope_table(predictions: pd.DataFrame, adapters: pd.DataFrame) -> str:
    """Slide 3's equivalence claims, each against Qwen r16 on all layers at the same Pairs, plus 10k vs 50k Pairs."""
    qwen = adapters[(adapters["model"] == "qwen-0.5b-instruct") & (adapters["length"] == "e1.0")]

    def system(r: int, n: int, targets: str = "all") -> str | None:
        hit = qwen[(qwen["r"] == r) & (qwen["n_train"] == n) & (qwen["targets"] == targets)]["system"]
        return hit.iloc[0] if len(hit) else None

    pairs = [(f"r{r} vs r16, {n // 1000}k", system(r, n), system(16, n)) for n in (1000, 10000, 50000) for r in (4, 64)]
    pairs += [("attention vs all, r16, 50k", system(16, 50000, "attn"), system(16, 50000)),
              ("50k vs 10k Pairs, r16", system(16, 50000), system(16, 10000))]
    rows = []
    for label, a, b in pairs:
        if a and b:
            # compare on the seeds both Systems have (replicate = 100 * seed + Sample)
            reps = [set(predictions.loc[predictions["system"] == s, "replicate"]) for s in (a, b)]
            shared = reps[0] & reps[1]
            seeds = len({r // 100 for r in shared})
            c = rope_compare(predictions[predictions["replicate"].isin(shared)], a, b, runs=seeds)
            rows.append([label, str(seeds), f"{c['diff'] * 100:+.1f}",
                         *(f"{c[k]:.2f}" for k in ("p_a_better", "p_rope", "p_b_better"))])
    return markdown(["Comparison (A vs B)", "Seeds", "A − B (points)", "P(A better)",
                     f"P(inside ±{ROPE * 100:g} pt)", "P(B better)"], rows)


def main(argv: list[str] | None = None) -> None:
    """Print slide 3's tables for every Adapter run found and save the loss figure."""
    ap = argparse.ArgumentParser(
        description="uv run python -m dario.lora_results [--baseline prompting/predictions/snli/<prompted run>] "
                    "[--loss_runs <run> ...]")
    ap.add_argument("--predictions", default="prompting/predictions/snli")
    ap.add_argument("--lora", default="prompting/lora")
    ap.add_argument("--baseline", nargs="*", default=[], help="prompted run directories (System = directory name)")
    ap.add_argument("--loss_runs", nargs="*", default=None, help="default: every seed-0 rank-16, 10k-Pair run")
    ap.add_argument("--figure", default="results/slides/figures/lora_loss.png")
    args = ap.parse_args(argv)

    frames = [read_llm_samples(d, Path(d).name) for d in args.baseline]
    frames += [read_adapter_run(d, args.lora) for d in sorted(Path(args.predictions).glob("*-lora-*"))]
    predictions = pd.concat(frames, ignore_index=True)
    adapters = read_adapters(args.lora)
    fixed = ["model", "targets", "alpha_per_r", "lr", "length"]
    for (model, targets, alpha_per_r, lr, length), group in adapters.assign(
            alpha_per_r=adapters["alpha"] / adapters["r"]).groupby(fixed):
        print(f"\n{model}, targets {targets}, alpha {alpha_per_r:g}r, lr {lr:g}, {length}, "
              "mean ± std over seeds x Samples\n")
        print(accuracy_grid(predictions, group))
    print(f"\nROPE ±{ROPE * 100:g} point, Bayesian correlated t-test over 2 seeds x 5 Samples (as in P1–P2)\n")
    print(rope_table(predictions, adapters))
    print("\nCost per training run (means over seeds)\n")
    print(cost_table(adapters, predictions, [Path(d).name for d in args.baseline]))

    anchor = adapters[(adapters["r"] == 16) & (adapters["targets"] == "all") & (adapters["n_train"] == 10000)
                      & (adapters["seed"] == 0)]
    runs = args.loss_runs if args.loss_runs is not None else list(anchor["run"])
    if runs:
        Path(args.figure).parent.mkdir(parents=True, exist_ok=True)
        plot_losses(args.lora, runs).savefig(args.figure, dpi=150, bbox_inches="tight")
        print(f"\nloss figure: {args.figure}")


if __name__ == "__main__":
    main()
