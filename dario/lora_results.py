"""Slide 3 tables (rank x training Pairs accuracy grid, cost table) and the Adapter loss figure.

    uv run python -m dario.lora_results [--baseline prompting/predictions/snli/<prompted run>] [--loss_runs <run> ...]
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from dario.robustness import SAMPLES, adapter_system, read_adapter_run, read_llm_samples

MISSING = "[ ]"
SBU_PER_GPU_HOUR = 128  # one A100 slice on Snellius


def num(x: float) -> str:
    """Accuracy-style number without the leading zero (.770)."""
    return f"{x:.3f}".replace("0.", ".", 1)


def accuracy(predictions: pd.DataFrame, system: str, testset: str = SAMPLES) -> str:
    """Mean ± std of a System's accuracy over its replicates (seeds x Samples), or a placeholder."""
    df = predictions[(predictions["system"] == system) & (predictions["testset"] == testset)]
    if df.empty:
        return MISSING
    accs = (df["pred"] == df["label"]).groupby(df["replicate"]).mean()
    return num(accs.mean()) if len(accs) < 2 else f"{num(accs.mean())} ± {num(accs.std(ddof=1))}"


def markdown(header: list[str], rows: list[list[str]]) -> str:
    """A markdown table."""
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(r) + " |" for r in lines)


def accuracy_grid(
    predictions: pd.DataFrame, model: str, targets: str = "all", ranks=(4, 16, 64), pairs=(1000, 10000, 50000),
    testset: str = SAMPLES,
) -> str:
    """Rank x training Pairs grid of Adapter accuracy, as on slide 3."""
    header = ["Rank r"] + [f"{n // 1000}k pairs" for n in pairs]
    rows = [[str(r)] + [accuracy(predictions, adapter_system({"model_name": model, "r": r, "targets": targets,
                                                               "n_train": n}), testset) for n in pairs]
            for r in ranks]
    return markdown(header, rows)


def read_adapters(lora_root: Path | str) -> pd.DataFrame:
    """One row per Adapter run (``<lora_root>/<run>/meta.json``): System, seed and recorded resources."""
    rows = []
    for path in sorted(Path(lora_root).glob("*/meta.json")):
        meta = json.loads(path.read_text())
        rows.append({"system": adapter_system(meta["settings"]), "seed": meta["settings"]["seed"], "run": meta["run"],
                     "trainable_params": meta.get("trainable_params"), "total_params": meta.get("total_params"),
                     "peak_gpu_mem_gb": meta.get("peak_gpu_mem_gb"), "train_seconds": meta.get("train_seconds")})
    columns = ["system", "seed", "run", "trainable_params", "total_params", "peak_gpu_mem_gb", "train_seconds"]
    return pd.DataFrame(rows, columns=columns).astype({c: float for c in columns[3:]})


def cost_row(adapters: pd.DataFrame, predictions: pd.DataFrame, system: str) -> list[str]:
    """Trained params, peak GPU memory, train time and SBU (means over seeds) and accuracy for one System."""
    acc = accuracy(predictions, system)
    if "-lora-" not in system:
        return [system, "0", MISSING, "0", "0", acc]
    runs = adapters[adapters["system"] == system]
    m = runs.mean(numeric_only=True)
    params = (f"{m['trainable_params'] / 1e6:.2f}M ({100 * m['trainable_params'] / m['total_params']:.2f}%)"
              if pd.notna(m.get("trainable_params")) else MISSING)
    mem = f"{m['peak_gpu_mem_gb']:.1f} GB" if pd.notna(m.get("peak_gpu_mem_gb")) else MISSING
    secs = m.get("train_seconds")
    time = f"{secs / 60:.0f} min" if pd.notna(secs) else MISSING
    sbu = f"{secs / 3600 * SBU_PER_GPU_HOUR:.1f}" if pd.notna(secs) else MISSING
    return [system, params, mem, time, sbu, acc]


def cost_table(adapters: pd.DataFrame, predictions: pd.DataFrame, systems: list[str]) -> str:
    """Per-System cost table for slide 3; SBU = training hours x 128, per training run."""
    header = ["System", "Trained params", "Peak GPU memory", "Train time", "SBU", "Accuracy"]
    return markdown(header, [cost_row(adapters, predictions, s) for s in systems])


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


def main(argv: list[str] | None = None) -> None:
    """Print slide 3's tables for every Adapter run found and save the loss figure."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default="prompting/predictions/snli")
    ap.add_argument("--lora", default="prompting/lora")
    ap.add_argument("--baseline", nargs="*", default=[], help="prompted run directories (System = directory name)")
    ap.add_argument("--loss_runs", nargs="*", default=None, help="default: every seed-0 rank-16, 10k-Pair run")
    ap.add_argument("--figure", default="results/slides/figures/lora_loss.png")
    a = ap.parse_args(argv)

    frames = [read_llm_samples(d, Path(d).name) for d in a.baseline]
    frames += [read_adapter_run(d, a.lora) for d in sorted(Path(a.predictions).glob("*-lora-*"))]
    predictions = pd.concat(frames, ignore_index=True)
    adapters = read_adapters(a.lora)
    models = sorted({s.split("-lora-")[0] for s in adapters["system"]})
    for model in models:
        print(f"\n{model}, all linear layers, mean ± std over seeds x Samples\n")
        print(accuracy_grid(predictions, model))
    systems = [Path(d).name for d in a.baseline] + sorted(adapters["system"].unique())
    print("\nCost per training run (means over seeds)\n")
    print(cost_table(adapters, predictions, systems))

    anchor = adapters[adapters["system"].str.endswith("-lora-r16-all-n10000") & (adapters["seed"] == 0)]
    runs = a.loss_runs if a.loss_runs is not None else list(anchor["run"])
    if runs:
        Path(a.figure).parent.mkdir(parents=True, exist_ok=True)
        plot_losses(a.lora, runs).savefig(a.figure, dpi=150, bbox_inches="tight")
        print(f"\nloss figure: {a.figure}")


if __name__ == "__main__":
    main()
