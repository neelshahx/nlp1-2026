"""Slides 4–6 tables: every System on Dario's Test sets, with bootstrap intervals, drops and paired comparisons."""

import argparse
from pathlib import Path

import pandas as pd

from dario import robustness as rb

SETS = Path("dario/robustness_sets")
PREDS = Path("dario/predictions")
LORA = Path("prompting/lora")
TESTSETS = ["snli-dev", "mnli-fiction", "mnli-telephone", "sick", "snli-tautology", "snli-paraphrase"]
PROMPTED = {
    "Qwen prompt": "qwen-0.5b-instruct_yesno_expert_k0_greedy_seed0",
    "Qwen prompt, Top Label": "qwen-0.5b-instruct_yesno_expert_k0_score_seed0",
    "Llama prompt": "llama-1b-instruct_yesno_expert_k0_greedy_seed0",
    "Llama prompt, Top Label": "llama-1b-instruct_yesno_expert_k0_score_seed0",
}
ADAPTERS = {
    "Qwen LoRA": "qwen-0.5b-instruct-lora-r16_a32_all_n50000_lr0.0002_e1.0_seed*_yesno_expert_k0_score_seed0",
    "Llama LoRA": "llama-1b-instruct-lora-r16_a32_all_n50000_lr0.0002_e1.0_seed*_yesno_expert_k0_score_seed0",
}
P2 = {"P2 BERT (matching)": "bert-match", "P2 GloVe GRU": "glove-gru", "P2 GloVe max-pool": "glove-max"}
P2_ENSEMBLE = "P2 ensemble"  # mean probability over the three P2 models × their seeds (.814 on SNLI test)


def load_testsets(names) -> dict[str, pd.DataFrame]:
    """Test sets that exist on disk, by name."""
    return {n: pd.read_csv(SETS / f"{n}.csv") for n in names if (SETS / f"{n}.csv").exists()}


def collect(testsets: dict[str, pd.DataFrame], root: Path = Path(".")) -> pd.DataFrame:
    """One long predictions table for every System found on every Test set; missing runs are skipped."""
    from dario.predict_p2_ood import SYSTEMS

    frames = []
    for name, ts in testsets.items():
        members = []
        for system, run in PROMPTED.items():
            if (PREDS / name / run).exists():
                frames.append(rb.read_llm_run(PREDS / name / run, ts, system))
        for system, pattern in ADAPTERS.items():
            for run in sorted((PREDS / name).glob(pattern)):
                frames.append(rb.read_adapter_run(run, LORA, ts).assign(system=system))
        for system, key in P2.items():
            split = "dev" if name.startswith("snli-dev") else name  # P2 already scored all of SNLI dev
            try:
                members.append(rb.read_p2_final(root, SYSTEMS[key], split, ts, system))
            except (FileNotFoundError, ValueError):
                pass
        frames += members
        if len(members) == len(P2):
            frames.append(p2_ensemble(pd.concat(members)))
    return pd.concat(frames, ignore_index=True)


def p2_ensemble(members: pd.DataFrame) -> pd.DataFrame:
    """Average the Label probabilities of every P2 model and seed per Pair (one replicate), like the P2 ensemble."""
    probs = members.groupby("id")[rb.PROB_COLUMNS].mean()
    out = members.drop_duplicates("id").drop(columns=rb.PROB_COLUMNS).set_index("id").join(probs).reset_index()
    out["pred"] = out[rb.PROB_COLUMNS].to_numpy().argmax(axis=1)
    return out.assign(system=P2_ENSEMBLE, replicate=0)[members.columns]


def fmt(x: float) -> str:
    """Accuracy as .770 (no leading zero)."""
    return f"{x:.3f}".replace("0.", ".", 1)


def table(summary: pd.DataFrame, testsets, reference: str = rb.REFERENCE) -> str:
    """Markdown: accuracy [95% interval] per System and Test set, drops from snli-dev in brackets after."""
    lines = ["| System | " + " | ".join(testsets) + " |", "|---|" + "---|" * len(testsets)]
    for system, df in summary.groupby("system", sort=False):
        df = df.set_index("testset")
        cells = []
        for t in testsets:
            if t not in df.index:
                cells.append("[ ]")
                continue
            r = df.loc[t]
            cell = f"{fmt(r.accuracy)} [{fmt(r.acc_low)}, {fmt(r.acc_high)}]"
            if t != reference and pd.notna(r.get("drop")):
                cell += f" ({fmt(-r['drop'])})"
            cells.append(cell)
        lines.append(f"| {system} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--testsets", nargs="+", default=TESTSETS)
    ap.add_argument("--full", action="store_true", help="the -full Test sets (all of SNLI dev, whole MNLI genres)")
    ap.add_argument("--compare", nargs=2, action="append", default=[], metavar=("A", "B"),
                    help="paired drop comparison: is A more robust than B (repeatable)")
    a = ap.parse_args(argv)
    suffix = "-full" if a.full else ""
    reference = rb.REFERENCE + suffix
    # with --full, a Test set without a -full version (SICK) is used as is
    testsets = load_testsets([t + suffix if (SETS / f"{t}{suffix}.csv").exists() else t for t in a.testsets])
    preds = collect(testsets)
    order = [s for s in [*PROMPTED, *ADAPTERS, *P2, P2_ENSEMBLE] if s in set(preds.system)]
    summary = rb.summarise(preds, reference).set_index("system").loc[order].reset_index()
    print(table(summary, list(testsets), reference))
    print("\nreplicates per System:", preds.groupby("system").replicate.nunique().loc[order].to_dict())
    for x, y in a.compare:
        for t in testsets:
            if t != reference:
                c = rb.compare_drops(preds, x, y, t, reference)
                print(f"{x} vs {y}, {t}: drop({y}) − drop({x}) = {c['gap']:+.3f} [{c['low']:+.3f}, {c['high']:+.3f}], "
                      f"P(not more robust) = {c['p_not_more_robust']:.3f}; ROPE ±{rb.ROPE * 100:g} pt: "
                      f"{c['p_a_more_robust']:.2f} / {c['p_rope']:.2f} / {c['p_b_more_robust']:.2f}")

    para = SETS / f"snli-paraphrase{suffix}.csv"
    if f"snli-paraphrase{suffix}" in testsets and para.exists():
        print("\nParaphrase consistency (same prediction on Paraphrase and original):")
        print(rb.consistency(preds, pd.read_csv(para), f"snli-paraphrase{suffix}", reference)
              .set_index("system").loc[order].round(3).to_string())


if __name__ == "__main__":
    main()
