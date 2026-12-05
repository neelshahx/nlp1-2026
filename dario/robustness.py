"""Robustness benchmark for project 3, point 4 (core, plus thin readers for the two prediction formats).

The idea: every system (P2 neural models, prompted Qwen, later the LoRA model) is scored on the *same* items of
several test sets, so differences between systems are not differences between exams. Everything funnels into one
long table, ``PREDICTION_COLUMNS``: one row per (system, replicate, test set, item). Metrics, bootstrap intervals and
drops are all computed from that table, so a new system or test set is just more rows.

Test sets (``TESTSET_COLUMNS``): ``snli-dev`` (in-domain reference, never trained on by any P2 model), ``mnli-<genre>``
(domain shift), and subsets/variants derived from them (``snli-hard``, paraphrases with a ``source_id``).
"""

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset as hf_load

from nli.data import COLUMNS, LABELS, load_snli
from nli.store import PROB_COLUMNS, read_final_predictions

TESTSET_COLUMNS = ["id", "premise", "hypothesis", "label", "testset"]
PREDICTION_COLUMNS = ["system", "replicate", "testset", "id", "label", "pred"]
REFERENCE = "snli-dev"
SAMPLES = "samples"  # the 5 SNLI-train Samples prompts and Adapters are scored on, pooled as one Test set
ROPE = 0.01  # region of practical equivalence: 1 accuracy point, as in P1
INVALID = -1  # an LLM answer that could not be parsed into a label; counts as wrong


# --- building test sets -------------------------------------------------------------------------------------------


def balanced_sample(frame: pd.DataFrame, per_class: int | None, seed: int = 0) -> pd.DataFrame:
    """``per_class`` random rows of every label, after dropping duplicate (premise, hypothesis) pairs.

    ``per_class=None`` keeps every unique pair (the "-full" Test sets; classes then only roughly balanced).

    Balanced so accuracy is not dominated by one class and chance is exactly 1/3. Duplicates are dropped because the
    LLM output carries no item id: its predictions are matched back to items by their text, which must be unique.
    """
    unique = frame.drop_duplicates(["premise", "hypothesis"], keep=False)
    if per_class is None:
        return unique.sample(frac=1, random_state=seed).reset_index(drop=True)
    parts = [group.sample(per_class, random_state=seed) for _, group in unique.groupby("label")]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)  # shuffle classes together


def snli_dev_set(per_class: int | None = 200, seed: int = 0, name: str = REFERENCE) -> pd.DataFrame:
    """In-domain reference: a balanced sample of SNLI dev (no P2 model trained on dev; ids match their predictions)."""
    out = balanced_sample(load_snli()["dev"], per_class, seed)
    return out.assign(testset=name)[TESTSET_COLUMNS]


def mnli_sets(
    genres: tuple[str, ...] = ("fiction", "telephone"), per_class: int | None = 200, seed: int = 0, suffix: str = "",
) -> pd.DataFrame:
    """Domain shift: a balanced sample per MNLI genre, each its own test set ``mnli-<genre>``.

    Taken from MNLI dev-matched, which holds fiction and telephone; no system here was trained on MNLI, so "matched"
    only matters to MNLI-trained models. Downloads only that file (not MNLI's 393k training pairs); ids are the same
    ``mnli-dev-<row>`` as ``nli.data.load_mnli()["dev"]``.
    """
    files = {"dev": "data/validation_matched-00000-of-00001.parquet"}
    dev = hf_load("nyu-mll/multi_nli", data_files=files, split="dev").to_pandas()
    dev.insert(0, "id", [f"mnli-dev-{i}" for i in range(len(dev))])
    dev = dev[dev["label"].ge(0)][COLUMNS + ["genre"]]
    parts = [
        balanced_sample(dev[dev["genre"] == g], per_class, seed).assign(testset=f"mnli-{g}{suffix}") for g in genres
    ]
    return pd.concat(parts, ignore_index=True)[TESTSET_COLUMNS]


def hard_ids(hyp_only: pd.DataFrame) -> set[str]:
    """Ids the hypothesis-only model gets wrong: items where SNLI's annotation shortcuts do not give the answer away.

    ``hyp_only`` is the long prediction table of that one model; its replicates are pooled by averaging correctness,
    and an item is hard when the model is right on fewer than half of them (Gururangan et al. 2018 do the same with a
    single fastText classifier).
    """
    correct = (hyp_only["pred"] == hyp_only["label"]).groupby(hyp_only["id"]).mean()
    return set(correct.index[correct < 0.5])


def subset(predictions: pd.DataFrame, source: str, name: str, ids: set[str]) -> pd.DataFrame:
    """Rows of test set ``source`` whose id is in ``ids``, relabelled as test set ``name`` (to append to the table)."""
    rows = predictions[(predictions["testset"] == source) & predictions["id"].isin(ids)]
    return rows.assign(testset=name)


def sick_set(per_class: int = 200, seed: int = 0) -> pd.DataFrame:
    """Same genre, different corpus: a balanced sample of SICK test (Marelli et al., 2014), Test set ``sick``.

    SICK sentences come from image (Flickr8k) and video captions, like SNLI's, but were rewritten and labelled by
    different annotators; comparing its drop with MNLI's separates a corpus change from a genre change. Labels use
    SNLI's order (0 entailment, 1 neutral, 2 contradiction). Read from a CSV mirror of the official test split
    (4,906 pairs), since the official loader is a script that current ``datasets`` no longer runs.
    """
    test = hf_load("yangwang825/sick", data_files={"test": "test.csv"}, split="test").to_pandas()
    test = test.rename(columns={"text1": "premise", "text2": "hypothesis"})
    test.insert(0, "id", [f"sick-test-{i}" for i in range(len(test))])
    return balanced_sample(test, per_class, seed).assign(testset="sick")[TESTSET_COLUMNS]


def to_prompting_pickle(testset: pd.DataFrame, path: Path | str) -> None:
    """Write a test set in the course format ``generate_nli.py`` reads, as a single fold 0.

    ``[{0: {"training": [], "validation": [((premise, hypothesis), label), ...]}}]``. The training pool is empty: the
    robustness runs are 0-shot, and an empty pool makes a few-shot run fail loudly instead of silently borrowing demos.
    """
    pairs = [((p, h), int(y)) for p, h, y in testset[["premise", "hypothesis", "label"]].itertuples(index=False)]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump([{0: {"training": [], "validation": pairs}}], f)


# --- reading predictions into the long table ---------------------------------------------------------------------


def read_runs(run_dir: Path | str, rows) -> pd.DataFrame:
    """Every ``fold-k.json`` in ``run_dir`` as long rows; ``rows(path, k, records)`` adds system, test set and id."""
    frames = []
    for path in sorted(Path(run_dir).glob("fold-*.json")):
        sample = int(path.stem.split("-")[1])
        df = rows(path, sample, pd.DataFrame(json.loads(path.read_text())["records"]))
        if df["label_probs"].notna().all():
            df[PROB_COLUMNS] = pd.DataFrame(df["label_probs"].tolist(), index=df.index)
        frames.append(df.assign(replicate=sample))
    if not frames:
        raise FileNotFoundError(f"no fold-*.json in {run_dir}")
    out = pd.concat(frames, ignore_index=True)
    return out[PREDICTION_COLUMNS + [c for c in PROB_COLUMNS if c in out]]


def read_llm_run(run_dir: Path | str, testset: pd.DataFrame, system: str) -> pd.DataFrame:
    """One ``generate_nli.py`` run (its ``fold-*.json`` files) as long rows, matched to ``testset`` by text.

    Each fold file is a replicate. Probabilities (``label_probs``, only in ``--decoding score`` runs) are kept as
    ``PROB_COLUMNS`` for confidence analyses; unparseable answers stay as ``INVALID`` and count as errors.
    """
    key = testset.set_index(["premise", "hypothesis"])[["id", "testset"]]

    def rows(path: Path, sample: int, records: pd.DataFrame) -> pd.DataFrame:
        df = records.join(key, on=["premise", "hypothesis"], how="inner")
        if len(df) != len(records):
            raise ValueError(f"{path}: {len(records) - len(df)} records do not match the test set by text")
        return df.assign(system=system)

    return read_runs(run_dir, rows)


def read_llm_samples(run_dir: Path | str, system: str, testset: str = SAMPLES) -> pd.DataFrame:
    """A prompting run on the Samples (``fold-k.json`` = Sample k) as long rows; Pair ids are Sample and position."""
    return read_runs(run_dir, lambda path, sample, records: records.assign(
        system=system, testset=testset, id=[f"s{sample}-{i}" for i in range(len(records))]))


@dataclass(frozen=True)
class AdapterConfig:
    """Everything in a ``finetune_nli.py`` run name except the seed: one System per distinct config."""

    model: str
    r: int
    alpha: int
    targets: str
    n_train: int
    lr: float
    length: str

    @classmethod
    def from_settings(cls, settings: dict) -> "AdapterConfig":
        """The config of a ``finetune_nli.py`` run from its saved settings."""
        steps = settings["max_steps"]
        return cls(model=settings["model_name"], r=settings["r"], alpha=settings["lora_alpha"] or 2 * settings["r"],
                   targets=settings["targets"], n_train=settings["n_train"], lr=settings["lr"],
                   length=f"steps{steps}" if steps > 0 else f"e{settings['epochs']}")

    @property
    def system(self) -> str:
        """Readable System name."""
        return (f"{self.model}-lora-r{self.r}-a{self.alpha}-{self.targets}-n{self.n_train}-lr{self.lr:g}"
                f"-{self.length}")


def read_adapter_run(run_dir: Path | str, lora_root: Path | str, testset: pd.DataFrame | None = None) -> pd.DataFrame:
    """An Adapter run as long rows (on the Samples unless ``testset`` given); replicate = 100 * seed + Sample."""
    first = json.loads(next(Path(run_dir).glob("fold-*.json")).read_text())["settings"]
    meta = json.loads((Path(lora_root) / Path(first["adapter_path"]).parent.name / "meta.json").read_text())
    system = AdapterConfig.from_settings(meta["settings"]).system
    out = read_llm_samples(run_dir, system) if testset is None else read_llm_run(run_dir, testset, system)
    return out.assign(replicate=100 * meta["settings"]["seed"] + out["replicate"])


def read_p2_final(root: Path | str, eid: str, split: str, testset: pd.DataFrame, system: str) -> pd.DataFrame:
    """A P2 model's final (full-train refit) predictions on ``split`` as long rows, one replicate per model seed.

    ``split`` is the file name: ``dev`` for SNLI dev (already stored by ``run_final``), or a test set name for files
    written by ``experiment.predict_final``. Only the items of ``testset`` are kept.
    """
    config = json.loads((Path(root) / "results" / eid / "final" / "config.json").read_text())
    frames = []
    for seed in config["model_seeds"]:
        df = read_final_predictions(Path(root), eid, seed, split)
        df = df.merge(testset[["id", "testset"]], on="id", how="inner")
        df["pred"] = df[PROB_COLUMNS].to_numpy().argmax(axis=1)
        frames.append(df.assign(system=system, replicate=seed))
    out = pd.concat(frames, ignore_index=True)
    missing = set(testset["id"]) - set(out["id"])
    if missing:
        raise ValueError(f"{eid}/{split}: {len(missing)} test-set items have no prediction")
    return out[PREDICTION_COLUMNS + PROB_COLUMNS]


# --- metrics --------------------------------------------------------------------------------------------------------


def macro_f1(label: np.ndarray, pred: np.ndarray) -> float:
    """Unweighted mean of per-class F1 over the three gold classes (an INVALID prediction is a miss for its item)."""
    f1s = []
    for c in range(len(LABELS)):
        tp = np.sum((pred == c) & (label == c))
        fp = np.sum((pred == c) & (label != c))
        fn = np.sum((pred != c) & (label == c))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(f1s))


def correctness(predictions: pd.DataFrame) -> pd.DataFrame:
    """Per (test set, item) and system: the share of that system's replicates that got the item right.

    This is what the bootstrap resamples. Averaging replicates first means seed noise is folded into each item's
    score instead of being counted as extra items.
    """
    right = (predictions["pred"] == predictions["label"]).astype(float)
    table = right.groupby([predictions["testset"], predictions["id"], predictions["system"]]).mean()
    return table.unstack("system")


def bootstrap(predictions: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict[str, pd.DataFrame]:
    """Bootstrap accuracy: per test set, ``n_boot`` resamples of its items (with replacement), the same for all systems.

    Returns test set -> frame (n_boot rows x one column per system). Sharing each resample across systems makes the
    comparison *paired*: a difference between two systems is computed on identical items in every draw. Test sets are
    resampled independently of each other, since their items are different.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for testset, table in correctness(predictions).groupby(level="testset"):
        table = table.dropna(axis=1, how="all")
        if table.isna().any().any():
            raise ValueError(f"{testset}: not every system has predictions for every item")
        values = table.to_numpy()
        idx = rng.integers(0, len(values), size=(n_boot, len(values)))
        out[str(testset)] = pd.DataFrame(values[idx].mean(axis=1), columns=table.columns)
    return out


def summarise(
    predictions: pd.DataFrame, reference: str = REFERENCE, n_boot: int = 2000, seed: int = 0, level: float = 0.95
) -> pd.DataFrame:
    """One row per (system, test set): accuracy with a bootstrap interval, macro-F1, and the drop from ``reference``.

    ``accuracy`` is the mean over replicates; ``replicate_sd`` the spread between replicates (seeds or folds), a
    different source of uncertainty than the item bootstrap. ``drop`` = reference accuracy - this accuracy (positive
    is worse); ``retained`` = this / reference. The drop interval combines both test sets' item uncertainty.
    """
    boots = bootstrap(predictions, n_boot, seed)
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    rows = []
    for (system, testset), df in predictions.groupby(["system", "testset"]):
        per_rep = df.groupby("replicate")
        accs = per_rep.apply(lambda d: np.mean(d["pred"] == d["label"]))
        f1s = per_rep.apply(lambda d: macro_f1(d["label"].to_numpy(), d["pred"].to_numpy()))
        b = boots[testset][system]
        row = {
            "system": system,
            "testset": testset,
            "n": df["id"].nunique(),
            "replicates": len(accs),
            "accuracy": accs.mean(),
            "acc_low": b.quantile(lo),
            "acc_high": b.quantile(hi),
            "replicate_sd": accs.std(ddof=1) if len(accs) > 1 else np.nan,
            "macro_f1": f1s.mean(),
            "invalid_rate": np.mean(df["pred"] == INVALID),
        }
        if testset != reference and reference in boots and system in boots[reference]:
            drop = boots[reference][system].to_numpy() - b.to_numpy()
            ref_acc = predictions.query("system == @system and testset == @reference")
            ref_acc = np.mean(ref_acc["pred"] == ref_acc["label"])
            row |= {
                "drop": ref_acc - row["accuracy"],
                "drop_low": np.quantile(drop, lo),
                "drop_high": np.quantile(drop, hi),
                "retained": row["accuracy"] / ref_acc,
            }
        rows.append(row)
    return pd.DataFrame(rows)


def compare_drops(
    predictions: pd.DataFrame, a: str, b: str, testset: str, reference: str = REFERENCE, n_boot: int = 2000,
    seed: int = 0, level: float = 0.95, rope: float = ROPE,
) -> dict[str, float]:
    """Is system ``a``'s drop from ``reference`` to ``testset`` smaller than ``b``'s? Paired bootstrap of the gap.

    Returns ``gap = drop_b - drop_a`` (positive: ``a`` is more robust), its interval, the share of draws where
    the gap is <= 0 (a one-sided bootstrap p-value: how often ``a`` is *not* more robust), and the shares of draws
    above, inside and below the ROPE ``[-rope, rope]`` (``p_a_more_robust`` / ``p_rope`` / ``p_b_more_robust``).
    """
    boots = bootstrap(predictions[predictions["system"].isin([a, b])], n_boot, seed)
    drop = boots[reference] - boots[testset]
    gap = (drop[b] - drop[a]).to_numpy()
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return {"gap": float(np.mean(gap)), "low": float(np.quantile(gap, lo)), "high": float(np.quantile(gap, hi)),
            "p_not_more_robust": float(np.mean(gap <= 0)), "p_a_more_robust": float(np.mean(gap > rope)),
            "p_rope": float(np.mean(np.abs(gap) <= rope)), "p_b_more_robust": float(np.mean(gap < -rope))}


def rope_compare(
    predictions: pd.DataFrame, a: str, b: str, testset: str = SAMPLES, rope: float = ROPE, runs: int = 2,
) -> dict[str, float]:
    """Bayesian correlated t-test (``baycomp``, as in P1–P2) on per-replicate accuracies of ``a`` and ``b``.

    Replicates are paired by id (for Adapters ``100 * seed + Sample``, so sorted order is (seed, Sample), the layout
    ``baycomp`` expects with ``runs`` = seeds). Returns the mean difference ``a - b`` and the posterior probabilities
    that ``a`` is better by more than ``rope``, that the difference is inside the ROPE, and that ``b`` is better.
    """
    import baycomp

    df = predictions[(predictions["testset"] == testset) & predictions["system"].isin([a, b])]
    acc = (df["pred"] == df["label"]).groupby([df["system"], df["replicate"]]).mean().unstack("system")
    if acc[[a, b]].isna().any().any():
        raise ValueError(f"{a} and {b} need the same replicates on {testset}")
    x, y = acc[a].to_numpy(), acc[b].to_numpy()
    p_a, p_rope, p_b = baycomp.two_on_single(x, y, rope=rope, runs=runs)
    return {"diff": float(np.mean(x - y)), "p_a_better": float(p_a), "p_rope": float(p_rope), "p_b_better": float(p_b)}


def consistency(predictions: pd.DataFrame, paraphrases: pd.DataFrame, testset: str, source: str) -> pd.DataFrame:
    """Per system: how often the prediction on a paraphrase equals the prediction on its original item.

    ``paraphrases`` maps a paraphrase ``id`` to its ``source_id``. Matched within replicate (same seed/fold), then
    averaged. Report it next to accuracy: a model that is consistently wrong is 100% consistent.
    """
    para = predictions[predictions["testset"] == testset].merge(paraphrases[["id", "source_id"]], on="id")
    orig = predictions[predictions["testset"] == source][["system", "replicate", "id", "pred"]]
    both = para.merge(orig, left_on=["system", "replicate", "source_id"], right_on=["system", "replicate", "id"],
                      suffixes=("", "_orig"))
    same = (both["pred"] == both["pred_orig"]).groupby([both["system"], both["replicate"]]).mean()
    return same.groupby(level="system").agg(["mean", "std", "size"]).rename(
        columns={"mean": "consistency", "std": "replicate_sd", "size": "replicates"}
    ).reset_index()


# --- abstention -----------------------------------------------------------------------------------------------------


def supports_abstention(df: pd.DataFrame) -> bool:
    """True when every row carries Label probabilities (Constrained-decoder runs, P2 classifiers)."""
    return all(c in df for c in PROB_COLUMNS) and bool(df[PROB_COLUMNS].notna().all().all())


def selective_summary(predictions: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
    """Per (System, Test set): Coverage and accuracy on Pairs whose top renormalised Label probability >= threshold."""
    rows = []
    for (system, testset), df in predictions.groupby(["system", "testset"]):
        supported = supports_abstention(df)
        covs, accs = [], []
        if threshold is None or supported:
            for _, rep in df.groupby("replicate"):
                answered = np.ones(len(rep), dtype=bool)
                if threshold is not None:
                    probs = rep[PROB_COLUMNS].to_numpy()
                    answered = (probs / probs.sum(axis=1, keepdims=True)).max(axis=1) >= threshold
                right = (rep["pred"] == rep["label"]).to_numpy()
                covs.append(answered.mean())
                accs.append(right[answered].mean() if answered.any() else np.nan)
        accs = np.array(accs, dtype=float)
        rows.append({
            "system": system, "testset": testset, "threshold": threshold, "supports_abstention": supported,
            "coverage": np.mean(covs) if covs else np.nan,
            "accuracy": np.nanmean(accs) if np.isfinite(accs).any() else np.nan,
            "accuracy_sd": np.nanstd(accs, ddof=1) if np.isfinite(accs).sum() > 1 else np.nan,
        })
    return pd.DataFrame(rows)


def coverage_curve(predictions: pd.DataFrame, thresholds) -> pd.DataFrame:
    """``selective_summary`` at every threshold, stacked: the accuracy-vs-Coverage curve per System and Test set."""
    return pd.concat([selective_summary(predictions, t) for t in thresholds], ignore_index=True)
