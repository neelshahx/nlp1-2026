"""Checks for dario/robustness.py on synthetic predictions whose answers are known by construction."""

import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from dario import robustness as rb

PROBS = ["p_entailment", "p_neutral", "p_contradiction"]


def table(system: str, testset: str, n: int, n_right: int, replicates: int = 1) -> pd.DataFrame:
    """``n`` items of one test set, of which the first ``n_right`` are predicted correctly in every replicate."""
    rows = []
    for r in range(replicates):
        for i in range(n):
            label = i % 3
            rows.append({"system": system, "replicate": r, "testset": testset, "id": f"{testset}-{i}",
                         "label": label, "pred": label if i < n_right else (label + 1) % 3})
    return pd.DataFrame(rows)


@pytest.fixture
def predictions():
    # "robust" drops 0.80 -> 0.75, "brittle" drops 0.90 -> 0.50
    return pd.concat([
        table("robust", "snli-dev", 300, 240), table("robust", "mnli-x", 300, 225),
        table("brittle", "snli-dev", 300, 270, replicates=2), table("brittle", "mnli-x", 300, 150, replicates=2),
    ])


def test_summary_accuracy_and_drop(predictions):
    s = rb.summarise(predictions, n_boot=500).set_index(["system", "testset"])
    assert s.loc[("robust", "snli-dev"), "accuracy"] == pytest.approx(0.80)
    assert s.loc[("brittle", "mnli-x"), "drop"] == pytest.approx(0.40)
    assert s.loc[("robust", "mnli-x"), "retained"] == pytest.approx(0.75 / 0.80)
    row = s.loc[("robust", "mnli-x")]
    assert row["acc_low"] < row["accuracy"] < row["acc_high"]
    assert row["drop_low"] < row["drop"] < row["drop_high"]


def test_compare_drops_finds_the_more_robust_system(predictions):
    out = rb.compare_drops(predictions, "robust", "brittle", "mnli-x", n_boot=500)
    assert out["gap"] == pytest.approx(0.35, abs=0.02)  # 0.40 - 0.05
    assert out["low"] > 0 and out["p_not_more_robust"] < 0.01


def test_bootstrap_refuses_unpaired_items(predictions):
    with pytest.raises(ValueError, match="every item"):
        rb.bootstrap(predictions[~((predictions["system"] == "robust") & (predictions["id"] == "mnli-x-0"))])


def test_invalid_counts_as_wrong():
    df = table("llm", "snli-dev", 3, 3).assign(pred=[0, rb.INVALID, 2])
    s = rb.summarise(df, n_boot=10)
    assert s["accuracy"].item() == pytest.approx(2 / 3)
    assert s["invalid_rate"].item() == pytest.approx(1 / 3)


def test_macro_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 3, 200), rng.integers(-1, 3, 200)
    assert rb.macro_f1(y, p) == pytest.approx(f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0))


def test_consistency_and_hard_ids():
    orig = table("m", "snli-dev", 4, 2)  # items 0,1 right; 2,3 wrong
    para = orig.assign(testset="para", id=lambda d: "p" + d["id"], pred=[0, 0, 0, 0])
    mapping = pd.DataFrame({"id": para["id"], "source_id": orig["id"]})
    out = rb.consistency(pd.concat([orig, para]), mapping, "para", "snli-dev")
    # original preds are [0, 1, 0, 1]; paraphrase preds all 0 -> half agree
    assert out["consistency"].item() == pytest.approx(0.5)
    assert rb.hard_ids(orig) == {"snli-dev-2", "snli-dev-3"}


def test_llm_reader_matches_by_text(tmp_path):
    testset = pd.DataFrame({"id": ["a", "b"], "premise": ["P1", "P2"], "hypothesis": ["H1", "H2"], "label": [0, 2],
                            "testset": "snli-dev"})
    records = [{"premise": "P2", "hypothesis": "H2", "label": 2, "pred": 2, "label_probs": [0.1, 0.1, 0.8]},
               {"premise": "P1", "hypothesis": "H1", "label": 0, "pred": 1, "label_probs": [0.3, 0.6, 0.1]}]
    (tmp_path / "fold-0.json").write_text(json.dumps({"records": records}))
    out = rb.read_llm_run(tmp_path, testset, "qwen").set_index("id")
    assert out.loc["b", "pred"] == 2 and out.loc["a", "pred"] == 1
    assert out.loc["a", "p_neutral"] == pytest.approx(0.6)
    bad = [{"premise": "P9", "hypothesis": "H9", "label": 0, "pred": 0, "label_probs": None}]
    (tmp_path / "fold-0.json").write_text(json.dumps({"records": bad}))
    with pytest.raises(ValueError, match="do not match"):
        rb.read_llm_run(tmp_path, testset, "qwen")


def test_prompting_pickle_roundtrip(tmp_path):
    testset = pd.DataFrame({"id": ["a"], "premise": ["P"], "hypothesis": ["H"], "label": [1], "testset": "t"})
    rb.to_prompting_pickle(testset, tmp_path / "t.pkl")
    sets = pickle.loads((tmp_path / "t.pkl").read_bytes())[0]
    assert sets[0]["validation"] == [(("P", "H"), 1)] and sets[0]["training"] == []


def write_adapter(root, model="qwen-0.5b-instruct", r=16, targets="all", n_train=1000, seed=0, max_steps=-1,
                  lr=2e-4, epochs=1.0, lora_alpha=None, **meta):
    """A hand-made ``finetune_nli.py`` output directory; returns its run name."""
    run = f"{model}_r{r}_a{lora_alpha or 2 * r}_{targets}_n{n_train}_lr{lr}_e{epochs}_seed{seed}"
    settings = {"model_name": model, "r": r, "lora_alpha": lora_alpha, "targets": targets, "n_train": n_train,
                "lr": lr, "epochs": epochs, "max_steps": max_steps, "seed": seed}
    (root / run).mkdir(parents=True)
    (root / run / "meta.json").write_text(json.dumps({"settings": settings, "run": run} | meta))
    return run


def write_adapter_predictions(root, run, folds, model="qwen-0.5b-instruct"):
    """A hand-made ``generate_nli.py --adapter_path`` run: ``folds`` maps Sample -> records."""
    out = root / f"{model}-lora-{run.removeprefix(model + '_')}_yesno_expert_k0_score_seed0"
    out.mkdir(parents=True)
    for fold, records in folds.items():
        settings = {"model_name": model, "adapter_path": f"lora/{run}/adapter", "tag": "x", "seed": 0}
        (out / f"fold-{fold}.json").write_text(json.dumps({"settings": settings, "records": records}))
    return out


def test_adapter_reader_names_system_and_makes_seeds_replicates(tmp_path):
    lora = tmp_path / "lora"
    rec = lambda y, pred: {"premise": "P", "hypothesis": "H", "label": y, "pred": pred,  # noqa: E731
                           "label_probs": [0.2, 0.2, 0.6]}
    folds = {0: [rec(0, 0), rec(1, 0)], 1: [rec(2, 2)]}
    for seed in (0, 1):
        run = write_adapter(lora, r=4, targets="attn", n_train=10000, seed=seed)
        pred_dir = write_adapter_predictions(tmp_path / "pred", run, folds)
        out = rb.read_adapter_run(pred_dir, lora)
        assert set(out["system"]) == {"qwen-0.5b-instruct-lora-r4-a8-attn-n10000-lr0.0002-e1.0"}
        assert set(out["testset"]) == {rb.SAMPLES} and out["replicate"].nunique() == 2  # one per Sample
        if seed == 0:
            first = out
    assert set(first["replicate"]).isdisjoint(out["replicate"])  # seeds become extra replicates


def scored(top: list[float], right: list[bool], system: str = "llm", testset: str = "snli-dev") -> pd.DataFrame:
    """Rows whose top Label probability is ``top[i]`` on the predicted Label; ``right[i]`` says if that is gold."""
    rows = []
    for i, (p, ok) in enumerate(zip(top, right, strict=True)):
        label, pred = i % 3, i % 3 if ok else (i + 1) % 3
        probs = [(1 - p) / 2] * 3
        probs[pred] = p
        rows.append({"system": system, "replicate": 0, "testset": testset, "id": f"{testset}-{i}", "label": label,
                     "pred": pred, **dict(zip(PROBS, probs, strict=True))})
    return pd.DataFrame(rows)


def test_abstention_off_gives_plain_accuracy():
    df = scored([0.9, 0.8, 0.5, 0.4], [True, True, False, True])
    out = rb.selective_summary(df).iloc[0]
    assert out["coverage"] == 1.0 and out["accuracy"] == pytest.approx(0.75)


def test_abstention_threshold_extremes_and_middle():
    df = scored([0.9, 0.8, 0.5, 0.4], [True, True, False, True])
    zero = rb.selective_summary(df, threshold=0.0).iloc[0]
    assert zero["coverage"] == 1.0 and zero["accuracy"] == pytest.approx(0.75)
    above = rb.selective_summary(df, threshold=0.95).iloc[0]
    assert above["coverage"] == 0.0 and np.isnan(above["accuracy"])
    mid = rb.selective_summary(df, threshold=0.6).iloc[0]  # answers the 0.9 and 0.8 Pairs, both right
    assert mid["coverage"] == pytest.approx(0.5) and mid["accuracy"] == pytest.approx(1.0)


def test_systems_without_label_probabilities_do_not_support_abstention():
    greedy = table("greedy", "snli-dev", 4, 2)  # no Label probabilities
    df = pd.concat([scored([0.9, 0.8, 0.5, 0.4], [True, True, False, True]), greedy])
    on = rb.selective_summary(df, threshold=0.6).set_index("system")
    assert on.loc["llm", "supports_abstention"] and not on.loc["greedy", "supports_abstention"]
    assert np.isnan(on.loc["greedy", "coverage"]) and np.isnan(on.loc["greedy", "accuracy"])
    off = rb.selective_summary(df).set_index("system")
    assert off.loc["greedy", "accuracy"] == pytest.approx(0.5) and off.loc["greedy", "coverage"] == 1.0


def test_coverage_curve_falls_as_threshold_rises():
    df = scored([0.9, 0.8, 0.5, 0.4], [True, True, False, True])
    curve = rb.coverage_curve(df, [0.0, 0.45, 0.6, 0.95])
    assert curve["coverage"].tolist() == pytest.approx([1.0, 0.75, 0.5, 0.0])
    assert curve["accuracy"].tolist()[:3] == pytest.approx([0.75, 2 / 3, 1.0])


def test_samples_reader_gives_one_replicate_per_sample(tmp_path):
    for fold, probs in [(0, [0.7, 0.2, 0.1]), (1, [0.1, 0.3, 0.6])]:
        records = [{"premise": "P", "hypothesis": "H", "label": 0, "pred": int(np.argmax(probs)),
                    "label_probs": probs}]
        (tmp_path / f"fold-{fold}.json").write_text(json.dumps({"records": records}))
    out = rb.read_llm_samples(tmp_path, "qwen")
    assert out["testset"].unique().tolist() == ["samples"]
    assert out["replicate"].tolist() == [0, 1] and out["id"].nunique() == 2
    assert out["p_contradiction"].tolist() == pytest.approx([0.1, 0.6])
    assert rb.selective_summary(out, threshold=0.65)["coverage"].item() == pytest.approx(0.5)


def test_abstention_renormalises_label_probabilities_before_thresholding():
    df = scored([0.9, 0.8], [True, False])
    df[PROBS] = df[PROBS] / 2  # first-answer-token mass: the three Labels sum to 0.5
    out = rb.selective_summary(df, threshold=0.85).iloc[0]
    assert out["coverage"] == pytest.approx(0.5) and out["accuracy"] == pytest.approx(1.0)


def abstention_figure():
    path = Path(__file__).resolve().parents[1] / "results/slides/abstention_figure.py"
    spec = importlib.util.spec_from_file_location("abstention_figure", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_abstention_cli_is_off_by_default_and_thresholds_with_abstain(tmp_path, capsys):
    records = [{"premise": f"P{i}", "hypothesis": "H", "label": 0, "pred": pred, "label_probs": probs}
               for i, (pred, probs) in enumerate([(0, [0.45, 0.025, 0.025]), (1, [0.1, 0.3, 0.1])])]
    (tmp_path / "fold-0.json").write_text(json.dumps({"records": records}))
    figure = abstention_figure()
    figure.main(["--run", str(tmp_path), "--out", str(tmp_path / "fig.png")])
    assert "coverage=1.000 accuracy=0.500" in capsys.readouterr().out
    figure.main(["--run", str(tmp_path), "--out", str(tmp_path / "fig.png"), "--abstain", "0.8"])
    assert "coverage=0.500 accuracy=1.000" in capsys.readouterr().out
    assert (tmp_path / "fig.png").exists()


def test_compare_drops_splits_the_gap_around_the_rope(predictions):
    out = rb.compare_drops(predictions, "robust", "brittle", "mnli-x", n_boot=500, rope=0.01)
    assert out["p_a_more_robust"] == pytest.approx(1.0) and out["p_rope"] == 0 and out["p_b_more_robust"] == 0
    same = rb.compare_drops(predictions, "robust", "robust", "mnli-x", n_boot=200, rope=0.01)
    assert same["p_rope"] == pytest.approx(1.0)


def per_replicate(system: str, accuracies: list[float], n: int = 600) -> pd.DataFrame:
    """One replicate per accuracy, ``n`` Samples items each, ordered like (seed, Sample)."""
    frames = [table(system, rb.SAMPLES, n, round(a * n)).assign(replicate=r) for r, a in enumerate(accuracies)]
    return pd.concat(frames)


def test_rope_compare_calls_equal_systems_equivalent_and_far_ones_different():
    base = [0.85, 0.86, 0.87, 0.85, 0.86, 0.86, 0.87, 0.85, 0.86, 0.87]
    preds = pd.concat([per_replicate("a", base), per_replicate("b", [x + 0.001 for x in base]),
                       per_replicate("c", [x - 0.05 for x in base])])
    near = rb.rope_compare(preds, "a", "b", rope=0.01, runs=2)
    assert near["p_rope"] > 0.95
    far = rb.rope_compare(preds, "a", "c", rope=0.01, runs=2)
    assert far["p_a_better"] > 0.95 and far["diff"] == pytest.approx(0.05, abs=0.002)


def test_rope_compare_refuses_unaligned_replicates():
    preds = pd.concat([per_replicate("a", [0.8, 0.8]), per_replicate("b", [0.8, 0.8, 0.8])])
    with pytest.raises(ValueError):
        rb.rope_compare(preds, "a", "b")


def test_balanced_sample_without_per_class_keeps_every_unique_pair():
    frame = pd.DataFrame({"id": list("abcde"), "premise": ["p", "p", "q", "r", "r"],
                          "hypothesis": ["h", "h", "h", "h", "i"], "label": [0, 0, 1, 2, 2]})
    out = rb.balanced_sample(frame, None)
    assert sorted(out["id"]) == ["c", "d", "e"]  # the duplicated (p, h) pair is dropped entirely
