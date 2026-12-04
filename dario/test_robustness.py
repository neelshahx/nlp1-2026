"""Checks for dario/robustness.py on synthetic predictions whose answers are known by construction.

    .venv/bin/python -m pytest dario/test_robustness.py
"""

import json

import numpy as np
import pandas as pd
import pytest

from dario import robustness as rb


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
    from sklearn.metrics import f1_score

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
    import pickle

    testset = pd.DataFrame({"id": ["a"], "premise": ["P"], "hypothesis": ["H"], "label": [1], "testset": "t"})
    rb.to_prompting_pickle(testset, tmp_path / "t.pkl")
    sets = pickle.loads((tmp_path / "t.pkl").read_bytes())[0]
    assert sets[0]["validation"] == [(("P", "H"), 1)] and sets[0]["training"] == []
