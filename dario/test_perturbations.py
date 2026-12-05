"""Checks for dario/perturbations.py on hand-made Test sets."""

import json
import pickle

import pandas as pd
import pytest

from dario import perturbations as pt
from dario import robustness as rb


@pytest.fixture
def source():
    return pd.DataFrame({
        "id": ["snli-dev-1", "snli-dev-2", "snli-dev-3"],
        "premise": ["A dog runs.", "A man sits.", "Two kids play."],
        "hypothesis": ["The dog is moving.", "A man is standing", "Kids are outside!"],
        "label": [0, 2, 1],
        "testset": "snli-dev",
    })


def test_tautology_appended_once_before_final_punctuation():
    assert pt.tautology("The dog is moving.") == "The dog is moving and true is true."
    assert pt.tautology("A man is standing") == "A man is standing and true is true"
    assert pt.tautology("Kids are outside! ") == "Kids are outside and true is true!"


def test_tautology_set_links_each_pair_to_its_source(source):
    out = pt.tautology_set(source)
    assert list(out["source_id"]) == list(source["id"])
    assert out["id"].is_unique and not set(out["id"]) & set(source["id"])
    assert (out["testset"] == "snli-tautology").all()
    assert list(out["label"]) == list(source["label"]) and list(out["premise"]) == list(source["premise"])
    assert all(h.count("and true is true") == 1 for h in out["hypothesis"])


def stub_paraphraser(hypotheses: list[str]) -> list[str]:
    return [h.replace("The", "A").replace("is", "was") for h in hypotheses]


def test_paraphrase_set_uses_the_injected_model_on_hypotheses_only(source):
    calls = []
    out = pt.paraphrase_set(source, lambda hs: calls.append(hs) or stub_paraphraser(hs))
    assert calls == [list(source["hypothesis"])]
    assert list(out["hypothesis"]) == ["A dog was moving.", "A man was standing", "Kids are outside!"]
    assert list(out["source_id"]) == list(source["id"]) and (out["testset"] == "snli-paraphrase").all()
    assert list(out["label"]) == list(source["label"]) and list(out["premise"]) == list(source["premise"])


def test_paraphrase_set_rejects_a_model_returning_the_wrong_count(source):
    with pytest.raises(ValueError, match="hypotheses for 3 Pairs"):
        pt.paraphrase_set(source, lambda hs: hs[:2])


def test_paraphrase_set_drops_pairs_whose_paraphrases_collide(source):
    same_premise = pd.concat([source, source.iloc[[0]].assign(id="snli-dev-4", hypothesis="The dog moves.")])
    out = pt.paraphrase_set(same_premise, lambda hs: ["A dog moves." if "dog" in h else h for h in hs])
    assert list(out["source_id"]) == ["snli-dev-2", "snli-dev-3"]


def test_words_changed_is_the_share_of_source_words_missing_from_the_paraphrase():
    assert pt.words_changed("The dog is moving.", "A dog was moving.") == pytest.approx(0.5)
    assert pt.words_changed("Kids are outside!", "kids are outside") == 0.0
    assert pt.words_changed("A man is standing", "Someone stands") == 1.0
    assert pt.words_changed("A man and a dog", "A dog and man") == pytest.approx(0.2)  # one of two "a" dropped


def test_words_changed_per_pair_and_overall(source):
    para = pt.derive(source, "para", ["A dog was moving.", "Someone stands", "kids are outside"])
    per_pair = pt.words_changed_per_pair(para, source)
    assert per_pair.to_dict() == {"para:snli-dev-1": 0.5, "para:snli-dev-2": 1.0, "para:snli-dev-3": 0.0}
    assert per_pair.mean() == pytest.approx(0.5)


def test_hand_check_sample_pairs_source_and_paraphrase_with_a_blank_verdict(source):
    para = pt.paraphrase_set(source, stub_paraphraser)
    out = pt.hand_check_sample(para, source, n=3).set_index("source_id")
    assert list(out.columns) == ["id", "premise", "hypothesis", "paraphrase", "label", "words_changed", "verdict"]
    row = out.loc["snli-dev-1"]
    assert (row["hypothesis"], row["paraphrase"], row["label"]) == ("The dog is moving.", "A dog was moving.",
                                                                     "entailment")
    assert row["words_changed"] == pytest.approx(0.5)
    assert (out["verdict"] == "").all()


def test_hand_check_sample_is_a_seeded_subset(source):
    para = pt.paraphrase_set(source, stub_paraphraser)
    first = pt.hand_check_sample(para, source, n=2, seed=0)
    assert len(first) == 2 and first.equals(pt.hand_check_sample(para, source, n=2, seed=0))
    assert len(pt.hand_check_sample(para, source, n=50)) == 3


def test_derived_set_round_trips_through_the_readers_and_consistency(source, tmp_path):
    pt.write_test_set(pt.paraphrase_set(source, stub_paraphraser), tmp_path)
    para = pd.read_csv(tmp_path / "snli-paraphrase.csv")
    folds = pickle.loads((tmp_path / "snli-paraphrase.pkl").read_bytes())[0]
    assert folds[0]["validation"][0] == (("A dog runs.", "A dog was moving."), 0)

    def run(testset, preds):
        rows = testset[["premise", "hypothesis", "label"]].itertuples(index=False)
        records = [{"premise": p, "hypothesis": h, "label": int(y), "pred": q, "label_probs": None}
                   for (p, h, y), q in zip(rows, preds, strict=True)]
        d = tmp_path / testset["testset"].iloc[0]
        d.mkdir()
        (d / "fold-0.json").write_text(json.dumps({"records": records}))
        return rb.read_llm_run(d, testset, "qwen")

    predictions = pd.concat([run(source, [0, 2, 1]), run(para, [0, 1, 1])])
    out = rb.consistency(predictions, para, "snli-paraphrase", "snli-dev")
    assert out["consistency"].item() == pytest.approx(2 / 3)
