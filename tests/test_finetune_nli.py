import os
import pickle
from collections import Counter

import pytest

from prompting import finetune_nli
from prompting.finetune_nli import training_pairs

N_SAMPLES, PER_SAMPLE_CLASS, POOL_PER_CLASS = 5, 2, 25


def _fake_world(tmp_path):
    """Five tiny Samples in an eval pickle, plus a fake SNLI train that contains them, duplicates and unlabeled rows."""
    sample_pairs = {}
    sets = {}
    for s in range(N_SAMPLES):
        fold = [((f"sample premise {s}-{y}-{i}", f"sample hypothesis {s}-{y}-{i}"), y)
                for y in (0, 1, 2) for i in range(PER_SAMPLE_CLASS)]
        sets[s] = {"validation": fold, "training": []}
        sample_pairs.update({pair: y for pair, y in fold})
    path = tmp_path / "snli_cv_sets.pkl"
    with open(path, "wb") as f:
        pickle.dump([sets], f)

    rows = []
    for (p, h), y in sample_pairs.items():
        rows.append((p, h, y))
        rows.append((p, h, (y + 1) % 3))  # same Pair with a different label: still a Sample Pair
    for y in (0, 1, 2):
        for i in range(POOL_PER_CLASS):
            rows += [(f"premise {y}-{i}", f"hypothesis {y}-{i}", y)] * 2  # every pool Pair duplicated
    rows.append(("unlabeled premise", "unlabeled hypothesis", -1))
    snli = {"premise": [r[0] for r in rows], "hypothesis": [r[1] for r in rows], "label": [r[2] for r in rows]}
    return path, set(sample_pairs), snli


@pytest.fixture
def world(tmp_path, monkeypatch):
    path, samples, snli = _fake_world(tmp_path)
    monkeypatch.setattr(finetune_nli, "load_dataset", lambda *a, **k: snli)
    return path, samples


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_no_training_or_heldout_pair_appears_in_any_sample(world, seed):
    path, samples = world
    train, heldout, n_excluded = training_pairs(path, n_train=60, n_heldout=15, seed=seed)
    assert n_excluded == N_SAMPLES * 3 * PER_SAMPLE_CLASS
    assert not {(p, h) for p, h, _ in train + heldout} & samples


def test_training_pairs_are_class_balanced_unique_and_disjoint_from_heldout(world):
    path, _ = world
    # 75 = every distinct pool Pair, so any duplicate or unlabeled row leaking in would show up
    train, heldout, _ = training_pairs(path, n_train=60, n_heldout=15, seed=0)
    assert Counter(y for _, _, y in train) == {0: 20, 1: 20, 2: 20}
    assert Counter(y for _, _, y in heldout) == {0: 5, 1: 5, 2: 5}
    train_pairs = [(p, h) for p, h, _ in train]
    heldout_pairs = [(p, h) for p, h, _ in heldout]
    assert len(set(train_pairs)) == 60 and len(set(heldout_pairs)) == 15
    assert not set(train_pairs) & set(heldout_pairs)


def test_training_pairs_keep_their_snli_label(world):
    path, _ = world
    train, heldout, _ = training_pairs(path, n_train=60, n_heldout=15, seed=0)
    assert all(p == f"premise {y}-{p.split('-')[-1]}" for p, _, y in train + heldout)
