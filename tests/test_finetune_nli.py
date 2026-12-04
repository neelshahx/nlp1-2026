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


@pytest.fixture(scope="module")
def qwen_tokenizer():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    except OSError:
        pytest.skip("Qwen2.5-0.5B-Instruct tokenizer not in the local HF cache")


TRIPLES = [("A man is playing a guitar.", "A person makes music.", 0),
           ("A man is playing a guitar.", "The man is a professional.", 1),
           ("A man is playing a guitar.", "The man is asleep.", 2)]


@pytest.mark.parametrize("triple", TRIPLES)
def test_only_the_answer_word_and_end_of_turn_token_carry_loss(qwen_tokenizer, triple):
    from prompting.finetune_nli import AnswerOnlyData
    item = AnswerOnlyData([triple], qwen_tokenizer)[0]
    trained = [t for t, lab in zip(item["input_ids"], item["labels"], strict=True) if lab != -100]
    assert qwen_tokenizer.decode(trained) == ["Yes", "Maybe", "No"][triple[2]] + "<|im_end|>"
    n = len(trained)
    assert item["labels"][-n:] == item["input_ids"][-n:] == trained
    assert set(item["labels"][:-n]) == {-100}


EXPECTED_PROMPT = (
    "<|im_start|>system\n"
    "You are an expert annotator for natural language inference. The premise describes a scene in a photo. "
    "Answer Yes if the hypothesis is definitely true of that scene, No if it is definitely false, "
    "and Maybe if it might be true.\n"
    "Respond with only one word: Yes, No or Maybe.<|im_end|>\n"
    "<|im_start|>user\n"
    "Premise: A man is playing a guitar.\nHypothesis: A person makes music.\n"
    "Is the hypothesis true given the premise?\nAnswer:<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def test_prompt_part_is_the_yesno_expert_zero_shot_evaluation_prompt(qwen_tokenizer):
    from prompting.finetune_nli import AnswerOnlyData
    item = AnswerOnlyData(TRIPLES[:1], qwen_tokenizer)[0]
    masked = [t for t, lab in zip(item["input_ids"], item["labels"], strict=True) if lab == -100]
    assert qwen_tokenizer.decode(masked) == EXPECTED_PROMPT


@pytest.mark.parametrize("triple", TRIPLES)
def test_prompt_part_matches_what_the_evaluation_script_feeds_the_model(qwen_tokenizer, triple):
    from prompting.finetune_nli import AnswerOnlyData
    from prompting.nli_prompts import build_messages
    p, h, _ = triple
    eval_text = qwen_tokenizer.apply_chat_template(build_messages(p, h, "yesno", "expert", demos=(), cot=False),
                                                   add_generation_prompt=True, tokenize=False)
    eval_ids = qwen_tokenizer(eval_text, add_special_tokens=False)["input_ids"]
    item = AnswerOnlyData([triple], qwen_tokenizer)[0]
    assert item["input_ids"][: len(eval_ids)] == eval_ids
    assert set(item["labels"][: len(eval_ids)]) == {-100}
    assert all(lab != -100 for lab in item["labels"][len(eval_ids):])
