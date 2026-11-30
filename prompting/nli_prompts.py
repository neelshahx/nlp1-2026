"""Prompt templates, demonstration selection, answer parsing and metrics for SNLI.

Pure Python (no torch), so it can be tested and imported anywhere.
SNLI label ids: 0 = entailment, 1 = neutral, 2 = contradiction.
"""
import re
from collections import Counter

LABELS = ["entailment", "neutral", "contradiction"]

# ---- Framings: how the label is expressed in the model's answer ----
# "mc":    multiple choice with letters, like the course's AG News prompt
# "yesno": everyday words (Yes = entailment, Maybe = neutral, No = contradiction)
FRAMINGS = {
    "mc": {
        "answers": ["A", "B", "C"],
        # strings whose first token counts as each answer, for --decoding score
        "score_strings": [["A"], ["B"], ["C"]],
    },
    "yesno": {
        "answers": ["Yes", "Maybe", "No"],
        "score_strings": [["Yes", "yes"], ["Maybe", "maybe"], ["No", "no"]],
    },
}

# ---- Instruction variants (system prompt body), per framing ----
INSTRUCTIONS = {
    "mc": {
        "minimal": (
            "Given a premise and a hypothesis, classify their relationship. "
            "The options are: (A) entailment, (B) neutral, (C) contradiction."
        ),
        "defined": (
            "You will be given a premise and a hypothesis. Decide how they relate:\n"
            "(A) entailment: if the premise is true, the hypothesis must also be true.\n"
            "(B) neutral: the hypothesis might be true or false; the premise does not say.\n"
            "(C) contradiction: if the premise is true, the hypothesis must be false."
        ),
        "expert": (
            "You are an expert annotator for natural language inference. The premise "
            "describes a scene in a photo. Judge whether the hypothesis is definitely true "
            "of that scene (A) entailment, might be true (B) neutral, or is definitely "
            "false (C) contradiction."
        ),
    },
    "yesno": {
        "minimal": (
            "Given a premise and a hypothesis, say whether the hypothesis is true."
        ),
        "defined": (
            "You will be given a premise and a hypothesis. Answer Yes if the hypothesis "
            "must be true given the premise, No if it must be false given the premise, "
            "and Maybe if the premise does not tell us either way."
        ),
        "expert": (
            "You are an expert annotator for natural language inference. The premise "
            "describes a scene in a photo. Answer Yes if the hypothesis is definitely true "
            "of that scene, No if it is definitely false, and Maybe if it might be true."
        ),
    },
}

DIRECT_ANSWER = {
    "mc": "Respond with only the letter (A, B or C).",
    "yesno": "Respond with only one word: Yes, No or Maybe.",
}
COT_ANSWER = {
    "mc": ("Think step by step in a few sentences. Then give your final answer on a "
           "last line in the form 'Answer: X', where X is A, B or C."),
    "yesno": ("Think step by step in a few sentences. Then give your final answer on a "
              "last line in the form 'Answer: X', where X is Yes, No or Maybe."),
}


def system_prompt(framing, instruction, cot=False):
    tail = COT_ANSWER[framing] if cot else DIRECT_ANSWER[framing]
    return INSTRUCTIONS[framing][instruction] + "\n" + tail


def user_turn(premise, hypothesis, framing, cot=False):
    # With chain of thought, don't end on "Answer:", which invites an immediate answer
    end = "" if cot else "\nAnswer:"
    if framing == "yesno":
        return (f"Premise: {premise}\nHypothesis: {hypothesis}\n"
                f"Is the hypothesis true given the premise?{end}")
    return f"Premise: {premise}\nHypothesis: {hypothesis}{end}"


def build_messages(premise, hypothesis, framing, instruction, demos=(), cot=False):
    """Chat messages for one test pair.

    Demonstrations become real user/assistant turns rather than text pasted into
    the system prompt, which is the format instruction-tuned models were trained on.
    """
    messages = [{"role": "system", "content": system_prompt(framing, instruction, cot)}]
    for (p, h), y in demos:
        messages.append({"role": "user", "content": user_turn(p, h, framing)})
        messages.append({"role": "assistant", "content": FRAMINGS[framing]["answers"][y]})
    messages.append({"role": "user", "content": user_turn(premise, hypothesis, framing, cot)})
    return messages


# ---- Demonstrations ----
def select_demos(training, k_per_class, order, rng):
    """Pick k examples per class from the training fold (never the evaluation fold).

    order: "interleaved" (E, N, C, E, N, C, ...), "grouped" (all E, then all N,
    then all C, so the last demos are always contradictions: tests recency bias),
    or "shuffled" (random order).
    """
    if k_per_class == 0:
        return []
    by_label = {0: [], 1: [], 2: []}
    for item in training:
        by_label[item[1]].append(item)
    picked = {l: rng.sample(by_label[l], k_per_class) for l in (0, 1, 2)}
    if order == "grouped":
        return picked[0] + picked[1] + picked[2]
    if order == "interleaved":
        return [picked[l][i] for i in range(k_per_class) for l in (0, 1, 2)]
    if order == "shuffled":
        demos = picked[0] + picked[1] + picked[2]
        rng.shuffle(demos)
        return demos
    raise ValueError(f"Unknown order: {order}")


# ---- Parsing generated text into a label id (-1 = invalid) ----
_LABEL_WORDS = [(0, r"entail"), (1, r"neutral"), (2, r"contradict")]


def _from_label_words(text):
    found = {l for l, pat in _LABEL_WORDS if re.search(pat, text, re.IGNORECASE)}
    return found.pop() if len(found) == 1 else -1


def parse_answer(text, framing):
    """Map model output to 0/1/2, or -1 if it can't be read unambiguously.

    The course's parse_generated_string checks `"A" in text`, which matches any
    capital A anywhere ("A man is...", "Answer: B" -> A). This version looks for
    an explicit final answer first, then a bare answer at the start of the text.
    """
    t = text.strip()
    if framing == "mc":
        # 1. "Answer: B", "answer is (C)" ... take the last one (chain of thought ends with it)
        hits = re.findall(r"(?i:answer)\s*(?i:is)?\s*[:\-]?\s*\(?([ABC])(?![A-Za-z])", t)
        if hits:
            return "ABC".index(hits[-1])
        # 2. Bare letter: "B", "B.", "(B)", "(B) neutral", "B) neutral", "B: neutral"
        m = re.match(r"^\(?([ABC])(?:\)|[.:]|$)", t)
        if m:
            return "ABC".index(m.group(1))
        # 3. Exactly one label name mentioned
        return _from_label_words(t)

    if framing == "yesno":
        words = {"yes": 0, "maybe": 1, "no": 2}
        hits = re.findall(r"(?i:answer)\s*(?i:is)?\s*[:\-]?\s*\**(yes|no|maybe)\b", t, re.IGNORECASE)
        if hits:
            return words[hits[-1].lower()]
        # Otherwise accept only if exactly one of Yes/No/Maybe appears ("Yes and no" -> invalid)
        found = {words[w.lower()] for w in re.findall(r"\b(yes|no|maybe)\b", t, re.IGNORECASE)}
        if len(found) == 1:
            return found.pop()
        return _from_label_words(t)

    raise ValueError(f"Unknown framing: {framing}")


def majority_vote(preds):
    """Most common valid prediction; ties go to the one that appeared first."""
    valid = [p for p in preds if p != -1]
    if not valid:
        return -1
    counts = Counter(valid)
    best = max(counts.values())
    return next(p for p in valid if counts[p] == best)


# ---- Metrics (no sklearn needed) ----
def compute_metrics(gold, pred):
    """Accuracy, macro-F1, invalid rate and a confusion matrix.

    Invalid outputs (-1) count as wrong. Confusion rows are gold labels;
    columns are predicted entailment, neutral, contradiction, invalid.
    """
    n = len(gold)
    acc = sum(g == p for g, p in zip(gold, pred)) / n
    f1s = []
    for c in (0, 1, 2):
        tp = sum(g == c and p == c for g, p in zip(gold, pred))
        fp = sum(g != c and p == c for g, p in zip(gold, pred))
        fn = sum(g == c and p != c for g, p in zip(gold, pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    confusion = [[sum(g == r and p == c for g, p in zip(gold, pred)) for c in (0, 1, 2, -1)]
                 for r in (0, 1, 2)]
    return {
        "accuracy": acc,
        "macro_f1": sum(f1s) / 3,
        "f1_per_class": dict(zip(LABELS, f1s)),
        "invalid_rate": sum(p == -1 for p in pred) / n,
        "confusion": confusion,
    }
