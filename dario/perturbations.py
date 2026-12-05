"""Perturbation Test sets (Tautology, Paraphrase), derived from a source Test set by editing only the hypothesis."""

import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from dario.robustness import TESTSET_COLUMNS, to_prompting_pickle
from nli.data import LABELS

Paraphraser = Callable[[list[str]], list[str]]
DERIVED_COLUMNS = TESTSET_COLUMNS + ["source_id"]
TAUTOLOGY = "and true is true"
FINAL_PUNCTUATION = ".!?"


def tautology(hypothesis: str) -> str:
    """Append the Tautology clause once, keeping the hypothesis's final punctuation at the end."""
    text = hypothesis.rstrip()
    end = text[-1] if text and text[-1] in FINAL_PUNCTUATION else ""
    return f"{text.rstrip(FINAL_PUNCTUATION).rstrip()} {TAUTOLOGY}{end}"


def derive(source: pd.DataFrame, name: str, hypotheses: list[str]) -> pd.DataFrame:
    """A Test set `name` with `source`'s premises and Labels, new hypotheses, and ids `<name>:<source id>`."""
    if len(hypotheses) != len(source):
        raise ValueError(f"{name}: {len(hypotheses)} hypotheses for {len(source)} Pairs")
    out = source.assign(source_id=source["id"], id=[f"{name}:{i}" for i in source["id"]], hypothesis=list(hypotheses),
                        testset=name).reset_index(drop=True)
    if out.duplicated(["premise", "hypothesis"]).any():
        raise ValueError(f"{name}: duplicate (premise, hypothesis) Pairs; the LLM reader matches by text")
    return out[DERIVED_COLUMNS]


def tautology_set(source: pd.DataFrame, name: str = "snli-tautology") -> pd.DataFrame:
    """Tautology Test set: every source hypothesis with the Tautology clause appended."""
    return derive(source, name, [tautology(h) for h in source["hypothesis"]])


def paraphrase_set(source: pd.DataFrame, paraphrase: Paraphraser, name: str = "snli-paraphrase") -> pd.DataFrame:
    """Paraphrase Test set: every source hypothesis paraphrased by `paraphrase` (one batched call).

    Two hypotheses of one premise can get the same Paraphrase; those Pairs are dropped, as the gold Label is ambiguous.
    """
    hypotheses = paraphrase(list(source["hypothesis"]))
    if len(hypotheses) != len(source):
        raise ValueError(f"{name}: {len(hypotheses)} hypotheses for {len(source)} Pairs")
    keep = ~pd.DataFrame({"p": list(source["premise"]), "h": hypotheses}).duplicated(keep=False).to_numpy()
    if not keep.all():
        print(f"{name}: dropped {(~keep).sum()} Pairs whose Paraphrases collide")
    return derive(source[keep], name, [h for h, k in zip(hypotheses, keep) if k])


def words(text: str) -> Counter[str]:
    """Lower-cased words of `text`, punctuation dropped, with counts."""
    return Counter(re.findall(r"[a-z0-9']+", text.lower()))


def words_changed(original: str, paraphrase: str) -> float:
    """Share of the original's words (with multiplicity) that do not appear in the Paraphrase."""
    before = words(original)
    total = sum(before.values())
    return 1 - sum((before & words(paraphrase)).values()) / total if total else 0.0


def words_changed_per_pair(derived: pd.DataFrame, source: pd.DataFrame) -> pd.Series:
    """Share of words changed per derived Pair, indexed by its id; `.mean()` is the overall share."""
    original = source.set_index("id")["hypothesis"]
    shares = [words_changed(original[s], h) for s, h in zip(derived["source_id"], derived["hypothesis"], strict=True)]
    return pd.Series(shares, index=derived["id"].to_list(), name="words_changed")


def hand_check_sample(derived: pd.DataFrame, source: pd.DataFrame, n: int = 50, seed: int = 0) -> pd.DataFrame:
    """A seeded sample of `n` Paraphrases beside their source hypotheses, with a blank verdict column to fill in."""
    picked = derived.sample(min(n, len(derived)), random_state=seed)
    original = source.set_index("id")["hypothesis"]
    return pd.DataFrame({
        "source_id": picked["source_id"].to_numpy(),
        "id": picked["id"].to_numpy(),
        "premise": picked["premise"].to_numpy(),
        "hypothesis": original[picked["source_id"]].to_numpy(),
        "paraphrase": picked["hypothesis"].to_numpy(),
        "label": [LABELS[int(y)] for y in picked["label"]],
        "words_changed": words_changed_per_pair(picked, source).to_numpy(),
        "verdict": "",
    })


def write_test_set(testset: pd.DataFrame, out: Path | str) -> None:
    """Write `<testset>.csv` and `<testset>.pkl` into `out`, as `make_robustness_sets.py` does."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    name = testset["testset"].iloc[0]
    testset.to_csv(out / f"{name}.csv", index=False)
    to_prompting_pickle(testset, out / f"{name}.pkl")


DEFAULT_PARAPHRASER = "humarin/chatgpt_paraphraser_on_T5_base"


class T5Paraphraser:
    """Default Paraphraser: T5 loaded on first call; returns the best beam that differs from the input."""

    def __init__(self, model: str = DEFAULT_PARAPHRASER, batch_size: int = 32, num_beams: int = 5,
                 max_new_tokens: int = 64, device: str | None = None):
        self.name, self.batch_size, self.num_beams, self.max_new_tokens = model, batch_size, num_beams, max_new_tokens
        self.device = device
        self.tokenizer = self.model = None

    def load(self) -> None:
        """Load tokenizer and weights (downloads them on first use)."""
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.name).to(self.device).eval()

    def __call__(self, hypotheses: list[str]) -> list[str]:
        """Paraphrase each hypothesis."""
        import torch

        if self.model is None:
            self.load()
        out = []
        for start in range(0, len(hypotheses), self.batch_size):
            batch = hypotheses[start:start + self.batch_size]
            inputs = [f"paraphrase: {h}" for h in batch]
            enc = self.tokenizer(inputs, return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                ids = self.model.generate(**enc, num_beams=self.num_beams, num_return_sequences=self.num_beams,
                                          max_new_tokens=self.max_new_tokens)
            texts = self.tokenizer.batch_decode(ids, skip_special_tokens=True)
            for i, h in enumerate(batch):
                beams = [t.strip() for t in texts[i * self.num_beams:(i + 1) * self.num_beams]]
                out.append(next((b for b in beams if b and b.lower() != h.strip().lower()), beams[0]))
        return out
