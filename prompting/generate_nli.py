"""Zero-/few-shot prompting experiments on SNLI.

Self-contained: needs only nli_prompts.py in the same folder (no course files).
Generation logic follows the course's generate.py (left padding, batched greedy
and sampled decoding) with fixes and additions described in NLIGeneration.

Every design choice is a command-line option, so one script covers the whole sweep:
    --model_name   qwen-0.5b-instruct | llama-3b-instruct | any Hugging Face model id
    --framing      mc (A/B/C) | yesno (Yes/Maybe/No)
    --instruction  minimal | defined | expert
    --k            demonstrations per class (0 = zero-shot; 1 = 3 demos, 2 = 6 demos, ...)
    --order        interleaved | grouped | shuffled
    --decoding     greedy | sample | score
    --cot          chain of thought (generate reasoning, then 'Answer: X')
    --num_samples  >1 with --decoding sample = self-consistency (majority vote)
    --seed         also changes WHICH demonstrations are chosen

Example (from the folder containing this file):
    python generate_nli.py --framing mc --instruction defined --k 1

Outputs, in --output_path/<run name>/:
    fold-<i>.json   every prediction, raw model output, settings, demos and one full prompt
    summary.csv     one row per fold (accuracy, macro-F1, invalid rate)
Merge all runs into one table with:  python collect_results.py
"""
import argparse
import csv
import json
import os
import pickle
import random
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nli_prompts import (  # noqa: E402
    FRAMINGS, INSTRUCTIONS, build_messages, compute_metrics,
    majority_vote, parse_answer, select_demos,
)

SUMMARY_COLUMNS = ["run", "model", "framing", "instruction", "k", "order", "decoding",
                   "temperature", "top_p", "num_samples", "cot", "seed", "fold", "n",
                   "accuracy", "macro_f1", "invalid_rate", "invalid_before_retries"]

MODEL_IDS = {
    "qwen-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "llama-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
}


class NLIGeneration:
    """Loads an instruction-tuned LLM and turns chat prompts into answers.

    Compared with the course's Generation class:
    1. A prompt is a full list of chat messages (system, demo turns, test pair),
       so demonstrations are real user/assistant turns.
    2. Any Hugging Face model id is accepted, to try other model families.
    3. score_batch(): instead of generating text, compare the probability the
       model gives to each answer token. It never yields an invalid answer.
    """

    def __init__(self, model_name, device="cuda", max_new_tokens=8, use_bf16=True):
        self.device = device
        self.max_new_tokens = max_new_tokens
        mid = MODEL_IDS.get(model_name, model_name)
        kwargs = {}
        if use_bf16 and device == "cuda" and torch.cuda.is_available():
            kwargs["torch_dtype"] = torch.bfloat16
        self.tokenizer = AutoTokenizer.from_pretrained(mid)
        self.model = AutoModelForCausalLM.from_pretrained(mid, **kwargs).to(device).eval()
        # Left padding is required for batched generation with decoder-only models
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

    def _prompt_ids(self, messages):
        # Render the chat template to text, then tokenize it. Going through text works
        # in every transformers version (tokenize=True returns a list in older versions
        # and a BatchEncoding in newer ones). The template already contains the special
        # tokens (e.g. <|im_start|>, <|begin_of_text|>), so none are added again.
        text = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def _batch_inputs(self, message_lists):
        padded = self.tokenizer.pad({"input_ids": [self._prompt_ids(m) for m in message_lists]},
                                    padding=True, return_tensors="pt")
        return padded["input_ids"].to(self.device), padded["attention_mask"].to(self.device)

    def _generate(self, message_lists, **kwargs):
        input_ids, attention_mask = self._batch_inputs(message_lists)
        with torch.inference_mode():
            out = self.model.generate(input_ids, attention_mask=attention_mask,
                                      max_new_tokens=self.max_new_tokens, num_beams=1,
                                      pad_token_id=self.tokenizer.pad_token_id, **kwargs)
        return self.tokenizer.batch_decode(out[:, input_ids.shape[-1]:], skip_special_tokens=True)

    def generate_greedy_batch(self, message_lists):
        """One deterministic answer per prompt."""
        return self._generate(message_lists, do_sample=False)

    def generate_samples_batch(self, message_lists, num_return_sequences=1, seed=0,
                               temperature=1.0, top_p=1.0):
        """num_return_sequences sampled answers per prompt, as a list of lists."""
        set_seed(seed)
        texts = self._generate(message_lists, do_sample=True, temperature=temperature,
                               top_p=top_p, num_return_sequences=num_return_sequences)
        n = num_return_sequences
        return [texts[i * n:(i + 1) * n] for i in range(len(message_lists))]

    def answer_token_ids(self, framing):
        """First token id of each answer string, grouped per label."""
        groups = []
        for strings in FRAMINGS[framing]["score_strings"]:
            ids = {self.tokenizer.encode(s, add_special_tokens=False)[0] for s in strings}
            groups.append(sorted(ids))
        flat = [i for g in groups for i in g]
        assert len(flat) == len(set(flat)), f"answer tokens overlap between labels: {groups}"
        return groups

    def score_batch(self, message_lists, token_groups):
        input_ids, attention_mask = self._batch_inputs(message_lists)
        # Left padding: give real tokens positions 0..n-1 regardless of padding
        position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)
        with torch.inference_mode():
            logits = self.model(input_ids=input_ids, attention_mask=attention_mask,
                                position_ids=position_ids).logits[:, -1, :].float()
        logprobs = torch.log_softmax(logits, dim=-1)
        # Probability of a label = total probability of its answer tokens
        scores = torch.stack([torch.logsumexp(logprobs[:, g], dim=-1) for g in token_groups], dim=1)
        probs = scores.exp()
        return scores.argmax(dim=1).tolist(), probs.tolist()


def run_name(a):
    name = f"{a.model_name.replace('/', '_')}_{a.framing}_{a.instruction}_k{a.k}"
    if a.k > 0:
        name += f"-{a.order}"
    name += f"_{a.decoding}"
    if a.decoding == "sample":
        name += f"-t{a.temperature}-p{a.top_p}-n{a.num_samples}"
    if a.cot:
        name += "_cot"
    return name + f"_seed{a.seed}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="qwen-0.5b-instruct")
    ap.add_argument("--framing", default="mc", choices=list(FRAMINGS))
    ap.add_argument("--instruction", default="minimal", choices=list(INSTRUCTIONS["mc"]))
    ap.add_argument("--k", type=int, default=0, help="demonstrations per class")
    ap.add_argument("--order", default="interleaved", choices=["interleaved", "grouped", "shuffled"])
    ap.add_argument("--decoding", default="greedy", choices=["greedy", "sample", "score"])
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--num_samples", type=int, default=1)
    ap.add_argument("--cot", action="store_true")
    ap.add_argument("--max_new_tokens", type=int, default=None,
                    help="default: 8 for direct answers, 256 with --cot")
    ap.add_argument("--retries", type=int, default=0,
                    help="re-sample invalid outputs this many times (course default was 3)")
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="default: all folds")
    ap.add_argument("--limit", type=int, default=None, help="only the first N pairs per fold (for pilots)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--input_path", default="data/snli_cv_sets.pkl")
    ap.add_argument("--output_path", default="predictions/snli")
    a = ap.parse_args()

    if a.cot and a.decoding == "score":
        ap.error("--cot needs generated text; use --decoding greedy or sample")
    if a.cot and a.k > 0:
        print("Note: demos show answers only (no reasoning), which can discourage reasoning.")
    max_new = a.max_new_tokens or (256 if a.cot else 8)

    with open(a.input_path, "rb") as f:
        sets = pickle.load(f)[0]
    folds = a.folds if a.folds else sorted(sets)

    name = run_name(a)
    run_dir = os.path.join(a.output_path, name)
    os.makedirs(run_dir, exist_ok=True)
    # Re-running the same settings replaces its results instead of duplicating rows
    if os.path.exists(os.path.join(run_dir, "summary.csv")):
        os.remove(os.path.join(run_dir, "summary.csv"))
    print(f"Run: {name}")

    gen = NLIGeneration(a.model_name, device=a.device, max_new_tokens=max_new)
    token_groups = gen.answer_token_ids(a.framing) if a.decoding == "score" else None

    for fold in folds:
        data = sets[fold]["validation"][: a.limit]
        # Fixed demos per fold; the seed decides which ones (vary it to test demo choice)
        demos = select_demos(sets[fold]["training"], a.k, a.order, random.Random(1000 * a.seed + fold))
        records = []

        for start in tqdm(range(0, len(data), a.batch_size), desc=f"fold {fold}"):
            batch = data[start:start + a.batch_size]
            msgs = [build_messages(p, h, a.framing, a.instruction, demos, a.cot) for (p, h), _ in batch]

            if a.decoding == "score":
                preds, probs = gen.score_batch(msgs, token_groups)
                outputs = [None] * len(batch)
            elif a.decoding == "greedy":
                texts = gen.generate_greedy_batch(msgs)
                outputs = [[t] for t in texts]
                preds = [parse_answer(t, a.framing) for t in texts]
                probs = [None] * len(batch)
            else:
                texts = gen.generate_samples_batch(
                    msgs, num_return_sequences=a.num_samples,
                    seed=a.seed * 100003 + fold * 1009 + start,
                    temperature=a.temperature, top_p=a.top_p)
                outputs = texts
                preds = [majority_vote([parse_answer(t, a.framing) for t in ts]) for ts in texts]
                probs = [None] * len(batch)

            for ((p, h), y), out, pred, prob in zip(batch, outputs, preds, probs):
                records.append({"premise": p, "hypothesis": h, "label": y,
                                "outputs": out, "pred": pred, "first_pred": pred,
                                "label_probs": prob})

        # Optional retries for invalid outputs (kept separate so the raw invalid rate is reported)
        raw_preds = [r["pred"] for r in records]
        for attempt in range(a.retries):
            bad = [i for i, r in enumerate(records) if r["pred"] == -1]
            if not bad:
                break
            for s in range(0, len(bad), a.batch_size):
                idx = bad[s:s + a.batch_size]
                msgs = [build_messages(records[i]["premise"], records[i]["hypothesis"],
                                       a.framing, a.instruction, demos, a.cot) for i in idx]
                texts = [ts[0] for ts in gen.generate_samples_batch(
                    msgs, seed=a.seed + attempt + s, temperature=1.0)]
                for i, t in zip(idx, texts):
                    records[i]["outputs"] = (records[i]["outputs"] or []) + [t]
                    records[i]["pred"] = parse_answer(t, a.framing)

        gold = [r["label"] for r in records]
        m = compute_metrics(gold, [r["pred"] for r in records])
        m["invalid_rate_before_retries"] = compute_metrics(gold, raw_preds)["invalid_rate"]
        print(f"fold {fold}: acc {m['accuracy']:.3f}  macro-F1 {m['macro_f1']:.3f}  "
              f"invalid {m['invalid_rate']:.3f}")
        print("  confusion (rows gold E/N/C; cols pred E/N/C/invalid):", m["confusion"])

        (p0, h0), _ = data[0]
        with open(os.path.join(run_dir, f"fold-{fold}.json"), "w") as f:
            json.dump({"settings": vars(a), "metrics": m,
                       "demos": [{"premise": p, "hypothesis": h, "label": y} for (p, h), y in demos],
                       # the complete chat prompt for the first test pair, for the report
                       "example_prompt": build_messages(p0, h0, a.framing, a.instruction, demos, a.cot),
                       "records": records}, f, indent=2)

        # One summary file per run, so parallel Slurm jobs never write to the same file.
        # collect_results.py merges them into one table.
        summary = os.path.join(run_dir, "summary.csv")
        new = not os.path.exists(summary)
        with open(summary, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(SUMMARY_COLUMNS)
            w.writerow([name, a.model_name, a.framing, a.instruction, a.k,
                        a.order if a.k else "", a.decoding,
                        a.temperature if a.decoding == "sample" else "",
                        a.top_p if a.decoding == "sample" else "",
                        a.num_samples if a.decoding == "sample" else "",
                        a.cot, a.seed, fold, len(records),
                        f"{m['accuracy']:.4f}", f"{m['macro_f1']:.4f}",
                        f"{m['invalid_rate']:.4f}", f"{m['invalid_rate_before_retries']:.4f}"])


if __name__ == "__main__":
    main()
