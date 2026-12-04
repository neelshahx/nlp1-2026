"""Train a LoRA adapter so an instruction-tuned LLM answers SNLI with Yes / Maybe / No."""
import argparse
import json
import os
import pickle
import random
import sys
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_nli import MODEL_IDS  # noqa: E402
from nli_prompts import FRAMINGS, build_messages  # noqa: E402

FRAMING, INSTRUCTION = "yesno", "expert"
TARGETS = {
    "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}


def training_pairs(eval_path, n_train, n_heldout, seed):
    """Class-balanced (premise, hypothesis, label) triples from SNLI train, disjoint from the evaluation pairs."""
    with open(eval_path, "rb") as f:
        sets = pickle.load(f)[0]
    excluded = {pair for fold in sets.values() for pair, _ in fold["validation"]}
    snli = load_dataset("stanfordnlp/snli", split="train")
    by_label = {0: [], 1: [], 2: []}
    seen = set()
    for p, h, y in zip(snli["premise"], snli["hypothesis"], snli["label"], strict=True):
        if y not in by_label or (p, h) in excluded or (p, h) in seen:
            continue
        seen.add((p, h))
        by_label[y].append((p, h, y))
    rng = random.Random(seed)
    per_class = (n_train + n_heldout) // 3
    picked = {y: rng.sample(items, per_class) for y, items in by_label.items()}
    k_train = n_train // 3
    train = [x for y in picked for x in picked[y][:k_train]]
    heldout = [x for y in picked for x in picked[y][k_train:]]
    rng.shuffle(train)
    rng.shuffle(heldout)
    return train, heldout, len(excluded)


class AnswerOnlyData(torch.utils.data.Dataset):
    """Chat-formatted examples whose labels mask everything except the answer (and its end-of-turn token)."""

    def __init__(self, triples, tokenizer, max_len=256):
        self.items = []
        for p, h, y in triples:
            messages = build_messages(p, h, FRAMING, INSTRUCTION)
            prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            answer = FRAMINGS[FRAMING]["answers"][y]
            full = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": answer}], tokenize=False)
            assert full.startswith(prompt), "chat template: prompt is not a prefix of prompt + answer"
            full = full[: full.index(tokenizer.eos_token, len(prompt)) + len(tokenizer.eos_token)]
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full, add_special_tokens=False)["input_ids"][:max_len]
            labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
            self.items.append({"input_ids": full_ids, "labels": labels[: len(full_ids)]})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(pad_id):
    def fn(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = [b["input_ids"] + [pad_id] * (n - len(b["input_ids"])) for b in batch]
        labels = [b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]
        mask = [[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels), "attention_mask": torch.tensor(mask)}

    return fn


def run_name(a):
    alpha = a.lora_alpha or 2 * a.r
    steps = f"_steps{a.max_steps}" if a.max_steps > 0 else f"_e{a.epochs}"
    return (f"{a.model_name}_r{a.r}_a{alpha}_{a.targets}_n{a.n_train}_lr{a.lr}{steps}_seed{a.seed}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="qwen-0.5b-instruct")
    ap.add_argument("--r", type=int, default=16, help="LoRA rank")
    ap.add_argument("--lora_alpha", type=int, default=None, help="default: 2 * r")
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--targets", default="all", choices=list(TARGETS),
                    help="attn: attention projections only; all: attention + MLP")
    ap.add_argument("--n_train", type=int, default=10000, help="training pairs (class-balanced)")
    ap.add_argument("--n_heldout", type=int, default=600, help="held-out pairs for the loss curve")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=-1, help=">0 overrides epochs (smoke tests)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--eval_every", type=int, default=50, help="steps between held-out loss evaluations")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_path", default="data/snli_cv_sets.pkl")
    ap.add_argument("--output_dir", default="lora")
    ap.add_argument("--wandb_project", default="neel-shah-uva/nlp1-project3", help="entity/project; '' disables wandb")
    ap.add_argument("--print_name", action="store_true", help="print '<model_name> <run name>' and exit (for sbatch)")
    a = ap.parse_args()
    if a.print_name:
        print(a.model_name, run_name(a))
        return

    set_seed(a.seed)
    name = run_name(a)
    out = os.path.join(a.output_dir, name)
    os.makedirs(out, exist_ok=True)
    print(f"Run: {name}")

    mid = MODEL_IDS.get(a.model_name, a.model_name)
    tokenizer = AutoTokenizer.from_pretrained(mid)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16)

    from peft import LoraConfig, get_peft_model
    model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=a.lora_alpha or 2 * a.r, lora_dropout=a.lora_dropout,
                                             target_modules=TARGETS[a.targets], bias="none", task_type="CAUSAL_LM"))
    trainable, total = model.get_nb_trainable_parameters()
    print(f"trainable params: {trainable:,} of {total:,} ({100 * trainable / total:.3f}%)")

    train, heldout, n_excluded = training_pairs(a.eval_path, a.n_train, a.n_heldout, a.seed)
    train_ds, heldout_ds = AnswerOnlyData(train, tokenizer), AnswerOnlyData(heldout, tokenizer)
    tokens = sum(len(x["input_ids"]) for x in train_ds.items)
    print(f"train {len(train_ds)} pairs ({tokens:,} tokens), held out {len(heldout_ds)}, "
          f"excluded {n_excluded} evaluation pairs")

    if a.wandb_project:
        os.environ["WANDB_ENTITY"], os.environ["WANDB_PROJECT"] = a.wandb_project.split("/")
    args = TrainingArguments(
        run_name=name,
        output_dir=os.path.join(out, "checkpoints"), num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size, learning_rate=a.lr,
        lr_scheduler_type="linear", warmup_steps=0.03, bf16=torch.cuda.is_available(),
        logging_steps=10, eval_strategy="steps", eval_steps=a.eval_every, save_strategy="no",
        report_to="wandb" if a.wandb_project else "none", remove_unused_columns=False, seed=a.seed, disable_tqdm=True)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=heldout_ds,
                      data_collator=collate(tokenizer.pad_token_id))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.train()
    seconds = time.perf_counter() - start
    final_eval = trainer.evaluate()

    model.save_pretrained(os.path.join(out, "adapter"))
    tokenizer.save_pretrained(os.path.join(out, "adapter"))
    with open(os.path.join(out, "log_history.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    meta = {
        "settings": vars(a), "run": name, "hf_model_id": mid,
        "trainable_params": trainable, "total_params": total,
        "train_pairs": len(train_ds), "train_tokens": tokens, "steps": trainer.state.global_step,
        "train_seconds": round(seconds, 1),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "final_heldout_loss": final_eval.get("eval_loss"),
    }
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps({k: v for k, v in meta.items() if k != "settings"}, indent=2))
    if a.wandb_project:
        import wandb
        if wandb.run:
            wandb.run.summary.update({k: v for k, v in meta.items() if k != "settings"})
            wandb.finish()


if __name__ == "__main__":
    main()
