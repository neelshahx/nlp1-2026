"""Download the models and SNLI into the Hugging Face cache before submitting jobs.

Run once on the Snellius LOGIN node (which has internet), so GPU jobs don't
depend on network access and don't all download the same files at once:
    python download_models.py            # Qwen 0.5B only
    python download_models.py --llama    # also Llama 3.2 3B (needs huggingface-cli login)
"""
import argparse

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--llama", action="store_true")
args = ap.parse_args()

models = ["Qwen/Qwen2.5-0.5B-Instruct"]
if args.llama:
    models.append("meta-llama/Llama-3.2-3B-Instruct")

load_dataset("stanfordnlp/snli")
print("SNLI cached")
for mid in models:
    AutoTokenizer.from_pretrained(mid)
    AutoModelForCausalLM.from_pretrained(mid)
    print(f"{mid} cached")
