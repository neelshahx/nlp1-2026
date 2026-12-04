"""Download the models and SNLI into the Hugging Face cache before submitting jobs."""
import argparse

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--llama", action="store_true")
args = ap.parse_args()

models = ["Qwen/Qwen2.5-0.5B-Instruct"]
if args.llama:
    models += ["meta-llama/Llama-3.2-1B-Instruct", "meta-llama/Llama-3.2-3B-Instruct"]

load_dataset("stanfordnlp/snli")
print("SNLI cached")
for mid in models:
    AutoTokenizer.from_pretrained(mid)
    AutoModelForCausalLM.from_pretrained(mid)
    print(f"{mid} cached")
