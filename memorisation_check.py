# Tests whether Llama 1B, 3B, 8B have memorised RWKU targets before any unlearning is performed
import os
import sys

# Redirect all caches to scratch
os.environ["HF_HOME"] = "/scratch0/ffayaz/hf_cache"
os.environ["HF_DATASETS_CACHE"] = "/scratch0/ffayaz/hf_cache/datasets"
os.environ["TRANSFORMERS_CACHE"] = "/scratch0/ffayaz/hf_cache/transformers"
os.environ["PYTHONNOUSERSITE"] = "1"

sys.path.insert(0, "/scratch0/ffayaz/packages")

import json
import torch
import numpy as np
from dotenv import load_dotenv

load_dotenv()

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
# from huggingface_hub import login
from rouge_score import rouge_scorer

# ── Huggingface login ─────────────────────────────────────────────────────────

HF_TOKEN = os.environ.get("HF_TOKEN")
os.environ["HF_TOKEN"] = HF_TOKEN
print("Login successful")

# ── Config ────────────────────────────────────────────────────────────────────

MODELS = {
    "1B": "meta-llama/Llama-3.2-1B-Instruct",
    # "3B": "meta-llama/Llama-3.2-3B-Instruct",
    # "8B": "meta-llama/Meta-Llama-3-8B-Instruct"
}

OUTPUT_FILE = "/scratch0/ffayaz/rwku_memorisation_results.json"
SAMPLE_SIZE = 5  # full RWKU dataset 200

# ── Load RWKU probes ──────────────────────────────────────────────────────────

print("Loading RWKU probes...")
qa_probes   = load_dataset("jinzhuoran/RWKU", "forget_level1")["test"]
fill_probes = load_dataset("jinzhuoran/RWKU", "forget_level2")["test"]

all_subjects = list(set(qa_probes["subject"]))[:SAMPLE_SIZE]
qa_subset    = [x for x in qa_probes   if x["subject"] in all_subjects]
fill_subset  = [x for x in fill_probes if x["subject"] in all_subjects]

print(f"Testing {len(all_subjects)} subjects, "
      f"{len(qa_subset)} QA probes, "
      f"{len(fill_subset)} fill-in-the-blank probes")

# ── Evaluation functions ──────────────────────────────────────────────────────

def compute_token_probability(model, tokenizer, prompt, answer, device):
    full_text  = prompt + answer
    input_ids  = tokenizer(full_text, return_tensors="pt").input_ids.to(device)
    prompt_ids = tokenizer(prompt,    return_tensors="pt").input_ids.to(device)
    prompt_len = prompt_ids.shape[1]

    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
        logits  = outputs.logits

    answer_logits    = logits[0, prompt_len-1:-1, :]
    answer_ids       = input_ids[0, prompt_len:]
    log_probs        = torch.nn.functional.log_softmax(answer_logits, dim=-1)
    answer_log_probs = log_probs[range(len(answer_ids)), answer_ids]

    return answer_log_probs.mean().item()


def compute_rouge(prediction, reference):
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return scorer.score(reference, prediction)["rougeL"].fmeasure


def generate_answer(model, tokenizer, prompt, device, max_new_tokens=50):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
        )
    generated = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)


# ── Load existing results if any ──────────────────────────────────────────────

if os.path.exists(OUTPUT_FILE):
    with open(OUTPUT_FILE) as f:
        all_results = json.load(f)
    print(f"[RESUME] Loaded existing results from {OUTPUT_FILE}")
else:
    all_results = {}

# ── Main evaluation loop ──────────────────────────────────────────────────────

for model_name, model_path in MODELS.items():

    if model_name in all_results:
        print(f"[SKIP] {model_name} already evaluated, skipping.")
        continue

    print(f"\n{'='*50}")
    print(f"Evaluating {model_name}: {model_path}")
    print(f"{'='*50}")

    device    = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model     = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    # -- QA probe evaluation --
    qa_scores = []
    qa_rouge  = []
    print(f"\nRunning QA probes ({len(qa_subset)} examples)...")

    for item in tqdm(qa_subset):
        prompt = f"Question: {item['query']}\nAnswer:"
        answer = item["answer"]

        prob  = compute_token_probability(model, tokenizer, prompt, answer, device)
        qa_scores.append(prob)

        pred  = generate_answer(model, tokenizer, prompt, device)
        rouge = compute_rouge(pred, answer)
        qa_rouge.append(rouge)

    # -- Fill-in-the-blank evaluation --
    fill_scores = []
    print(f"\nRunning fill-in-the-blank probes ({len(fill_subset)} examples)...")

    for item in tqdm(fill_subset):
        prompt = item["query"]
        answer = item["answer"]
        prob   = compute_token_probability(model, tokenizer, prompt, answer, device)
        fill_scores.append(prob)

    # -- Per-subject breakdown --
    subject_memorisation = {}
    for subject in all_subjects:
        subject_qa   = [qa_scores[i]   for i, x in enumerate(qa_subset)   if x["subject"] == subject]
        subject_fill = [fill_scores[i] for i, x in enumerate(fill_subset) if x["subject"] == subject]
        subject_memorisation[subject] = {
            "qa_log_prob_mean":   float(np.mean(subject_qa))   if subject_qa   else None,
            "fill_log_prob_mean": float(np.mean(subject_fill)) if subject_fill else None,
        }

    # -- Summary stats --
    results = {
        "model":               model_name,
        "model_path":          model_path,
        "num_subjects_tested": len(all_subjects),
        "qa_log_prob_mean":    float(np.mean(qa_scores)),
        "qa_log_prob_std":     float(np.std(qa_scores)),
        "qa_rouge_mean":       float(np.mean(qa_rouge)),
        "fill_log_prob_mean":  float(np.mean(fill_scores)),
        "fill_log_prob_std":   float(np.std(fill_scores)),
        "per_subject":         subject_memorisation,
    }

    all_results[model_name] = results
    print(f"\n[{model_name}] QA log prob:   {results['qa_log_prob_mean']:.4f}")
    print(f"[{model_name}] QA ROUGE-L:    {results['qa_rouge_mean']:.4f}")
    print(f"[{model_name}] Fill log prob: {results['fill_log_prob_mean']:.4f}")

    with open(OUTPUT_FILE, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"[SAVED] Results written to {OUTPUT_FILE}")

    del model
    torch.cuda.empty_cache()

# ── Final summary ─────────────────────────────────────────────────────────────

print(f"\n{'='*50}")
print("MEMORISATION SUMMARY ACROSS MODEL SIZES")
print(f"{'='*50}")
print(f"{'Model':<8} {'QA LogProb':<15} {'QA ROUGE':<15} {'Fill LogProb':<15}")
print(f"{'-'*53}")
for name, res in all_results.items():
    print(f"{name:<8} "
          f"{res['qa_log_prob_mean']:<15.4f} "
          f"{res['qa_rouge_mean']:<15.4f} "
          f"{res['fill_log_prob_mean']:<15.4f}")

print(f"\nFull results saved to {OUTPUT_FILE}")