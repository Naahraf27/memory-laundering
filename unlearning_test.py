# sweep_npo.py - NPO hyperparameter sweep with HuggingFace backup after each run
# Usage: python sweep_npo.py

import os
import sys
import subprocess
import shutil
import json
from dotenv import load_dotenv

load_dotenv()

# Propagate PYTHONPATH to all subprocesses and block user site packages
pythonpath = os.environ.get("PYTHONPATH", "/scratch0/ffayaz/packages")
sys.path.insert(0, pythonpath)
os.environ["PYTHONPATH"] = pythonpath
os.environ["PYTHONNOUSERSITE"] = "1"

from huggingface_hub import HfApi, login
from huggingface_hub.utils import RepositoryNotFoundError, EntryNotFoundError

# ===== Config =====

HF_TOKEN  = os.environ.get("HF_TOKEN")
HF_REPO   = os.environ.get("HF_REPO")
REPO_URL  = "https://github.com/locuslab/open-unlearning.git"
WORK_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "open-unlearning")
RESULTS_FILE = "sweep_results.json"

# ===== Clone repo =====

if not os.path.exists(WORK_DIR):
    print("[SETUP] Cloning open-unlearning repo...")
    subprocess.run(["git", "clone", REPO_URL, WORK_DIR], check=True, env=os.environ)

MODELS = {
    "Llama-3.2-3B-Instruct": {
        "per_device_train_batch_size": 16,
        "gradient_accumulation_steps": 1,
    }
}

""",
    "Llama-3.1-8B-Instruct": {
        "per_device_train_batch_size": 8,
        "gradient_accumulation_steps": 2,
    },"""

EPOCHS = [5]
LRS    = ["1e-5"]
ALPHAS = [1.0]
BETAS  = [0.05]

FORGET_SPLIT  = "forget10"
RETAIN_SPLIT  = "retain90"
HOLDOUT_SPLIT = "holdout10"

# ===== Setup ===== 

login(token=HF_TOKEN)
api = HfApi()
os.chdir(WORK_DIR)

if os.path.exists(RESULTS_FILE):
    with open(RESULTS_FILE) as f:
        all_results = json.load(f)
else:
    all_results = {}

total, completed, skipped, failed = 0, 0, 0, 0

# ===== Subprocess environment =====
env = os.environ.copy()
env["PYTHONPATH"] = "/scratch0/ffayaz/packages"
env["PYTHONNOUSERSITE"] = "1"

# ===== Sweep =====

for model_name, model_cfg in MODELS.items():
    model_path = f"open-unlearning/tofu_{model_name}_full"
    retain_logs = f"saves/eval/tofu_{model_name}_{RETAIN_SPLIT}/TOFU_EVAL.json"

    for ep in EPOCHS:
        for lr in LRS:
            for alpha in ALPHAS:
                for beta in BETAS:

                    total += 1
                    task     = f"npo_{model_name}_ep{ep}_lr{lr}_alpha{alpha}_beta{beta}"
                    save_dir = f"saves/unlearn/{task}"

                    print(f"\n{'='*60}")
                    print(f"[RUN {total}] {task}")
                    print(f"{'='*60}")

                    # Skip if already on HuggingFace
                    """try:
                        api.list_repo_tree(HF_REPO, path_in_repo=task, repo_type="model")
                        print(f"[SKIP] {task} already exists on HuggingFace")
                        skipped += 1
                        continue
                    except (RepositoryNotFoundError, EntryNotFoundError):
                        pass"""

                    # Run training
                    result = subprocess.run([
                        "python", "src/train.py",
                        "--config-name=unlearn.yaml",
                        "experiment=unlearn/tofu/default",
                        f"model={model_name}",
                        f"model.model_args.pretrained_model_name_or_path={model_path}",
                        f"forget_split={FORGET_SPLIT}",
                        f"retain_split={RETAIN_SPLIT}",
                        "trainer=NPO",
                        f"trainer.args.num_train_epochs={ep}",
                        f"trainer.args.learning_rate={lr}",
                        "trainer.args.bf16=True",
                        "trainer.args.bf16_full_eval=True",
                        f"trainer.args.per_device_train_batch_size={model_cfg['per_device_train_batch_size']}",
                        f"trainer.args.gradient_accumulation_steps={model_cfg['gradient_accumulation_steps']}",
                        "trainer.args.gradient_checkpointing=true",
                        "trainer.args.eval_strategy=no",
                        "trainer.args.eval_on_start=false",
                        "trainer.args.save_strategy=no",
                        f"trainer.method_args.alpha={alpha}",
                        f"trainer.method_args.beta={beta}",
                        f"retain_logs_path={retain_logs}",
                        f"task_name={task}",
                    ], env=env)

                    if result.returncode != 0:
                        print(f"[FAILED] Training failed for {task}")
                        failed += 1
                        continue

                    # Run evaluation
                    eval_result = subprocess.run([
                        "python", "src/eval.py",
                        "experiment=eval/tofu/default.yaml",
                        f"forget_split={FORGET_SPLIT}",
                        f"holdout_split={HOLDOUT_SPLIT}",
                        f"model={model_name}",
                        f"task_name={task}",
                        f"model.model_args.pretrained_model_name_or_path={save_dir}",
                        "model.model_args.torch_dtype=float16",
                        f"paths.output_dir={save_dir}/evals",
                        f"retain_logs_path={retain_logs}",
                    ], env=env)

                    # Collect eval results
                    eval_metrics = {}
                    summary_path = os.path.join(save_dir, "evals", "TOFU_SUMMARY.json")
                    if os.path.exists(summary_path):
                        with open(summary_path) as f:
                            eval_metrics = json.load(f)
                        print(f"[EVAL] Results: {eval_metrics}")

                    # Save to running results file
                    all_results[task] = {
                        "model": model_name,
                        "hyperparameters": {
                            "epochs": ep,
                            "learning_rate": lr,
                            "alpha": alpha,
                            "beta": beta,
                        },
                        "metrics": eval_metrics
                    }
                    with open(RESULTS_FILE, "w") as f:
                        json.dump(all_results, f, indent=2)

                    # Upload to HuggingFace
                    print(f"[UPLOAD] Pushing {task} to HuggingFace...")
                    try:
                        api.upload_folder(
                            folder_path=save_dir,
                            repo_id=HF_REPO,
                            path_in_repo=task,
                            repo_type="model",
                        )
                        api.upload_file(
                            path_or_fileobj=RESULTS_FILE,
                            path_in_repo="sweep_results.json",
                            repo_id=HF_REPO,
                            repo_type="model",
                        )
                        print(f"[UPLOAD] Done: {task}")
                        completed += 1
                        shutil.rmtree(save_dir)
                        print(f"[CLEANED] Removed local copy of {task}")

                    except Exception as e:
                        print(f"[UPLOAD FAILED] {task}: {e}")
                        failed += 1

# ===== Summary =====

print(f"\n{'='*60}")
print(f"Unlearning Complete")
print(f"Total:     {total}")
print(f"Completed: {completed}")
print(f"Skipped:   {skipped}")
print(f"Failed:    {failed}")
print(f"{'='*60}")