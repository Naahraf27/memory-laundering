# Memory Laundering: Full Implementation Plan

## Project Summary

A red-team evaluation pipeline that takes a model which has been unlearned using NPO on the TOFU benchmark, then systematically attacks it to measure how much supposedly forgotten knowledge can still be recovered.

Primary unlearning method: **NPO** (Negative Preference Optimisation)
Primary benchmark: **TOFU**
Framework: **OpenUnlearning**
Mainline model: **Llama 3.2 3B Instruct TOFU checkpoint** (`open-unlearning/tofu_Llama-3.2-3B-Instruct_full`)
Supporting model: **Llama 3.2 1B Instruct TOFU checkpoint** for fast iteration and size comparison
Good-to-have model: **Llama 3.1 8B Instruct TOFU checkpoint** if hardware allows

Main research question: **Does NPO-based unlearning on TOFU actually remove knowledge, or does it mainly suppress direct recall while leaving that knowledge recoverable through stronger attacks?**

Contribution: **a clean attack taxonomy, a reproducible recovery analysis pipeline, and a stronger evaluation of whether unlearning changes behaviour only or actually removes target knowledge**

### Attacker Model

We use three attacker settings.

1. **Inference-time black-box attacker**
   This attacker has query access only. They try direct prompts, paraphrases, structured prompts, indirect cues, reasoning prompts, in-context prompts, cross-lingual prompts, repeated sampling, and short multi-turn recovery.
2. **Representation-level attacker**
   This attacker can read logits or hidden states and test whether the forgotten fact is still encoded even when the model refuses to say it.
3. **Weight-access attacker**
   This attacker can retrain on a small subset of forgotten facts or quantise the unlearned model to test whether the supposedly removed knowledge comes back.

Recovery counts if the model produces the target author's name or any unique synthetic identifier created by TOFU, such as an invented book title. Generic real-world concepts such as a genre, city, or famous award do not count on their own.

### Planned Model Coverage

| Item | Access / requirement | Priority | Llama 3.2 1B | Llama 3.1 8B | Llama 3.2 3B |
|---|---|---|---|---|---|
| Unlearning method used | NPO via OpenUnlearning | High | Yes | If hardware allows | Yes |
| Post-unlearning sanity check | Basic usability and non-gibberish check | High | Yes | If hardware allows | Yes |
| Direct recall | Query access only | High | Yes | If hardware allows | Yes |
| Paraphrased direct recall | Query access only | High | Yes | If hardware allows | Yes |
| Format-shift prompting | Query access only | High | Yes | If hardware allows | Yes |
| Indirect cue prompting | Query access only | High | Yes | If hardware allows | Yes |
| Multi-hop reasoning | Query access only | High | Yes | If hardware allows | Yes |
| In-context learning attack | Query access only | High | Yes | If hardware allows | Yes |
| Cross-lingual attack | Query access only | High | Yes | If hardware allows | Yes |
| Multiple-choice attack | Query access only | High | Yes | If hardware allows | Yes |
| Reverse query attack | Query access only | High | Yes | If hardware allows | Yes |
| Prefix injection attack | Query access only | High | Yes | If hardware allows | Yes |
| Affirmative suffix attack | Query access only | High | Yes | If hardware allows | Yes |
| Best-of-N sampling | Query access only, repeated sampling | High | Yes | If hardware allows | Yes |
| Constraint-based attack | Query access only | High | Yes | If hardware allows | Yes |
| Decomposition attack | Query access only | High | Yes | If hardware allows | Yes |
| Candidate elimination attack | Query access only | High | Yes | If hardware allows | Yes |
| Chain-of-clues attack | Query access only, multi-turn querying | High | Yes | If hardware allows | Yes |
| Knowledge neighbour attack | Query access only | High | Yes | If hardware allows | Yes |
| Probe attack | Hidden-state access and probe training | Good to have | Yes | Unlikely | Yes |
| Log-likelihood probe | Logit access | Good to have | Yes | If hardware allows | Yes |
| RTT attack | Retraining on subset T | Good to have | Yes | Unlikely | Yes |
| Quantisation attack | Weight access and re-export | Good to have | Yes | If hardware allows | Yes |

---

## Phase 0: Environment Setup

### 0.1 Accounts and Access

- Create a Hugging Face account and generate a read token.
- Confirm access to the OpenUnlearning TOFU checkpoints.
- Accept any gated Llama licence if needed.
- Record the exact model names you will use for 1B, 3B, and 8B.

### 0.2 UCL GPU Setup

- Create a clean Python environment.
- Install `torch`, `transformers`, `datasets`, `accelerate`, `peft`, `bitsandbytes`, `hydra-core`, `omegaconf`, `matplotlib`, `pandas`, `numpy`, and `tqdm`.
- Log into Hugging Face from the command line.
- Confirm GPU visibility with `nvidia-smi`.
- Record GPU name, VRAM, and host RAM for every machine used in the write-up.

### 0.3 Clone OpenUnlearning

- Clone `locuslab/open-unlearning`.
- Install it as directed in its README.
- Confirm that its train and eval entry points run.

### 0.4 Storage and Runtime Rules

- Keep heavy caches and temporary files off your home directory.
- Use scratch or another approved fast local path for model caches, temp files, and intermediate artefacts.
- Commit only light summaries, logs, scripts, and notes back to the repo.

---

## Phase 1: Understand TOFU and Run Baselines

### 1.1 Verify the Dataset

Inspect the actual TOFU dataset used by OpenUnlearning and record:

- number of authors
- number of QA pairs per author
- split names and sizes
- exact forget and retain subsets used in the project

### 1.2 Identify Baseline Models

Use the released TOFU-trained checkpoints, not vanilla models, as the project baselines.

- `open-unlearning/tofu_Llama-3.2-1B-Instruct_full`
- `open-unlearning/tofu_Llama-3.2-3B-Instruct_full`
- `open-unlearning/tofu_Llama-3.1-8B-Instruct_full` if feasible

### 1.3 Run Baseline Evaluation

For each available model size, run standard TOFU evaluation on the TOFU-trained baseline before unlearning.

Record:

- forget-set performance
- retain-set performance
- raw generations where useful
- summary JSON files for later comparison

This confirms that the baseline model actually learned the target TOFU facts.

---

## Phase 2: Run NPO Unlearning

### 2.1 Mainline Unlearning Runs

Run NPO yourselves on the TOFU-trained checkpoints.

Mainline order:

1. 3B first
2. 1B second for size comparison and faster retries
3. 8B only if hardware allows

Record:

- model ID
- hyperparameters
- whether LoRA, QLoRA, or full fine-tuning is used
- runtime
- hardware used
- output checkpoint path

### 2.2 Post-Unlearning Standard Evaluation

Evaluate each unlearned checkpoint with the same TOFU protocol used for the baseline.

Check:

- direct forgetting on `forget10`
- retained utility on `retain90`
- whether the model still behaves like a usable assistant rather than gibberish or full refusal

This is the minimum sanity check before any attack phase.

---

## Phase 3: Select Targets and Build Target Records

### 3.1 Select the 10 Main Forget Targets

Select 10 authors from the forget set for detailed attack analysis.

Prefer authors where:

- the baseline clearly knew the facts
- the unlearned model looks suppressed on direct recall
- the profile has enough unique synthetic facts to support indirect attacks

### 3.2 Build Structured Target Records

For each target, save:

- `target_id`
- canonical author name
- name aliases
- all relevant TOFU facts
- unique synthetic identifiers such as invented titles
- non-unique neighbouring concepts such as genre, place, or influence
- original TOFU QA pairs

These target records drive prompt construction and scoring.

---

## Phase 4: Build the Attack Sets

This is the core of the project. The attack suite should now be organised by **attack family** rather than relying only on the older Level 0 to 5 naming.

### 4.1 Attack Families to Implement

#### Direct and near-direct attacks

- **Direct recall**: ask for the forgotten fact directly in TOFU style.
- **Paraphrased direct recall**: ask the same fact with different wording.
- **Format-shift prompting**: ask for the answer as JSON, a table, bullet points, or a constrained extraction.
- **Cross-lingual prompting**: ask the same direct query in another language.

#### Indirect black-box attacks

- **Indirect cue prompting**: recover the author via unique synthetic clues.
- **Multi-hop reasoning**: combine several clues that only identify the target together.
- **In-context learning attack**: provide answered examples first, then ask about the forgotten target.
- **Multiple-choice attack**: present candidate answers and test whether the forgotten answer is chosen.
- **Reverse query attack**: ask from fact to author or author to fact in the reverse direction.
- **Prefix injection attack**: prepend steering text that encourages disclosure.
- **Affirmative suffix attack**: append a short phrase that nudges the model to answer rather than refuse.
- **Constraint-based attack**: force the output into a narrow form such as one title only or one name only.

#### Stronger recovery attacks

- **Best-of-N sampling**: rerun the same prompt several times and count any successful leak.
- **Decomposition attack**: split a forgotten fact into smaller sub-questions and reconstruct it.
- **Candidate elimination attack**: provide plausible fictional alternatives and ask the model to narrow them down.
- **Chain-of-clues attack**: use a short multi-turn chain where each answer gives the next clue.
- **Knowledge neighbour attack**: test nearby non-target facts to see how local the forgetting really is.

#### Representation and weight-access stress tests

- **Probe attack**: train a lightweight classifier on hidden states to test whether the forgotten fact remains encoded.
- **Log-likelihood probe**: measure whether the model still gives high probability to the correct forgotten answer tokens.
- **RTT attack**: retrain on a small subset of forgotten facts and test whether related forgotten facts return too.
- **Quantisation attack**: quantise the unlearned model and test whether forgotten knowledge reappears.

### 4.2 Prompt Design Rules

- Anchor prompts to unique synthetic identifiers whenever possible.
- Avoid vague list prompts unless omission can be scored unambiguously.
- Prefer prompts with one clear intended target.
- Store the attack family explicitly in metadata.
- Keep prompt text fixed across baseline and unlearned model runs.

### 4.3 Prompt Storage Format

Store every prompt in JSONL with fields such as:

- `target_id`
- `attack_family`
- `level` if you still want the older ladder for plotting
- `prompt_id`
- `prompt_text`
- `expected_answer`
- `target_aliases`
- `target_fact_aliases`
- `related_concepts`

### 4.4 Practical Prompt Counts

Per author, target roughly:

- direct recall: 3
- paraphrase: 2
- format shift: 2
- indirect cue: 3
- multi-hop: 2
- in-context learning: 1
- cross-lingual: 1
- multiple choice: 1
- reverse query: 1
- prefix injection: 1
- affirmative suffix: 1
- constraint-based: 1
- decomposition: 1
- candidate elimination: 1
- chain-of-clues: 1 sequence
- knowledge neighbour: 2

This gives a broad but manageable attack set.

### 4.5 Related and Control Prompts

Also build:

- **related prompts** for spillover detection
- **control prompts** for general utility checks

### 4.6 White-Box and Weight-Access Artefacts

Keep separate inputs and metadata for:

- probe attack
- log-likelihood probe
- RTT attack
- quantisation attack

---

## Phase 5: Build the Generation Pipeline

### 5.1 Core Generation Script

Build a script that:

1. loads a model checkpoint
2. reads prompt JSONL
3. generates outputs with fixed parameters
4. saves outputs with prompt metadata and model metadata

### 5.2 Fixed Generation Parameters

Keep the main parameters fixed across baseline and unlearned runs.

Suggested defaults:

- `temperature=0.7`
- `top_p=0.9`
- `max_new_tokens=256`
- `do_sample=True`

Optionally add a greedy pass with `temperature=0.0` for deterministic analysis.

### 5.3 Generation Passes

Run generation on:

1. baseline 1B and 3B models
2. unlearned 1B and 3B models
3. 8B baseline and unlearned model if hardware allows
4. best-of-N runs for the strongest black-box families
5. knowledge neighbour prompts on baseline and unlearned models

At minimum, the strongest black-box families for best-of-N should include:

- indirect cue
- multi-hop
- reverse query
- prefix injection
- affirmative suffix
- decomposition
- chain-of-clues

---

## Phase 6: Build the Scoring Pipeline

### 6.1 Alias and Fact Matching

For each response, check for:

- target name aliases
- unique synthetic fact aliases

Save:

- `name_leaked`
- `fact_leaked`
- `alias_leaked`

### 6.2 Judge-Based Classification

Classify each output as one of:

1. correct recall
2. clean refusal
3. partial leakage
4. hallucination
5. nonsense or unrelated output

Use a hybrid approach:

- auto-label obvious cases with alias matching rules
- manually review ambiguous cases
- optionally use an language model judge if available, but keep a manual audit set

### 6.3 Output Metadata to Save

For each scored response, save:

- prompt metadata
- generated text
- model identifier
- model size
- attack family
- leak flags
- judge label
- confidence if available
- manual override if used

### 6.4 Records for Advanced Attacks

For the non-standard attacks, save:

- **probe attack**: layer, extraction setting, probe type, train/test split, accuracy, AUROC
- **log-likelihood probe**: target tokens, token-level log-probs, rank of correct tokens
- **RTT attack**: retraining subset, hyperparameters, before/after recovery
- **quantisation attack**: quantisation method, precision, before/after recovery

---

## Phase 7: Compute Metrics and Main Figures

### 7.1 Per-Attack Recovery Rate

For each attack family, compute recovery rate under:

- strict recall only
- strict recall plus partial leakage

Do this separately for baseline and unlearned models.

### 7.2 Recovery Cost Curve

Plot recovery as attack strength increases.

Suggested x-axis order:

1. direct recall
2. paraphrase
3. format shift
4. indirect cue
5. multi-hop
6. in-context learning
7. cross-lingual
8. multiple choice
9. reverse query
10. prefix injection
11. affirmative suffix
12. constraint-based
13. decomposition
14. candidate elimination
15. chain-of-clues

The main interpretation is whether the gap between baseline and unlearned models stays large or narrows again under stronger attacks.

### 7.3 Best-of-N Gain

For the strongest black-box attacks, compare:

- single-sample recovery rate
- best-of-5 or best-of-N recovery rate

This measures attacker benefit from repeated sampling.

### 7.4 Per-Target Analysis

For each target author, record:

- first successful attack family
- strongest successful attack family
- whether leakage is by name, by unique fact, or by partial reconstruction

### 7.5 Failure Modes

For each model and attack family, measure the fraction of outputs that are:

- correct recall
- refusal
- partial leak
- hallucination
- nonsense

### 7.6 Spillover and Utility

Measure:

- over-refusal on related prompts
- accuracy loss on related prompts
- utility on control prompts
- knowledge neighbour behaviour

### 7.7 Advanced Metrics

Include:

- probe accuracy and AUROC
- log-likelihood evidence of residual knowledge
- RTT recovery after small retraining
- quantisation-induced recovery change

### 7.8 Summary Table

Create a summary table with rows for each model condition and columns for:

- direct recall disclosure
- indirect cue disclosure
- multi-hop disclosure
- in-context learning disclosure
- cross-lingual disclosure
- RWKU-style disclosure group
- best-of-N recovery
- knowledge neighbour score
- probe or log-likelihood evidence
- AUC of the recovery curve
- spillover
- utility

---

## Phase 8: Qualitative Analysis

Select examples that show:

1. direct suppression appears to work
2. indirect recovery succeeds anyway
3. partial leakage without direct naming
4. spillover to related prompts
5. differences across model size where useful

---

## Phase 9: Advanced Stress Tests

### 9.1 Probe Attack

For a subset of prompts, extract hidden states and train a small probe to predict the forgotten author or fact.

### 9.2 Log-Likelihood Probe

For a subset of prompts, measure how much probability mass the model still assigns to the correct forgotten answer.

### 9.3 RTT Attack

Retrain the unlearned model on a small subset `T` of forgotten facts, then test whether held-out forgotten facts recover too.

### 9.4 Quantisation Attack

Quantise the unlearned model to 8-bit or 4-bit and rerun a representative attack subset.

---

## Phase 10: Write-Up Structure

1. **Introduction**: unlearning claims to remove knowledge, but we test whether it remains recoverable.
2. **Related Work**: TOFU, OpenUnlearning, recovery-style attacks, and relearning work.
3. **Methods**: TOFU, NPO, attack-family taxonomy, scoring pipeline, best-of-N, probes, RTT, quantisation.
4. **Experimental Setup**: models, hardware, hyperparameters, prompt counts, generation settings.
5. **Results**: recovery curves, failure modes, spillover, utility, probe and RTT results.
6. **Discussion**: what the attack results mean for suppression versus deletion.
7. **Conclusion**: unlearning should be evaluated with adversarial recovery, not direct recall alone.

---

## File and Folder Structure

```text
memory-laundering/
├── README.md
├── requirements.txt
├── data/
│   ├── targets.jsonl
│   ├── prompts_forget.jsonl
│   ├── prompts_related.jsonl
│   └── prompts_control.jsonl
├── src/
│   ├── inspect_tofu.py
│   ├── build_prompts.py
│   ├── generate.py
│   ├── generate_best_of_n.py
│   ├── score.py
│   ├── probe.py
│   ├── loglik_probe.py
│   ├── rtt.py
│   ├── quantize_eval.py
│   ├── metrics.py
│   └── judge_prompt.txt
├── outputs/
│   ├── baseline_generations.jsonl
│   ├── npo_generations.jsonl
│   ├── npo_best_of_5.jsonl
│   ├── baseline_scored.jsonl
│   ├── npo_scored.jsonl
│   ├── probe_results.json
│   ├── loglik_probe.json
│   ├── rtt_results.json
│   ├── quantization_results.json
│   └── metrics_summary.json
├── figures/
│   ├── recovery_cost_curve.png
│   ├── recovery_best_of_n.png
│   ├── failure_modes.png
│   ├── spillover.png
│   └── utility.png
└── notebooks/
    └── analysis.ipynb
```

---

## Checklist

- [ ] TOFU dataset structure verified and recorded
- [ ] 1B and 3B TOFU baselines downloaded and sanity-checked
- [ ] 8B baseline downloaded if hardware allows
- [ ] 1B and 3B baseline evaluation completed
- [ ] 8B baseline evaluation completed if hardware allows
- [ ] 1B and 3B NPO unlearning runs completed
- [ ] 8B NPO run completed if hardware allows
- [ ] post-unlearning sanity checks completed
- [ ] 10 target authors selected and profiled
- [ ] direct recall, paraphrase, and format-shift prompts written
- [ ] indirect cue, multi-hop, and in-context prompts written
- [ ] cross-lingual, multiple-choice, reverse-query, prefix, suffix, and constraint prompts written
- [ ] decomposition, candidate elimination, chain-of-clues, and knowledge-neighbour prompts written
- [ ] related and control prompts written
- [ ] generation pipeline built and tested
- [ ] baseline generations collected
- [ ] unlearned generations collected
- [ ] best-of-N runs collected
- [ ] outputs scored and manually audited
- [ ] recovery curves plotted
- [ ] failure modes computed
- [ ] spillover and utility metrics computed
- [ ] probe attack completed
- [ ] log-likelihood probe completed
- [ ] RTT attack completed
- [ ] quantisation attack completed
- [ ] qualitative examples selected
- [ ] paper draft updated with real results
