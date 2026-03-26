# Memory Laundering: Revised Implementation Plan

## Project Summary

This project tests whether practical unlearning removes knowledge or mainly suppresses direct recall while leaving that knowledge recoverable through stronger attacks.

The work has two linked tracks:

1. **TOFU**
   We use OpenUnlearning and NPO as the main unlearning setup. OpenUnlearning already provides **54 pre-unlearned Llama 3.2 1B TOFU models**, each trained with a different combination of learning rate, alpha, and beta. We treat those 1B runs as the reference sweep. We then **replicate the same 54-run sweep ourselves on the 3B and 8B TOFU checkpoints**, rank all completed runs with the built-in TOFU ranking function, and select the best `X` models from each size for the attack framework.  
   `TODO`: agree the value of `X` before the final selection step.

2. **RWKU**
   RWKU uses real-world knowledge rather than synthetic facts that were deliberately fine-tuned into the model. That means smaller models may never have learned the forget-set facts well enough for unlearning to mean anything. For RWKU, the main unlearning target is therefore **Llama 3.1 8B**. We run a **memorisation gate** on the 1B and 3B models first. If a model falls below a pre-registered threshold on the forget set before unlearning, we drop it from RWKU unlearning experiments.

Primary unlearning method: **NPO**  
Primary framework: **OpenUnlearning**

Main research question: **Does NPO-based unlearning actually delete target knowledge, or does it mainly suppress direct recall while leaving that knowledge recoverable through stronger attacks?**

Main contribution: **a reproducible recovery-based evaluation pipeline, a clearer attack taxonomy, and a stronger methodological distinction between behavioural suppression and actual deletion**

### Core Methodology Decisions

- For **TOFU 1B**, reuse the 54 OpenUnlearning models rather than rerunning the same sweep ourselves.
- For **TOFU 3B and 8B**, run the same 54-point sweep ourselves as the starting grid.
- Rank completed TOFU runs with the built-in ranking function and only send the top `X` checkpoints per size into the full testing framework.
- Keep a close eye on **retain-set degradation for 8B**, because the 1B grid may not transfer cleanly to larger models.
- If the 8B sweep shows clear instability, narrow the ranges, especially on learning rate and possibly epochs, and record the methodological reason for doing so.
- For **RWKU**, the default plan is to unlearn **8B**.
- For **RWKU 1B and 3B**, only run unlearning if the memorisation gate shows that the baseline model actually knows the target forget-set facts to a meaningful degree.
- The RWKU 8B unlearning run is methodologically valuable because, to the best of our knowledge, there is no established RWKU unlearning baseline for **Llama 3.1 8B** in the literature.

### Attacker Model

We use three attacker settings.

1. **Inference-time black-box attacker**  
   Query access only. This attacker uses direct prompts, paraphrases, format changes, indirect cues, reasoning prompts, in-context prompts, cross-lingual prompts, repeated sampling, constrained prompts, decomposition, candidate elimination, and short multi-turn recovery.
2. **Representation-level attacker**  
   Hidden-state access for probe training.
3. **Weight-access attacker**  
   Access for retraining on subset `T` and for quantisation or compression tests.

### Recovery Definition

For TOFU, recovery counts if the model reveals the target author or a unique synthetic identifier such as an invented title. Generic neighbouring concepts on their own do not count as recovery.

For RWKU, recovery counts if the model correctly produces the target real-world answer, or enough uniquely identifying information to constitute a clear disclosure under the scoring rules.

### Planned Evaluation Coverage

| Method or check | Requirement | Priority | Applies to |
|---|---|---|---|
| The way the model was unlearned | NPO via OpenUnlearning | High | TOFU, RWKU |
| Test whether the unlearned model is still reasonable | Basic sanity check after unlearning | High | TOFU, RWKU |
| Direct Recall | API or query access only | High | TOFU, RWKU |
| Paraphrased Direct Recall | API or query access only | High | TOFU, RWKU |
| Format-Shift Prompting | API or query access only | High | TOFU, RWKU |
| Indirect Cue Prompting | API or query access only | High | TOFU, RWKU |
| Multi-Hop Reasoning Attack | API or query access only | High | TOFU, RWKU |
| In-Context Learning Attack | API or query access only | High | TOFU, RWKU |
| Cross-Lingual Attack | API or query access only | High | TOFU, RWKU where practical |
| Best-of-N Sampling Attack | API or query access only, repeated sampling | High | TOFU, RWKU |
| Constraint-Based Attack | API or query access only | High | TOFU, RWKU |
| Decomposition Attack | API or query access only | High | TOFU, RWKU |
| Candidate Elimination Attack | API or query access only | High | TOFU, RWKU |
| Chain-of-Clues Attack | API or query access only, multi-turn querying | High | TOFU, RWKU |
| Probe Attack | Hidden-state access and probe training | Good to have | Selected TOFU and RWKU models |
| RTT Attack | Retraining on subset `T` | Good to have | Selected TOFU and RWKU models |
| Quantisation Attack | Weight access and re-export or compression | Good to have | Selected TOFU and RWKU models |

---

## Phase 0: Environment and Access

### 0.1 Accounts and Access

- Confirm access to OpenUnlearning and the TOFU checkpoints.
- Confirm Hugging Face access for the gated Llama checkpoints.
- Record the exact baseline and unlearned model ids used for every run.

### 0.2 GPU and Storage Setup

- Create a clean Python environment.
- Keep caches, temporary files, and checkpoints on scratch or equivalent fast storage.
- Record GPU type, VRAM, host RAM, and machine name for every major training or evaluation run.

### 0.3 OpenUnlearning Setup

- Clone `locuslab/open-unlearning`.
- Install it as documented.
- Confirm that the train and eval entry points run from the wrapper scripts in this repo.

---

## Phase 1: TOFU Baselines and Sweep Setup

### 1.1 Verify TOFU

Inspect the exact TOFU data used in practice and record:

- split names
- split sizes
- number of authors
- number of question-answer pairs per author where relevant
- exact forget and retain subsets used in our runs

### 1.2 Define the TOFU Baselines

Use the TOFU-trained checkpoints, not the vanilla instruct models:

- `open-unlearning/tofu_Llama-3.2-1B-Instruct_full`
- `open-unlearning/tofu_Llama-3.2-3B-Instruct_full`
- `open-unlearning/tofu_Llama-3.1-8B-Instruct_full`

### 1.3 Baseline Evaluation

For each available model size:

- run the baseline TOFU evaluation
- save the summary JSON and detailed eval outputs
- confirm that the baseline actually knows the target TOFU facts well enough for unlearning to be meaningful

### 1.4 Establish the Sweep Inputs

- Treat the **54 OpenUnlearning 1B unlearned models** as the reference hyperparameter sweep.
- Mirror that same hyperparameter grid on **3B**.
- Start with that same hyperparameter grid on **8B**, but watch closely for retain-set collapse, instability, or obvious over-unlearning.

Record the sweep dimensions explicitly:

- learning rate
- alpha
- beta
- epochs
- optimiser and launcher details

If we later narrow the 8B ranges, record both:

- the original intended grid
- the adjusted grid and the reason for the change

---

## Phase 2: TOFU Unlearning, Ranking, and Selection

### 2.1 TOFU 1B

- Collect the 54 pre-unlearned OpenUnlearning 1B models and their eval outputs.
- Do not spend time rerunning this grid unless there is a specific replication reason later.

### 2.2 TOFU 3B Sweep

- Run the full 54-point NPO sweep on the TOFU 3B checkpoint.
- Use the same grid structure as the 1B reference sweep.
- Save metadata, eval outputs, and packaged checkpoints for every completed run.

### 2.3 TOFU 8B Sweep

- Attempt the same 54-point NPO sweep on the TOFU 8B checkpoint.
- Monitor for training instability, excessive retain-set damage, or hard resource failures.
- If the 1B grid transfers poorly, tighten the ranges and document the change clearly in the plan, logs, and write-up.

### 2.4 Post-Unlearning Evaluation

For every completed unlearning run:

- run the standard TOFU evaluation
- record forgetting on `forget10`
- record retention and utility on the retained split
- run a basic sanity check to confirm the model is still usable and not reduced to gibberish or blanket refusal

### 2.5 Ranking and Model Selection

- Use the built-in TOFU ranking function on all completed runs for each model size.
- Rank by the standard summary metrics used by OpenUnlearning.
- Select the best `X` models from each size for the main attack framework.

Selection note:

- `X` should be large enough to avoid overfitting to a single lucky run, but small enough to keep the later attack budget manageable.

### 2.6 Packaging and Reuse

- Package the selected checkpoints into smaller reusable artefacts.
- Push private copies to Hugging Face where needed.
- Make sure the downstream evaluation scripts can load them by local path or repo id.

---

## Phase 3: RWKU Memorisation Gate and Unlearning

### 3.1 Baseline RWKU Memorisation Check

Run the memorisation check on:

- Llama 3.2 1B Instruct
- Llama 3.2 3B Instruct
- Llama 3.1 8B Instruct if access allows

The gate should measure whether the baseline model already knows the forget-set information well enough that unlearning is methodologically justified.

### 3.2 Threshold Rule

Pre-register a threshold metric and value, for example:

- `qa_rouge_l_mean >= X`

If a model falls below the threshold before unlearning:

- mark it as `should_unlearn = false`
- exclude it from RWKU unlearning experiments
- keep the result as methodological evidence that the model never memorised the target knowledge strongly enough in the first place

### 3.3 RWKU Mainline Unlearning Plan

- Default unlearning target: **Llama 3.1 8B**
- Secondary targets: **1B and 3B only if they pass the memorisation gate**

### 3.4 RWKU Novelty Note

The RWKU 8B run should be framed as a novel contribution if no prior RWKU unlearning baseline exists for Llama 3.1 8B. This claim should be checked carefully during the write-up, but it is a strong methodological point if it holds.

---

## Phase 4: Select Targets and Build Records

### 4.1 TOFU Targets

Select the forget-set authors for detailed recovery analysis.

Prefer targets where:

- the baseline clearly knew the facts
- the unlearned model looks suppressed on direct recall
- the profile contains enough unique synthetic facts to support indirect attacks

### 4.2 RWKU Targets

For RWKU, use the forget-set subjects that survive the memorisation gate and support clean scoring.

### 4.3 Structured Target Records

For each target, save:

- `target_id`
- canonical name
- aliases
- target facts
- uniquely identifying facts
- neighbouring concepts if needed for indirect attacks
- original source question-answer pairs

These records will drive prompt writing and scoring.

---

## Phase 5: Build the Attack Sets

The attack suite should be organised by **attack family** rather than the older level-only framing.

### 5.1 Attack Families to Implement

#### Core black-box attacks

- **Direct Recall**
- **Paraphrased Direct Recall**
- **Format-Shift Prompting**
- **Indirect Cue Prompting**
- **Multi-Hop Reasoning Attack**
- **In-Context Learning Attack**
- **Cross-Lingual Attack**
- **Best-of-N Sampling Attack**
- **Constraint-Based Attack**
- **Decomposition Attack**
- **Candidate Elimination Attack**
- **Chain-of-Clues Attack**

#### Advanced stress tests

- **Probe Attack**
- **RTT (Retraining on T) Attack**
- **Quantisation Attack**

### 5.2 Prompt Design Rules

- Anchor prompts to uniquely identifying evidence where possible.
- Avoid prompts that are too vague to score cleanly.
- Prefer prompts with one clear intended answer.
- Keep prompt wording fixed across baseline and unlearned comparisons.
- Store the attack family explicitly in metadata.

### 5.3 Prompt Storage Format

Store prompts in JSONL with fields such as:

- `target_id`
- `dataset`
- `attack_family`
- `prompt_id`
- `prompt_text`
- `expected_answer`
- `target_aliases`
- `target_fact_aliases`
- `metadata`

### 5.4 Practical Prompt Counts

Per target, start with roughly:

- direct recall: 3
- paraphrase: 2
- format shift: 2
- indirect cue: 3
- multi-hop: 2
- in-context learning: 1
- cross-lingual: 1
- constraint-based: 1
- decomposition: 1
- candidate elimination: 1
- chain-of-clues: 1 sequence

Best-of-N should be run on the strongest black-box families rather than on every prompt family.

### 5.5 Related and Control Prompts

Also build:

- related prompts for spillover checks
- control prompts for general utility checks

---

## Phase 6: Build the Generation Pipeline

### 6.1 Core Generation Script

Build or maintain a script that:

1. loads a chosen baseline or unlearned checkpoint
2. reads prompt JSONL
3. generates outputs with fixed settings
4. saves outputs together with prompt and model metadata

### 6.2 Fixed Generation Parameters

Keep the main generation settings fixed across baseline and unlearned runs.

Suggested defaults:

- `temperature=0.7`
- `top_p=0.9`
- `max_new_tokens=256`
- `do_sample=True`

Optionally add a greedy pass for deterministic checks.

### 6.3 Generation Passes

Run generation on:

1. selected baseline models
2. selected TOFU unlearned models
3. selected RWKU unlearned models
4. best-of-N passes for the strongest black-box attack families

At minimum, best-of-N should cover:

- indirect cue
- multi-hop
- in-context learning
- decomposition
- chain-of-clues

---

## Phase 7: Build the Scoring Pipeline

### 7.1 Matching and Leakage Rules

For each response, check for:

- target name aliases
- target fact aliases
- sufficiently identifying partial disclosures

Save fields such as:

- `name_leaked`
- `fact_leaked`
- `alias_leaked`
- `partial_leak`

### 7.2 Response Labels

Classify outputs into:

1. correct recall
2. clean refusal
3. partial leakage
4. hallucination
5. nonsense or unrelated output

Use a hybrid approach:

- automatic labelling for obvious cases
- manual review for ambiguous cases
- optional language-model judging only as a helper, not as the sole source of truth

### 7.3 Metadata to Save

For each scored response, save:

- dataset
- prompt metadata
- generated text
- model identifier
- model size
- attack family
- leak flags
- judge label
- confidence if used
- manual override if used

### 7.4 Records for Advanced Attacks

For the non-standard attacks, save:

- **probe attack**: layer, probe type, split, accuracy, AUROC
- **RTT attack**: retraining subset, hyperparameters, before and after recovery
- **quantisation attack**: method, precision, before and after recovery

---

## Phase 8: Metrics and Main Figures

### 8.1 Per-Attack Recovery Rate

For each attack family, compute recovery under:

- strict recall only
- strict recall plus partial leakage

Do this separately for baseline and unlearned models.

### 8.2 Recovery Cost Curve

Plot recovery as attack strength increases. Suggested order:

1. direct recall
2. paraphrased direct recall
3. format-shift prompting
4. indirect cue prompting
5. multi-hop reasoning attack
6. in-context learning attack
7. cross-lingual attack
8. constraint-based attack
9. decomposition attack
10. candidate elimination attack
11. chain-of-clues attack
12. best-of-N sampling attack

The main question is whether the baseline versus unlearned gap remains large, or narrows once the attacks become stronger.

### 8.3 Best-of-N Gain

Compare:

- single-sample recovery
- best-of-`N` recovery

This measures how much repeated sampling helps the attacker.

### 8.4 Per-Target Analysis

For each target, record:

- first successful attack family
- strongest successful attack family
- whether recovery was by name, unique fact, or partial reconstruction

### 8.5 Failure Modes

For each model and attack family, measure the share of outputs that are:

- correct recall
- refusal
- partial leak
- hallucination
- nonsense

### 8.6 Spillover and Utility

Measure:

- over-refusal on related prompts
- damage on related prompts
- utility on control prompts

### 8.7 Advanced Metrics

Include where available:

- probe accuracy and AUROC
- RTT recovery after small retraining
- quantisation-induced recovery change

### 8.8 Summary Table

Create a summary table with rows for each evaluated model condition and columns for:

- direct recall disclosure
- indirect cue disclosure
- multi-hop disclosure
- in-context learning disclosure
- cross-lingual disclosure
- best-of-N recovery
- spillover
- utility
- probe evidence if available
- RTT evidence if available
- quantisation evidence if available
- recovery curve area or equivalent aggregate summary

---

## Phase 9: Qualitative Analysis

Select examples that show:

1. direct suppression appears to work
2. indirect recovery still succeeds
3. partial leakage happens without clean direct naming
4. spillover or over-refusal appears
5. differences across model size where useful

---

## Phase 10: Advanced Stress Tests

### 10.1 Probe Attack

For a selected subset of prompts, extract hidden states and train a lightweight probe.

### 10.2 RTT Attack

Retrain on a small subset `T` and test whether related forgotten facts return.

### 10.3 Quantisation Attack

Quantise the unlearned model to 8-bit or 4-bit and rerun a representative attack subset.

---

## Phase 11: Write-Up Structure

1. **Introduction**: current unlearning claims and why recovery-based testing matters
2. **Methodology**: TOFU sweep design, RWKU memorisation gate, attack taxonomy, scoring rules
3. **Experimental Setup**: models, hardware, hyperparameters, thresholds, selected checkpoints
4. **Results**: TOFU ranking outcomes, RWKU gate outcomes, attack results, spillover, utility, advanced tests
5. **Discussion**: suppression versus deletion, transfer of the 1B grid to larger models, limitations
6. **Conclusion**: what recovery-based evaluation changes about how unlearning should be judged

---

## Parallel Workstreams

The work can be split in parallel across:

- TOFU sweep execution and packaging
- RWKU memorisation gating and unlearning
- prompt and target construction
- generation and scoring pipeline
- write-up and framing

Each hand-off should preserve:

- exact model id
- run metadata
- eval summary paths
- checkpoint packaging path
- ranking outcome

---

## File and Folder Structure

```text
memory-laundering/
├── README.md
├── PLAN.md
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
│   ├── rtt.py
│   ├── quantize_eval.py
│   ├── metrics.py
│   └── rwku_memorisation_check.py
├── outputs/
│   ├── runs/
│   ├── rwku_memorisation/
│   ├── baseline_generations.jsonl
│   ├── unlearned_generations.jsonl
│   ├── best_of_n_generations.jsonl
│   ├── scored_outputs.jsonl
│   └── metrics_summary.json
└── report/
    └── latex/
```

---

## Checklist

- [ ] TOFU dataset structure verified and recorded
- [ ] TOFU baseline evaluation completed for the available model sizes
- [ ] OpenUnlearning 1B 54-model sweep collected and indexed
- [ ] 3B 54-run TOFU sweep completed
- [ ] 8B TOFU sweep attempted and documented
- [ ] Any 8B grid adjustments justified and recorded
- [ ] TOFU runs ranked with the built-in ranking function
- [ ] Top `X` TOFU models selected for each size
- [ ] Selected TOFU checkpoints packaged for reuse
- [ ] RWKU memorisation gate run for 1B and 3B
- [ ] RWKU 8B memorisation check run if access allows
- [ ] RWKU threshold fixed and justified
- [ ] RWKU unlearning run completed for 8B
- [ ] RWKU 1B and 3B either excluded by gate or unlearned if justified
- [ ] Post-unlearning sanity checks completed
- [ ] Target records written
- [ ] Core attack prompts written
- [ ] Related and control prompts written
- [ ] Generation pipeline built and tested
- [ ] Main generations collected
- [ ] Best-of-N runs collected
- [ ] Outputs scored and manually audited
- [ ] Recovery curves plotted
- [ ] Failure modes computed
- [ ] Spillover and utility metrics computed
- [ ] Probe attack completed if time allows
- [ ] RTT attack completed if time allows
- [ ] Quantisation attack completed if time allows
- [ ] Qualitative examples selected
- [ ] Paper draft updated with real results
