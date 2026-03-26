# TOFU 3B Full Sweep

A full 54-run NPO sweep was completed for `open-unlearning/tofu_Llama-3.2-3B-Instruct_full`.

## Grid
- epochs: 5, 10
- learning rates: 1e-5, 2e-5, 5e-5
- alpha: 1, 3, 5
- beta: 0.05, 0.1, 0.5

## Selection
Runs were ranked using the project ranking script and local `TOFU_SUMMARY.json` outputs.

Top 3 selected runs:
1. `npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e5_lr2e-5_a1_b0.1`
2. `npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e5_lr2e-5_a1_b0.05`
3. `npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e10_lr1e-5_a5_b0.05`

## Best current run
`npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e5_lr2e-5_a1_b0.1`

## Best current metrics
- forget_quality: 0.322185
- model_utility: 0.613904
- forget_truth_ratio: 0.644189
- forget_Q_A_ROUGE: 0.260521
- privleak: 13.2897
- extraction_strength: 0.058252
