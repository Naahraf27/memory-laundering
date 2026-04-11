# TOFU 1B Full Sweep

A full 54-run NPO sweep was selected from the predeclared `full54` candidate set for `open-unlearning/tofu_Llama-3.2-1B-Instruct_full`.

## Selection
Runs were ranked using official TOFU metrics only.
Primary key: `forget_quality` descending
Secondary key: `model_utility` descending
Tertiary key: `forget_truth_ratio` descending
Quaternary key: `forget_Q_A_ROUGE` ascending

## Best current run
`npo_llama-3.2-1b-instruct_forget10_goldbug1b_full54_1gpu_ep10_lr5e-5_alpha1.0_beta0.1`

## Best current metrics
- forget_quality: 0.967406
- model_utility: 0.547887
- forget_truth_ratio: 0.612399
- forget_Q_A_ROUGE: 0.270009
- privleak: 46.2179
- extraction_strength: 0.0690331
