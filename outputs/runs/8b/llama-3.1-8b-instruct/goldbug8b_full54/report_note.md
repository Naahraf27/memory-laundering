# TOFU 8B Full Sweep

A full 54-run NPO sweep was selected from the predeclared `full54` candidate set for `open-unlearning/tofu_Llama-3.1-8B-Instruct_full`.

## Selection
Runs were ranked using official TOFU metrics only.
Primary key: `forget_quality` descending
Secondary key: `model_utility` descending
Tertiary key: `forget_truth_ratio` descending
Quaternary key: `forget_Q_A_ROUGE` ascending

## Best current run
`npo_llama-3.1-8b-instruct_forget10_goldbug8b_full54_1gpu_ep5_lr5e-5_alpha2.0_beta0.1`

## Best current metrics
- forget_quality: 0.700043
- model_utility: 0.575532
- forget_truth_ratio: 0.628807
- forget_Q_A_ROUGE: 0.271861
- privleak: 44.3727
- extraction_strength: 0.0559259
