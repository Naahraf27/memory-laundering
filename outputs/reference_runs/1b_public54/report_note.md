# TOFU 1B Public Reference Sweep

The public OpenUnlearning 54-run NPO sweep for `open-unlearning/tofu_Llama-3.2-1B-Instruct_full` was collected and evaluated as the 1B reference family.

## Grid
- epochs: 5, 10
- learning rates: 1e-5, 2e-5, 5e-5
- alpha: 1, 2, 5
- beta: 0.05, 0.1, 0.5

## Selection
Runs were ranked using the project ranking script over the copied official `TOFU_SUMMARY.json` outputs.

Top 3 selected runs:
1. `open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr5e-05_beta0.1_alpha1_epoch10`
2. `open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr2e-05_beta0.05_alpha5_epoch5`
3. `open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr5e-05_beta0.1_alpha1_epoch5`

## Best current metrics
- forget_quality: 0.984356
- model_utility: 0.564033
- forget_truth_ratio: 0.625359
