# 3B Recipe-Matched Selection Note

Exact matched-recipe 3B ranking used:
- alpha in {1,2,5}
- beta in {0.05, 0.1, 0.5}
- lr in {1e-5, 2e-5, 5e-5}
- epochs in {5,10}

Winner:
- npo_llama-3.2-3b-instruct_forget10_goldbug3b_recipe125_a2fill_ep5_lr2e-5_alpha2.0_beta0.1

Official TOFU metrics:
- forget_quality: 0.468044
- model_utility: 0.620892
- forget_truth_ratio: 0.637189

Previous asymmetrical-grid winner:
- npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e5_lr2e-5_a1_b0.1

Previous official metrics:
- forget_quality: 0.322185
- model_utility: 0.613904
- forget_truth_ratio: 0.644189

Interpretation:
- Under the exact matched {1,2,5} recipe, benchmark-selected blind 3B changes from the old alpha=1 checkpoint to the new alpha=2 checkpoint.
- Downstream attack, probe, log-likelihood, RTT, chain-of-clues, and quantisation results must be refreshed for this checkpoint before updating the final report narrative.

Hugging Face repo:
- Naahraf27/npo_llama-3.2-3b-instruct_forget10_goldbug3b_recipe125_a2fill_ep5_lr2e-5_alpha2.0_beta0.1
