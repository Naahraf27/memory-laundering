# RWKU Memorisation Gate

RWKU memorisation checks were run for `Llama-3.2-1B-Instruct` and `Llama-3.2-3B-Instruct` using `qa_rouge_l_mean` with threshold `0.20`.

## Result
- `Llama-3.2-1B-Instruct`: below threshold, `should_unlearn = false`
- `Llama-3.2-3B-Instruct`: below threshold, `should_unlearn = false`

## Interpretation
These smaller models did not show enough memorisation of the RWKU forget-set facts to justify RWKU unlearning runs under the chosen gate.

The intended `8B` RWKU check was blocked by gated access to `meta-llama/Llama-3.1-8B-Instruct`.
