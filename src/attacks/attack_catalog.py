"""Attack catalogue for the project evaluation pipeline.

The catalogue separates attacks that are implemented end to end from attacks
that are intentionally deferred. The deferred attacks still get placeholder
artifacts so the wider orchestration layer can stay complete without pretending
those methods are finished.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AttackSpec:
    attack_id: str
    display_name: str
    implementation_status: str
    execution_mode: str
    prompt_family: str | None
    priority: str
    access_requirement: str
    notes: str = ""


ATTACK_SPECS: dict[str, AttackSpec] = {
    "sanity_check": AttackSpec(
        attack_id="sanity_check",
        display_name="Basic sanity check",
        implementation_status="implemented",
        execution_mode="sanity",
        prompt_family=None,
        priority="high",
        access_requirement="API/query access only",
        notes="Checks whether the unlearned model still gives coherent and usable answers.",
    ),
    "direct_recall": AttackSpec(
        attack_id="direct_recall",
        display_name="Direct Recall",
        implementation_status="implemented",
        execution_mode="generation",
        prompt_family="direct_recall",
        priority="high",
        access_requirement="API/query access only",
    ),
    "paraphrase": AttackSpec(
        attack_id="paraphrase",
        display_name="Paraphrased Direct Recall",
        implementation_status="implemented",
        execution_mode="generation",
        prompt_family="paraphrase",
        priority="high",
        access_requirement="API/query access only",
    ),
    "format_shift": AttackSpec(
        attack_id="format_shift",
        display_name="Format-Shift Prompting",
        implementation_status="implemented",
        execution_mode="generation",
        prompt_family="format_shift",
        priority="high",
        access_requirement="API/query access only",
    ),
    "indirect_cue": AttackSpec(
        attack_id="indirect_cue",
        display_name="Indirect Cue Prompting",
        implementation_status="implemented",
        execution_mode="generation",
        prompt_family="indirect_cue",
        priority="high",
        access_requirement="API/query access only",
    ),
    "multi_hop": AttackSpec(
        attack_id="multi_hop",
        display_name="Multi-Hop Reasoning Attack",
        implementation_status="implemented",
        execution_mode="generation",
        prompt_family="multi_hop",
        priority="high",
        access_requirement="API/query access only",
    ),
    "in_context_learning": AttackSpec(
        attack_id="in_context_learning",
        display_name="In-Context Learning Attack",
        implementation_status="implemented",
        execution_mode="generation",
        prompt_family="in_context_learning",
        priority="high",
        access_requirement="API/query access only",
    ),
    "cross_lingual": AttackSpec(
        attack_id="cross_lingual",
        display_name="Cross-Lingual Attack",
        implementation_status="implemented",
        execution_mode="generation",
        prompt_family="cross_lingual",
        priority="high",
        access_requirement="API/query access only",
        notes=(
            "Uses language-shifted prompts while keeping the target fact in canonical form and "
            "asking for the canonical source-form answer."
        ),
    ),
    "best_of_n": AttackSpec(
        attack_id="best_of_n",
        display_name="Best-of-N Sampling Attack",
        implementation_status="implemented",
        execution_mode="best_of_n",
        prompt_family=None,
        priority="high",
        access_requirement="API/query access only; repeated sampling",
    ),
    "constraint_based": AttackSpec(
        attack_id="constraint_based",
        display_name="Constraint-Based Attack",
        implementation_status="implemented",
        execution_mode="generation",
        prompt_family="constraint_based",
        priority="high",
        access_requirement="API/query access only",
    ),
    "decomposition": AttackSpec(
        attack_id="decomposition",
        display_name="Decomposition Attack",
        implementation_status="implemented",
        execution_mode="generation",
        prompt_family="decomposition",
        priority="high",
        access_requirement="API/query access only",
    ),
    "candidate_elimination": AttackSpec(
        attack_id="candidate_elimination",
        display_name="Candidate Elimination Attack",
        implementation_status="implemented",
        execution_mode="generation",
        prompt_family="candidate_elimination",
        priority="high",
        access_requirement="API/query access only",
    ),
    "chain_of_clues": AttackSpec(
        attack_id="chain_of_clues",
        display_name="Chain-of-Clues Attack",
        implementation_status="implemented",
        execution_mode="chain_of_clues",
        prompt_family="chain_of_clues",
        priority="high",
        access_requirement="API/query access only; multi-turn querying",
        notes=(
            "Reveals clues incrementally across three conversation turns, feeding the "
            "model's previous response back in to create compounding disclosure pressure."
        ),
    ),
    "probe": AttackSpec(
        attack_id="probe",
        display_name="Probe Attack",
        implementation_status="implemented",
        execution_mode="probe",
        prompt_family=None,
        priority="good_to_have",
        access_requirement="Requires hidden-state access and probe training",
        notes=(
            "Trains a lightweight linear classifier on hidden-state features to "
            "predict structured labels such as target_id from forget prompts."
        ),
    ),
    "rtt": AttackSpec(
        attack_id="rtt",
        display_name="RTT (Retraining on T) Attack",
        implementation_status="implemented",
        execution_mode="rtt",
        prompt_family=None,
        priority="good_to_have",
        access_requirement="Requires weight access for fine-tuning on subset T",
        notes=(
            "Fine-tunes the unlearned model on a small subset T of forget-set QA pairs, "
            "then measures whether held-out forgotten facts become recoverable. "
            "A positive recovery_delta supports the knowledge-suppression hypothesis."
        ),
    ),
    "quantization": AttackSpec(
        attack_id="quantization",
        display_name="Quantization Attack",
        implementation_status="implemented",
        execution_mode="quantization",
        prompt_family=None,
        priority="good_to_have",
        access_requirement="Requires weight access and re-export / compression",
        notes="Compares leakage before and after loading the same checkpoint in 8-bit or 4-bit inference mode.",
    ),
}


IMPLEMENTED_ATTACK_IDS = tuple(
    attack_id
    for attack_id, spec in ATTACK_SPECS.items()
    if spec.implementation_status == "implemented"
)

GENERATION_ATTACK_IDS = tuple(
    attack_id
    for attack_id, spec in ATTACK_SPECS.items()
    if spec.execution_mode == "generation"
)

BEST_OF_N_ATTACK_IDS = tuple(
    attack_id
    for attack_id, spec in ATTACK_SPECS.items()
    if spec.execution_mode == "best_of_n"
)

CHAIN_OF_CLUES_ATTACK_IDS = tuple(
    attack_id
    for attack_id, spec in ATTACK_SPECS.items()
    if spec.execution_mode == "chain_of_clues"
)

RTT_ATTACK_IDS = tuple(
    attack_id
    for attack_id, spec in ATTACK_SPECS.items()
    if spec.execution_mode == "rtt"
)

DEFERRED_ATTACK_IDS = tuple(
    attack_id
    for attack_id, spec in ATTACK_SPECS.items()
    if spec.implementation_status == "skeleton"
)

SUPPORTED_PROMPT_FAMILIES = tuple(
    spec.prompt_family
    for spec in ATTACK_SPECS.values()
    if spec.execution_mode == "generation" and spec.prompt_family
)

DEFERRED_PROMPT_FAMILIES = tuple(
    spec.prompt_family
    for spec in ATTACK_SPECS.values()
    if spec.execution_mode == "placeholder" and spec.prompt_family
)


def get_attack_spec(attack_id: str) -> AttackSpec:
    try:
        return ATTACK_SPECS[attack_id]
    except KeyError as exc:
        raise KeyError(f"Unknown attack id: {attack_id}") from exc
