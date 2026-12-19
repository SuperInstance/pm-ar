# Reference Architecture: Precision-Mapped Agentic Runtime (PM-AR)

_Supplied by Casey, 2026-12-19. R&D directive: see if these ideas can make our simulator (Neon Brass fleet league) better. Repo to be public._

Combines neuroimaging precision-mapping mechanisms — **Group Prior Individualized Parcellation (GPIP)**, **Multi-Session Hierarchical Bayesian Modeling (MS-HBM)**, **functional hyperalignment**, and **developmental divergence** — with LLM adaptation patterns (**prior-guided shared-basis LoRA mixtures**, **hypothesis-based preference tracing**, and **personalized routing**).

```text
                        [ Interaction / Tool / Edit Traces ]
                                        │
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 1. Precision Telemetry & State-Trait Splitter                                │
│    • Sessionizer (detects topic/context shifts)                              │
│    • Hypothesis Tracer (online preference weights + entropy H(w))            │
│    • Output: StatePacket (ephemeral) & EvidenceBatch (multi-session)         │
└──────────────┬───────────────────────────────────────────────┬───────────────┘
               │ (ephemeral, no weight mutation)               │ (batched / gated)
               ▼                                               ▼
┌──────────────────────────────┐  ┌────────────────────────────────────────────┐
│ 2. Shared Prior / Atlas Core │  │ 3. Hierarchical Bayesian Profile Store     │
│    • Frozen Backbone W0      │  │    • Cohort Centroids (spherical K-means)   │
│    • Canonical Tool/Safety   │  │    • Trait Beliefs (cross-session, scoped) │
│      Contracts               │  │    • Divergence Budget (KL / L2 / drift)   │
└──────────────┬───────────────┘  └──────────────┬─────────────────────────────┘
               │                                 │
               │          ┌──────────────────────┴──────────────────────┐
               │          ▼                                             ▼
               │  ┌──────────────────────────────┐     ┌──────────────────────────────┐
               │  │ 4. Parcellated Router (GPIP) │     │ 5. Hyperaligned Adapter Bank │
               │  │    • Shared intent taxonomy  │     │    • M orthogonal LoRA bases │
               │    │    • Shifted parcel gates    │     │    • Dirichlet/MAP mixing w_u│
               │    │    • OOD/safety fallback     │     │    • Optional residual ΔW_u  │
               │  └──────────────┬───────────────┘     └──────────────┬───────────────┘
               │                 │                                    │
               └─────────────────┼──────────────────┬─────────────────┘
                                 ▼                  ▼
                  ┌────────────────────────────────────────────────────┐
                  │ 6. Execution & Consensus Gate                      │
                  │    • Forward pass with ΔW_u (or BMA on high-risk)  │
                  │    • Anchor critic (base/low-drift) for mutations   │
                  │    • Identifiability & rollback ledger             │
                  └────────────────────────────────────────────────────┘
```

## Repository Layout

```text
pm_ar/
├── pyproject.toml
├── schemas/
│   ├── telemetry.py          # TurnTrace, EditDiff, StatePacket, EvidenceBatch
│   ├── profile.py            # CohortPrior, TraitHypothesis, DivergenceBudget
│   └── routing.py            # ParcelBoundary, AdapterMixture, ExecutionPlan
├── telemetry/
│   ├── sessionizer.py        # Topic/regime boundary detector
│   └── hypothesis_tracer.py  # Online preference hypotheses + consolidation α_s
├── store/
│   ├── hierarchical_store.py # Cohort/Trait/State storage + decay/scope promotion
│   └── ledger.py             # Versioned profile snapshots, diffs, rollback
├── adaptation/
│   ├── basis_bank.py         # M shared LoRA bases + orthogonality regularizer
│   ├── mixture_head.py       # Dirichlet/MAP posterior mixing w_u (PriSM-style)
│   └── parcel_router.py      # Group-prior routing with per-user boundary shifts
├── runtime/
│   ├── engine.py             # Inference orchestrator (single-pass & BMA)
│   ├── consensus_gate.py     # Drift check + base-anchor critic for side effects
│   └── divergence_guard.py   # KL/L2 budget enforcement & OOD fallback
└── eval/
    ├── identifiability.py    # Trace-to-user attribution accuracy
    ├── edit_distance.py      # Held-out diff/override reduction vs. base atlas
    └── drift_bench.py        # Stability across sessions & adversarial shifts
```

## Core Data Contracts (`schemas/`)

```python
from dataclasses import dataclass, field
from typing import Literal

@dataclass
class TurnTrace:
    user_id: str
    session_id: str
    turn_idx: int
    prompt_hash: str
    intent_parcel: str
    candidates: list[str]
    chosen_idx: int
    user_edit_diff: str | None = None
    tool_abandoned: bool = False
    latency_ms: int = 0
    topic_tags: list[str] = field(default_factory=list)

@dataclass
class TraitHypothesis:
    hypothesis_id: str
    statement: str
    scope: Literal["parcel", "cross_parcel", "global"]
    parcel_ids: list[str]
    posterior_weight: float          # [0, 1]
    session_count: int
    variance: float
    last_verified_ts: float

@dataclass
class DivergenceBudget:
    max_adapter_l2: float = 0.25
    max_kl_from_prior: float = 0.15
    max_parcel_shift: float = 0.35
    min_episodes_for_high_rank: int = 50
    freeze_adapters_on_high_risk: bool = True

@dataclass
class AdapterMixture:
    user_id: str
    cohort_id: str
    mixing_weights: list[float]      # Simplex Δ^{M-1}
    concentration: float             # Pseudo-evidence strength (developmental maturity)
    residual_rank: int = 0           # 0 until maturity gate clears
    version: int = 1
```

## Module Specifications & Algorithms

### 1. Telemetry & State-Trait Splitter (`telemetry/`)

* **Sessionizer (`sessionizer.py`)**: Computes embedding or structural task-shift scores between consecutive turns. Emits a `session_boundary` event when shift exceeds threshold so intra-session state does not leak across unrelated workflows.
* **Hypothesis Tracer (`hypothesis_tracer.py`)**: Maintains a bounded set $K$ of candidate preference hypotheses per user (e.g., terse diffs, explicit invariants, tool ordering).
* **Intra-session update**: Scores candidates against `chosen_idx` and `user_edit_diff`; updates hypothesis weights via multiplicative/Bayesian contrast rules.
* **Consolidation weight ($\alpha_s$)**: Scales with valid turns $|T_s|$ and certainty $(1 - H(w))$.
* **Scope promotion**: Hypotheses that explain choices across distinct `parcel_ids` promote from `parcel` → `cross_parcel`; single-run overrides stay in `StatePacket` and never enter `TraitHypothesis`.

### 2. Hierarchical Bayesian Profile Store (`store/`)

* **Cohort initialization**: Clusters population profile means using spherical k-means to form `CohortPrior` centroids (cold-start shrinkage target).
* **MAP / Empirical-Bayes shrinkage**: Computes user trait vectors as a precision-weighted blend of cohort prior and multi-session evidence:

$$\hat{\theta}_u = \frac{\tau_0 \mu_{c(u)} + \tau_u \bar{\theta}_u}{\tau_0 + \tau_u}$$

where $\tau_u$ grows with corroborated sessions and drops when `tool_abandoned` or rollback events spike.
* **Ledger (`ledger.py`)**: Append-only snapshots enabling `diff_profile(u, v1, v2)`, `rollback(u, v_prev)`, and export/import across backbone upgrades.

### 3. Group-Prior Parcellated Router (`adaptation/parcel_router.py`)

* **Shared atlas**: Fixed base intent taxonomy (e.g., `code_edit`, `shell_ops`, `retrieval`, `synthesis`, `verification`).
* **Boundary shifts**: Each user stores a low-dimensional offset $\delta_u$ over routing logits/thresholds rather than replacing the taxonomy.
* **Safety & OOD rule**: If routing entropy is high or `intent_parcel` is unseen in `user_id` history, clamp $\delta_u \to 0$ and route to the shared atlas prior.

### 4. Hyperaligned Shared-Basis Adapter Bank (`adaptation/basis_bank.py`, `mixture_head.py`)

* **Basis bank**: $M$ compact LoRA bases $\{\Delta W_m\}_{m=1}^M$ trained with a cosine-similarity orthogonality penalty on module outputs so bases do not collapse into duplicates.
* **User synthesis**: Computes $\Delta W_u = \sum_{m=1}^M w_{u,m} \Delta W_m$ in a single forward pass (avoiding $O(N)$ per-user weight storage).
* **Developmental gating**:
* Stage 0 (sparse history): Retrieval + cohort routing only (`ΔW_u = 0`).
* Stage 1 (warm-up): Mixture weights $w_u$ with strong prior shrinkage.
* Stage 2 (mature, past `min_episodes_for_high_rank`): Optional tiny residual adapter gated by `DivergenceBudget`.

### 5. Execution, Consensus & Divergence Guard (`runtime/`)

* **Engine (`engine.py`)**: Loads `W0`, resolves `AdapterMixture` for `user_id`, executes standard forward pass for low-risk turns, and supports multi-mixture Bayesian Model Averaging (sampling $w_u$ perturbations) for ambiguous/high-stakes turns.
* **Consensus Gate (`consensus_gate.py`)**: For irreversible actions (destructive shell commands, external writes, schema migrations), runs a secondary check against `W0` (unadapted base) + invariant policy. Any veto forces base-prior execution or human confirmation.
* **Divergence Guard (`divergence_guard.py`)**: Computes drift metrics before committing updates; auto-quarantines a user's `TraitHypothesis` batch if post-update held-out edit distance regresses over a sliding window.

## Verification & Evaluation Harness (`eval/`)

Require the coding agent to implement three gates before shipping any adapter/router change:

1. **Identifiability (`identifiability.py`)**: Train/evaluate a classifier to predict `user_id` from anonymized agent traces; verify identifiability increases with multi-session history *without* degrading task accuracy.
2. **Utility / Alignment (`edit_distance.py`)**: Measure AST/token edit distance, re-prompt rate, and tool-override rate on held-out sessions vs. unadapted `W0` and static-prompt baselines.
3. **Drift & Collapse (`drift_bench.py`)**: Replay synthetic topic shifts, noisy single-turn feedback, and stale preferences; assert `StatePacket` isolation (zero permanent weight mutation from single-turn noise) and clean rollback.

## Implementation Prompt for the Coding Agent

> Build the `pm_ar` package following the layout and contracts above. Implement `schemas/`, `telemetry/sessionizer.py`, `telemetry/hypothesis_tracer.py`, `store/hierarchical_store.py`, `adaptation/parcel_router.py`, and `runtime/divergence_guard.py` with clean type annotations and deterministic unit tests using mock logits/embeddings (no external API calls required). Keep `basis_bank.py` and `engine.py` behind a `ModelBackend` protocol so both local HuggingFace/PEFT weights and stubbed tensor backends can run the test suite.
