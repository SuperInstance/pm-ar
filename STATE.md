# PM-AR programme state

_Last updated: 2026-12-20 (continuation agent, after predecessor context-overflow death at 13:21Z). This file is the knowledge-loss guard: update it at every milestone._

## Where things stand

- **Package**:  complete per spec layout (schemas, sessionizer, hypothesis tracer w/ alpha_s consolidation + scope promotion, hierarchical store w/ shrinkage, ledger w/ rollback, GPIP parcel router, Dirichlet mixture head, divergence guard, consensus gate, PeftBackend safetensors reader, AdaptiveBot w/ degraded-step honesty + rollback). **39/39 tests pass** (re-verified 2026-12-20 on fresh clone).
- **E1 (offline opponent ID + identifiability)** — DONE. : opponent archetype ID 96.9% @2000 ticks (majority baseline 34.4%, n=64), 0.8-posterior crossing median tick 250; identifiability 98.4% (chance 16.7%, 6 classes); sessionizer anchored F1 0.52 @th0.05. E1 posterior-curve highlight in .
- **E3 (drift bench)** — DONE, all 5 cells pass (): isolation (single-turn noise mutates nothing), reversal, quarantine (fired at reading 9), rollback exact, opponent switch posterior 1.0 both ways.
- **LoRA feasibility spike** — DONE (): cos(delta_v2f, delta_v2g)=0.075, effective rank ~8/32, bank 483MB. Prompt-level strategy basis bank is the live adaptation surface; LoRA behind PeftBackend protocol.
- **E2 (adaptive vs static A/B)** — RUNNING on Thor (, batch , subject qwen3.5:9b). Design: 12 slots (3 seeds x 2 opponents [scripted:hard, gemma-sft-balanced] x 2 faction orders), adaptive+static per slot = 24 matches; adaptive bot observes each adaptive match (12 adaptation steps). Resumable via  done_ids. **2026-12-20 fix**: box-wait deadlocked on the wide lane's  runner (matches BUSY_PATTERN  but is a guarded gap-harvester that yields to godot matches). Added  to WAITER_MARKERS; its own godot smokes still block E2. Runner restarted at step 0 (no matches lost).
- **Serving**: Ollama q4_0 baseline adopted (); harness fingerprint guard stops series on mid-series harness change.

## Remaining programme

1. E2 qwen series -> numbers (adaptive vs static W/D/L, rejection rates, weight trajectories).
2. E2 llama32 second subject ().
3. League entry: adaptive bot into a league bracket ( exists; verify + run). Plane traits ride ingest automatically (pmar_state.json -> trait_hypotheses/mixture_weights, version pmar-ledger-<n>); verify public bot page shows traits.
4. Cold-user playtest  (zero-shot agent, PLAYTEST.md standard; kill/rollback hooks exist: , ).
5. Highlights package: replay frames captioned with bot beliefs + trajectory charts () + dashboard shots. Real artifacts only.
6. Final verdict: what PM-AR measurably bought (or didn't), deficits owned.

## Coordination

- Thor bookings: SuperInstance/agent-inbox . E2 window booked 2026-12-20 (lane pm-ar-e2). Gemma + wide lanes gate their league work behind PM-AR E2 per their bookings. Yields to Casey interactive use.
- Plane: https://thor-plane.casey-digennaro.workers.dev/neon-brass/ (traits in D1 , authoritative).
