# PM-AR programme state

_Last updated: 2026-12-20 (E2 standings emitter landed; E2 qwen still running). This file is the knowledge-loss guard: update it at every milestone._

## Where things stand

- **Package**: pm_ar/ complete per spec layout (schemas, sessionizer, hypothesis tracer with alpha_s consolidation + scope promotion, hierarchical store with shrinkage, ledger with rollback, GPIP parcel router, Dirichlet mixture head, divergence guard, consensus gate, PeftBackend safetensors reader, AdaptiveBot with degraded-step honesty + rollback). **51/51 tests pass** (39 core + 12 E2-standings, 2026-12-20).
- **E1 (offline opponent ID + identifiability)** — DONE. experiments/e1_results.json: opponent archetype ID 96.9% @2000 ticks (majority baseline 34.4%, n=64), 0.8-posterior crossing median tick 250; identifiability 98.4% (chance 16.7%, 6 classes); sessionizer anchored F1 0.52 @th0.05. E1 posterior-curve highlight in docs/highlights/.
- **E3 (drift bench)** — DONE, all 5 cells pass (experiments/e3_results.json): isolation (single-turn noise mutates nothing), reversal, quarantine (fired at reading 9), rollback exact, opponent switch posterior 1.0 both ways.
- **LoRA feasibility spike** — DONE (docs/lora-feasibility.md): cos(delta_v2f, delta_v2g)=0.075, effective rank ~8/32, bank 483MB. Prompt-level strategy basis bank is the live adaptation surface; LoRA behind PeftBackend protocol.
- **E2 (adaptive vs static A/B)** — RUNNING on Thor (~/pm-ar-thor/, batch pmar-ab-20261219, subject qwen3.5:9b). Design: 12 slots (3 seeds x 2 opponents [scripted:hard, gemma-sft-balanced] x 2 faction orders), adaptive+static per slot = 24 matches; adaptive bot observes each adaptive match (12 adaptation steps). Resumable via e2_results.json done_ids. **2026-12-20 fix**: box-wait deadlocked on the wide lane's census_gapfill runner (matches BUSY_PATTERN census but is a guarded gap-harvester that yields to godot matches). Added census_gapfill to WAITER_MARKERS; its own godot smokes still block E2. Runner restarted at step 0 (no matches lost).
- **Serving**: Ollama q4_0 baseline adopted (docs/serving-config-adopted.md); harness fingerprint guard stops series on mid-series harness change.

## Remaining programme

1. E2 qwen series -> numbers (adaptive vs static W/D/L, rejection rates, weight trajectories). **Plane presence: emitter READY 2026-12-20** — experiments/e2_standings.py turns a finished E2 batch into league-format standings (Godot replay re-verification, verified+ok counting for the exporter's W-D-L cross-check, adaptive/static as two plane bots, static profile registration, season derived from the batch's own configs: v2 @12000 -> neon-v2, batch already registered in the exporter on Thor + GitHub). Dry-run proven on a synthetic batch built from real league traces (emitter rc 0, exporter 0 errors, traits attach at pmar-ledger-<n>, Glicko computes; Godot re-verify path is league.verify_batch_replays verbatim, box was busy so the synthetic leg ran recorded-verification mode). Deployed to Thor ~/pm-ar-thor/experiments/ (py_compile ok). **Run when E2 qwen completes:** `cd ~/pm-ar-thor && python3 experiments/e2_standings.py --batch pmar-ab-20261219` — then the 10-min export timer posts it (or sync manually per docs/league-entry.md). Re-runnable mid-series (verification cache by replay sha256; refuses zero verified). e2_analyze.py --standings is superseded by this emitter for plane purposes (its analysis report stands).
2. E2 llama32 second subject (--subject llama).
3. League entry: **PREPPED 2026-12-20, ready to run when E2 qwen completes** (docs/league-entry.md). Bracket rebuilt: profile name = user_id pmar-qwen-adaptive (pre-prep name pmar-adaptive-qwen would have lost trait attachment), star matrix 36 matches (6 field seats x seeds 1-3 x both faction orders, v2 @12000, batch pmar-bracket-qwen-e2), replay verification + league-format standings via league.py machinery. Dry-run 15/15 PASS against step-0 state; exporter leg proven on a synthetic bracket batch (traits attach, version pmar-ledger-<n>, Glicko computes, 0 errors). Season pre-registered in neon-brass-thor exporter + ROUND_DEFS entry. Run: python3 experiments/league_bracket.py --state <pmar-ab-20261219>/pmar_state.json (refuses step-0). Remaining: run it (~8-11 h serial, book Thor window), then verify public bot page shows traits.
4. Cold-user playtest PLAYTEST-PMAR.md (zero-shot agent, PLAYTEST.md standard; kill/rollback hooks exist: --kill-at-slot, --rollback-after-slot).
5. Highlights package: replay frames captioned with bot beliefs + trajectory charts (experiments/highlights_trajectory.py) + dashboard shots. Real artifacts only.
6. Final verdict: what PM-AR measurably bought (or didn't), deficits owned.

## Coordination

- Thor bookings: SuperInstance/agent-inbox schedule/thor.md. E2 window booked 2026-12-20 (lane pm-ar-e2). Gemma + wide lanes gate their league work behind PM-AR E2 per their bookings. Yields to Casey interactive use.
- Plane: https://thor-plane.casey-digennaro.workers.dev/neon-brass/ (traits in D1 neon_pmar_traits, authoritative).
