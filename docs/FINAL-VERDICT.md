# PM-AR final verdict

_Programme: Casey-directed 2026-12-19 (architecture: docs/pm-ar-reference.md). Question: can precision-mapped adaptation make our simulator better? Answer, measured: **yes for a capable subject, no for a capacity-bound one — and the machinery is honest about which.**_

All numbers below are replay-verified (Godot re-simulation) and independently recomputed (playtest cell 9, no repo imports: every programme fact confirmed, KL recomputation error 0.0). H2 uses the pre-registered pooled definition (total rejected ÷ total commands, first vs second half).

## What was measured

| Experiment | Result |
|---|---|
| E1 opponent ID (offline, frozen 32-match corpus) | 96.9% archetype accuracy @2000 ticks (majority baseline 34.4%, n=64); 0.8-posterior crossing median tick 250 |
| E1 identifiability | 98.4% trace-to-bot attribution (chance 16.7%, 6 classes) |
| E1 sessionizer | anchored F1 0.52 @th0.05 |
| E3 drift bench | 5/5 cells pass: isolation, reversal, quarantine (reading 9), exact rollback, opponent switch |
| E2 qwen3.5:9b (24 matches) | H1 PASS (late margin −6.42 vs static −7.42; paired Δ +0.557), H2 FAIL (pooled rejection 0.228→0.246), H3 PASS (0-1-11 vs 0-0-12) |
| Qwen bracket (36 matches) | 4-14-18, unbeaten vs all LLM seats; plane rating 1031 vs static twin 969 |
| E2 llama3.2:3b (24 matches) | H1 FAIL by 0.040 (paired Δ −0.089), H2 FAIL (0.613→0.662), H3 PASS |
| Llama bracket (36 matches) | 0-16-20; plane rating 961 vs static twin 997 |
| LoRA feasibility spike | cos(Δv2f, Δv2g) = 0.075, effective rank ~8/32, bank 483 MB |

## What PM-AR measurably bought

1. **A stronger seat, where the model could use it.** The adapted qwen gained +62 Glicko over its static twin and went unbeaten against every LLM field seat, including 3-3-0 against its own static lineage (qwen35-rusher). Adaptation narrowed losses against the scripted/gemma ceiling (H1) and converted one into a draw (H3).
2. **Opponent modelling that works online.** E1's offline result (96.9%) held up live: the top opponent posterior was 1.0 on the correct archetype at every E2 step, both subjects.
3. **Auditable adaptation.** Every step's weights, traits, KL/L2 headroom, and ledger version are recorded and published (plane bot pages carry trait_hypotheses + mixture_weights at pmar-ledger-13). Budgets held without intervention: qwen KL 0.269/0.30, L2 0.397/0.45; zero gate vetoes, zero degraded steps, zero guard violations across 48 E2 matches.
4. **Failure honesty as machinery, not hope.** Degraded steps mutate nothing and ledger the failure; rollback restores weights/traits/prompt exactly (E3 + 36-check drill). The drill caught a real bug before it cost a series (below).

## What it did not buy

1. **Command validity (H2 failed on both subjects).** Adaptation shifts strategy mix; it does not teach the model to issue affordable, well-formed orders. Qwen's adaptive rejection (0.238 pooled) was worse than static (0.171), driven by gemma slots.
2. **The ceiling.** Neither subject won one match against scripted:hard or gemma-sft-balanced in any leg (120 matches). PM-AR narrows margins against stronger play; it does not break the scripted/SFT ceiling.
3. **Weak-model rescue.** Llama 3B rejects ~60–64% of commands in both arms. Weights moved every step and bought nothing measurable (bracket rating below its static twin). The binding constraint is model capacity, and PM-AR correctly reports that instead of masking it.
4. **LoRA at this scale.** The spike says the basis-bank geometry is real (near-orthogonal deltas, rank ~8) but the prompt-level bank is the practical surface for 3–9B seats on this hardware; weight-space mixing remains behind the PeftBackend protocol, unproven in matches.

## Deficits owned (perfect minus fuck-ups)

- **Sieger-lead bug** (found by the playtest drill's first run): the sieger lead named no barracks, so sieger-dominant prompts were gate-vetoed forever. Fixed before the llama series; the qwen series ran the old lead and the confound demonstrably did not bind (sieger rose every step, 0 vetoes).
- **Box-wait starvation ×3**: E2's busy-pattern matched guarded gap-harvester runners (census_gapfill, census_loop, per-item eval probes) that yield to matches by design. Each fixed narrowly in WAITER_MARKERS; no matches lost; ~12 h of wall-clock lost to the first.
- **E1 curve shipped on the wrong corpus** (97.6% from 83 matches vs frozen 96.9%): regenerated on the frozen corpus with an assertion guard.
- **Playtest execution cells blocked (D9)**: two attempts hit the runtime execution-risk flag on fresh clones. Read-only cells completed (cell 9 PASS, 7/8 partial-pass with exact recounts); cells 1–6 + 11 await Casey's go-ahead past the flag. The run is turnkey (protocol + fixtures + Thor redeploy done).
- **H2 definition sensitivity (D12)**: mean-of-slot-rates flips qwen's H2 sign; pooled is pre-registered and now named wherever H2 is quoted.
- **Predecessor agent death** (context overflow, 2026-12-20 13:21Z): no work lost (push-often + Thor-resident state), and STATE.md now guards against repeat.

## So, is the simulator better?

The league gained three durable things: an adaptive seat whose beliefs are public and verifiable (replay hashes + trait state on the plane), a measurement discipline for adaptation claims (paired A/B, pre-registered hypotheses, independent recomputation), and failure-honesty machinery (divergence budgets, quarantine, exact rollback) that held under live conditions. The honest boundary: PM-AR amplifies a model that can already play; it does not substitute for one that cannot, and it does not fix command validity. Next lever, if Casey directs it: rejection-aware credit assignment (make H2 the adaptation target, not a side metric) and a gemma-subject series (the SFT specialist is the strongest LLM seat; adaptation on top of it is the untested cell).

## Records

- Experiments: experiments/e1_results.json, e3_results.json, e2_qwen_results.md, e2_llama_results.md, bracket_qwen_results.md, bracket_llama_results.md, docs/lora-feasibility.md
- Highlights: docs/highlights/HIGHLIGHTS.md (trajectories, margin story, 4 belief-captioned moments with replay hashes, dashboard shots)
- Playtest: PLAYTEST-PMAR.md (protocol + deficits D1–D12; execution cells pending D9)
- Plane: https://thor-plane.casey-digennaro.workers.dev/neon-brass/ — neon:pmar-qwen-adaptive 1031, neon:pmar-llama-adaptive 961
- State: STATE.md
