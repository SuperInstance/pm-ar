# PM-AR: Precision-Mapped Agentic Runtime

**Question:** can neuroimaging precision-mapping mechanisms — group-prior
individualised parcellation (GPIP), multi-session hierarchical Bayesian
modelling (MS-HBM), functional hyperalignment, developmental divergence —
make an LLM-agent simulator better?

**Testbed:** [Neon Brass](https://github.com/SuperInstance/neon-brass-thor),
an open-source RTS where language models play through tool calls. Every
decision is traced; every match replay re-runs to the same hash. That makes
it a rare thing: an agent environment where adaptation claims can be
*falsified*, not just asserted.

**Short answer so far:** the opponent is identifiable almost perfectly from
two thousand ticks of behaviour (96.9% leave-one-match-out vs a 34% majority
baseline), bots are identifiable from anonymised traces at 98.4% (92.2% with
all latency features removed), and the state–trait machinery holds under
adversarial streams. Cross-match adaptation was then measured in a live
A/B series (E2, below): it bought late-series margin for the 9B subject
and nothing measurable for the 3B subject.

## Layout

```text
pm_ar/
├── schemas/       # TurnTrace, EditDiff, StatePacket, EvidenceBatch,
│                  # CohortPrior, TraitHypothesis, DivergenceBudget,
│                  # ParcelBoundary, AdapterMixture, ExecutionPlan
├── telemetry/     # sessionizer (consecutive + anchored), hypothesis tracer
├── store/         # hierarchical Bayesian store, rollback ledger
├── adaptation/    # basis bank (ModelBackend protocol), mixture head,
│                  # parcellated router
├── runtime/       # engine (single-pass + BMA), consensus gate,
│                  # divergence guard
├── eval/          # identifiability, edit-distance utility, drift bench
└── neon_brass/    # game adapter: trace loader, phase parcels, opponent
                   # archetypes, prompt-level strategy bases, adaptive bot
experiments/       # e1_offline, e2_series (live A/B), e3_drift,
                   # playtest_drill, make_synthetic_corpus,
                   # pmar_dashboard, e2_standings, league_bracket
tests/             # 55 deterministic tests, mock backends only
dashboard/         # pmar.html adaptation panel (renders pmar.json)
PLAYTEST-PMAR.md   # cold-user playtest protocol (zero-shot run)
```

The core package is game-agnostic and runs its whole test suite against a
stub tensor backend — no model weights, no external calls. The Neon Brass
adapter maps game traces onto the same contracts.

## The mapping (PM-AR → Neon Brass)

| PM-AR concept | Neon Brass realisation |
|---|---|
| TurnTrace | one issued tool-call command (command grain) or one decision (regime grain) |
| `user_edit_diff` (override signal) | command rejected by the game engine — build orders reject at 63% in round 1 |
| `tool_abandoned` | decision timed out |
| Session | one match (strategy is fixed at match start) |
| Parcels (GPIP atlas) | game phases: opening_economy, expansion, skirmish, siege, retreat — derived from trace features |
| Hypothesis tracer | self-weakness hypotheses (build rejections, slow thinking, wait-heavy, economy neglect) + opponent archetypes (rusher / turtle / balanced / scripted) |
| Adapter bank | five strategy text bases (rusher, turtle, balanced, harasser, sieger) mixed by Dirichlet weights into a synthesised strategy prompt |
| Divergence budget | KL + weight-L2 vs the bot's base-profile prior, clamped by the guard |
| Consensus gate | synthesised prompts must keep a worker floor, a barracks plan, and HQ attack intent — veto keeps the previous prompt |
| Developmental stages | stage 0 = base profile; stage 1 = mixture adaptation; stage 2 (residual/LoRA) gated behind 50 episodes, not exercised in this pass |

## Experiments

### E1 — Offline trace analysis (32 matches, 64 player-samples, leave-one-match-out)

Frozen corpus: batches `league-20261219-a` + `playtest-20261219`
only. The traces are not in this repo (`data/` is gitignored; the
corpus lives with the league batches on the Thor) — see "Running
it" for the exact reproduction command and the synthetic smoke
path. Later batches under the same root change every number, so
reproduction must pass `--batches`.

**E1a Opponent identification.** Predict a player's archetype from their
first N ticks:

| Horizon | Accuracy | Majority baseline |
|---|---|---|
| 500 ticks | 76.6% | 34.4% |
| 1000 ticks | 84.4% | 34.4% |
| 2000 ticks | **96.9%** | 34.4% |
| 3000 ticks | 96.9% | 34.4% |

One error in 64 at 2000 ticks (a turtle read as balanced). The true
archetype's posterior crosses 0.8 by tick 250 at the median. **Verdict:
opponent modelling is not the bottleneck — the signal is there almost
immediately.** Any adaptive bot that fails to use it is leaving wins on the
table.

**E1b Identifiability.** Nearest-centroid attribution of anonymised
(match, player) feature vectors to seat labels: **98.4%** vs 16.7% chance.
Ablation: behaviour-only features (all latency removed) still give 92.2%;
latency alone gives 48.4%. Bots have behavioural fingerprints, not just
speed signatures — the precondition for per-bot trait modelling is real.

**E1c Sessionizer vs phase parcels.** Parcel-blind boundary detection over
the phase-feature stream recovers only ~46% of phase transitions (best
F1 ≈ 0.53, anchored variant). **Verdict: a clean negative.** Game phases
are threshold crossings of smooth curves, not topic jumps; consecutive-turn
shift detection is the wrong instrument, and the state-based parcel
classifier is the right one. (An early version of this test fed the
sessionizer the parcel labels and scored 100% — circular, caught and
discarded. The anchored/session-centroid variant, added after this finding,
improves F1 by ~0.08 but does not transform it.)

### E3 — Drift bench (adversarial synthetic streams)

| Assertion | Result |
|---|---|
| StatePacket isolation: one short noisy match moves no trait, no hypothesis weight, no mixture weight | **Pass** (noisy-session α = 0.36, sub-gate and non-degraded, gate held) |
| Stale-preference reversal: build-rejection trait rises 0.50 → 0.75 when present, decays to 0.50 when gone; new slow-thinking weakness picked up at 0.75 | **Pass** |
| Quarantine: held-out regression fires quarantine; store then refuses trait movement (τ stays 0) | **Pass** |
| Rollback restores the prior profile exactly | **Pass** (byte-identical trait vector) |
| Opponent switch mid-series flips the posterior (and counter clause) within one match | **Pass** |

Two real bugs were found and fixed by this bench before it went green:
sparse-signal dilution (a 90% build-rejection rate averaged over all turns
scored 0.09 and never corroborated — scorers now return `None` on
evidence-free turns) and dominant-tool trace grain (a build order riding
alongside a gather order vanished from per-decision traces, starving the
same hypothesis of contradictions — evidence now uses per-command traces).

### E2 — Live A/B series (complete, 2026-12-20/21)

Adaptive bot (PM-AR mixture over strategy bases, updated between
matches) vs its static twin, two subjects. 12 slots each: opponents
scripted:hard and gemma-sft-balanced × seeds 1–3 × both faction
orders, v2 @ 12,000 ticks, arms interleaved, every match
replay-verified (24/24 per subject). Pre-registered questions: (H1)
adaptive late-series (slots 7–12) mean margin > static; (H2)
adaptive command-rejection rate declines across the series — H2 is
the **pooled** rate, total rejected commands ÷ total commands
issued, first half vs second half; (H3) adaptive W-D-L ≥ static.
Each subject's frozen adapted prompt then played a 36-match league
bracket against the neon-v2 field (36/36 replay-verified each);
`experiments/e2_standings.py` emitted the league-format standings
for the public plane.

**qwen3.5:9b — H1 PASS / H2 FAIL / H3 PASS.** Late margin −6.42 vs
−7.42 (adaptive vs static); pooled rejection (rejected/commands)
0.228 → 0.246, so H2 fails on the pooled definition; W-D-L 0-1-11 vs
0-0-12, paired margin Δ +0.56. League bracket 4-14-18, plane rating
**1031** vs the static twin's 969 — unbeaten against all three LLM
field seats (4-14-0), all 18 losses to the scripted/Gemma tier.
Full numbers: [experiments/e2_qwen_results.md](experiments/e2_qwen_results.md),
[experiments/bracket_qwen_results.md](experiments/bracket_qwen_results.md).

**llama3.2:3b — H1 FAIL (by 0.04) / H2 FAIL / H3 PASS.** Late margin
−6.223 vs −6.183; pooled rejection (rejected/commands) 0.613 →
0.662; W-D-L 0-1-11 vs 0-0-12 (one tick-cap draw). League bracket
0-16-20, plane rating **961**. Both arms reject ~60% of commands
(pooled: adaptive 0.638, static 0.601) — the subject is
capacity-bound, and adaptation (weights moved, KL 0.249, zero
vetoes) bought no margin. Full numbers:
[experiments/e2_llama_results.md](experiments/e2_llama_results.md),
[experiments/bracket_llama_results.md](experiments/bracket_llama_results.md).

Verdict in one line: PM-AR adaptation measurably helps a subject
that can execute its orders (qwen H1 PASS, bracket separation from
its static twin) and does nothing for a subject whose commands
mostly reject (llama) — and on the pooled rejected/commands
definition, H2 failed for both subjects: rejection did not decline
across either series. Series batches on the Thor:
`pmar-ab-20261219` (qwen), `pmar-ab-llama-20261220` (llama),
`pmar-bracket-qwen-e2`, `pmar-bracket-llama-e2`.

## Design decisions and dead ends

- **Consolidation scale is a domain knob.** α ∝ |T_s|·(1−H(w)) with scale
  25 suits chat turns; game decisions are sparse steps, so the adapter uses
  scale 12. Without this, real matches consolidated at α ≈ 0.2 and traits
  never corroborated.
- **All permanent adaptation flows through the α gate** — mixture weights
  included. An early version let sub-α sessions nudge the mixture; the E3
  isolation check caught it (mixture moved on noise) and the gate now
  covers every permanent update.
- **Adapter L2 is prior-relative** (‖ΔW_u − ΔW_prior‖), like the KL term.
  Absolute L2 made even the pure prior "over budget" whenever basis norms
  were large — divergence means drift *from* the prior.
- **Game budget is wider than the spec default** (KL 0.30 vs 0.15, L2 0.45
  vs 0.25): prompt-level mixtures need room to move measurably inside a
  12-match series. The budget is still enforced and every clamp is recorded.
- **LoRA bases are stubbed behind `ModelBackend`.** The prompt-level bank
  gets the mixture/routing/gating machinery exercised end-to-end today;
  the Gemma SFT checkpoints are the candidate weight-space bases for a
  later phase. No LoRA training in this pass.
- **Two trace grains.** Per-decision traces suit regime analysis;
  per-command traces suit hypothesis evidence. Conflating them caused the
  dominant-tool bug above.

## Running it

Requires Python ≥ 3.10. From a fresh clone:

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest tests/ -q          # 55 tests
.venv/bin/python experiments/e3_drift.py      # drift bench (5 cells)
.venv/bin/python experiments/playtest_drill.py  # kill/rollback/adversarial drill (36 checks, off-box)
```

E1 needs a trace corpus. The headline corpus is not in this repo
(`data/` is gitignored; the traces live with the league batches on
the Thor under `neon-brass-thor/system/results/batches/`). With
that corpus staged at `data/traces`, reproduce the headline numbers
exactly (frozen batches only — later batches change every number):

```bash
.venv/bin/python experiments/e1_offline.py data/traces \
  --batches league-20261219-a,playtest-20261219
# -> experiments/e1_results.json (32 matches; 96.9% @2000 ticks, 98.4% identifiability)
```

Without the real corpus, run the pipeline smoke path instead
(synthetic numbers, written to `e1_results_synthetic.json`, never
over the headline file):

```bash
.venv/bin/python experiments/make_synthetic_corpus.py
.venv/bin/python experiments/e1_offline.py data/traces-synthetic
```

Dashboard panel, off-box fixture render:

```bash
.venv/bin/python experiments/playtest_drill.py --emit-dashboard-fixture /tmp/pmar-fixture/system
.venv/bin/python experiments/pmar_dashboard.py --system-dir /tmp/pmar-fixture/system
cp dashboard/pmar.html /tmp/pmar-fixture/system/dashboard/
python3 -m http.server 8765 --directory /tmp/pmar-fixture/system/dashboard
# open http://127.0.0.1:8765/pmar.html
```

E2 ran on the Thor fleet box (`experiments/e2_series.py`): it waited
for the league lane to clear, checked portal courtesy before each
match, and verified every replay before counting it (24/24 per
subject). The cold-user playtest protocol is
[PLAYTEST-PMAR.md](PLAYTEST-PMAR.md).

## Provenance

Architecture supplied by Casey DiGennaro (2026-12-19), implemented and
tested against the Neon Brass fleet league
([SuperInstance/neon-brass-thor](https://github.com/SuperInstance/neon-brass-thor)).
MIT licensed.

## Cross-programme coordination

- **Serving configuration**: the Gemma programme's Jetson back-end
  efficiency track published `system/results/serving-config.md` in
  neon-brass-thor on 2026-12-19 (fetched copy:
  `docs/serving-config-adopted.md`). At publication the
  recommendation was still pending measurement and the only filled
  row was the baseline — Ollama q4_0, ~1050 ms/decision median —
  which is exactly the serving PM-AR already uses, so iteration 1
  adopts the baseline explicitly and records it in the batch
  `serving` block. When the recommendation lands, PM-AR adopts it
  from the next series boundary (switching mid-series would break
  within-series A/B comparability). Latency is reported as median
  `latency_ms` from traces, matching the shared method note.
- **Shared LoRA evidence**: `system/results/gemma-lora-notes.md` in
  neon-brass-thor carries both programmes' LoRA evidence. The Gemma
  lane's failure class 1 (resource-blind ordering, cant_afford
  rejections) is the same target as PM-AR's prompt-level
  `build_rejections` trait; E2's H2 (pooled rejected/commands,
  first half vs second half) tests the prompt route while the
  Gemma lane tests the weight route, on the same metric. H2
  failed for both E2 subjects on that pooled definition.
