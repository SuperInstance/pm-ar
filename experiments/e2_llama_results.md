# E2 results — llama (llama3.2:3b)

Batch `pmar-ab-llama-20261220` · started 2026-12-21T03:54:10.962162+00:00 · slots recorded 24/24 · verified 24/24

Design: 12 slots (seeds 1-3 × opponents scripted:hard, gemma-sft-balanced × faction orders hs/sh), adaptive + static per slot, v2 @12,000 ticks. Subject is player 0 in every match. Margin = subject returns − opponent returns. Every match counted only after replay re-verification to the same final hash.

## Headline (pre-registered H1–H3)

- **H1** (adaptive late-series mean margin > static): adaptive -6.223 vs static -6.183 over slots 7-12 → **FAIL**
- **H2** (adaptive command-rejection rate declines): first half 0.613 → second half 0.662 → **FAIL**
- **H3** (adaptive W-D-L ≥ static): adaptive 0-1-11 (score 0.5) vs static 0-0-12 (score 0.0) → **PASS**

## W-D-L

| arm | overall | gemma-sft-balanced | scripted:hard |
|---|---|---|---|
| adaptive | 0-1-11 | 0-1-5 | 0-0-6 |
| static | 0-0-12 | 0-0-6 | 0-0-6 |

## Paired slots (same seed/opponent/faction)

| slot | seed | opponent | faction | adaptive | static | margin Δ (ad−st) |
|---|---|---|---|---|---|---|
| 1 | 1 | scripted:hard | hs | loss (-8.81) | loss (-8.34) | -0.47 |
| 2 | 1 | scripted:hard | sh | loss (-6.59) | loss (-6.75) | +0.16 |
| 3 | 1 | gemma-sft-balanced | hs | draw (-5.64) | loss (-6.43) | +0.79 |
| 4 | 1 | gemma-sft-balanced | sh | loss (-5.84) | loss (-4.38) | -1.46 |
| 5 | 2 | scripted:hard | hs | loss (-8.13) | loss (-8.31) | +0.18 |
| 6 | 2 | scripted:hard | sh | loss (-6.62) | loss (-6.59) | -0.03 |
| 7 | 2 | gemma-sft-balanced | hs | loss (-5.39) | loss (-5.66) | +0.27 |
| 8 | 2 | gemma-sft-balanced | sh | loss (-4.62) | loss (-5.25) | +0.64 |
| 9 | 3 | scripted:hard | hs | loss (-7.99) | loss (-8.75) | +0.76 |
| 10 | 3 | scripted:hard | sh | loss (-6.67) | loss (-6.58) | -0.10 |
| 11 | 3 | gemma-sft-balanced | hs | loss (-7.26) | loss (-6.09) | -1.17 |
| 12 | 3 | gemma-sft-balanced | sh | loss (-5.40) | loss (-4.76) | -0.64 |

Paired outcome comparison: adaptive better in 1 slots, worse in 0, tied in 11. Mean margin Δ -0.089.

## Command rejection

- adaptive: 0.638 overall (1321/2072 commands), mean build-rejection 0.146, mean median latency 872 ms
  - vs gemma-sft-balanced: 0.637 (734/1152)
  - vs scripted:hard: 0.638 (587/920)
- static: 0.601 overall (966/1607 commands), mean build-rejection 0.000, mean median latency 1450 ms
  - vs gemma-sft-balanced: 0.605 (520/859)
  - vs scripted:hard: 0.596 (446/748)

Adaptive rejection by slot: s1=0.723, s2=0.762, s3=0.546, s4=0.523, s5=0.567, s6=0.676, s7=0.696, s8=0.729, s9=0.616, s10=0.512, s11=0.709, s12=0.643

## Adaptation trajectory

- Final mixture weights: rusher=0.187, turtle=0.286, balanced=0.204, harasser=0.135, sieger=0.187
- Prior (base) weights: rusher=0.075, turtle=0.550, balanced=0.250, harasser=0.050, sieger=0.075
- KL(final‖prior) recomputed 0.2491 (state records 0.24910144153296815); L2 0.3230 (state 0.32299748149902746); budgets KL≤0.3, L2≤0.45
- Ledger version reached: 13 · step 12 · degraded now: False · prompt distance from base: 0.5238095238095238
- Degraded steps: 0
- Gate vetoes: 0
- Guard violations: 0
- Consolidated steps: 12/12

| slot | opponent | outcome | weights after (rusher/turtle/balanced/harasser/sieger) | KL | α |
|---|---|---|---|---|---|
| 1 | scripted:hard | loss | 0.10/0.48/0.24/0.08/0.10 | 0.021 | 1.000 |
| 2 | scripted:hard | loss | 0.12/0.43/0.23/0.09/0.12 | 0.056 | 0.996 |
| 3 | gemma-sft-balanced | draw | 0.14/0.40/0.22/0.10/0.14 | 0.091 | 1.000 |
| 4 | gemma-sft-balanced | loss | 0.15/0.37/0.22/0.11/0.15 | 0.121 | 1.000 |
| 5 | scripted:hard | loss | 0.16/0.35/0.21/0.12/0.16 | 0.148 | 1.000 |
| 6 | scripted:hard | loss | 0.16/0.34/0.21/0.13/0.16 | 0.171 | 0.981 |
| 7 | gemma-sft-balanced | loss | 0.17/0.32/0.21/0.13/0.17 | 0.191 | 1.000 |
| 8 | gemma-sft-balanced | loss | 0.18/0.32/0.21/0.12/0.18 | 0.195 | 1.000 |
| 9 | scripted:hard | loss | 0.18/0.31/0.21/0.12/0.18 | 0.211 | 1.000 |
| 10 | scripted:hard | loss | 0.18/0.30/0.21/0.13/0.18 | 0.225 | 1.000 |
| 11 | gemma-sft-balanced | loss | 0.19/0.29/0.21/0.13/0.19 | 0.238 | 1.000 |
| 12 | gemma-sft-balanced | loss | 0.19/0.29/0.20/0.13/0.19 | 0.249 | 1.000 |

Final adaptive prompt: "Defend first. Keep 12 workers on brass and build a second barracks before you attack. Hold your army next to your hq until you have about 15 units, then attack their hq with all of it. Replace losses before pushing again. When it fits, keep your army together as one group and only take fights you are favoured to win. When it fits, keep pressure on: replace losses immediately and never let your army sit idle at home. When it fits, prioritise tanks and army value over early skirmishes; every unit lost early delays the decisive push. Your opponent plays a standard balanced game: match their economy, scout their army size before committing, and attack when you are ahead. In the opening, workers come first: keep every worker gathering until you have at least 8 on brass. When your base is threatened, pull every unit home and fight next to your hq; do not chase raiders across the map."

### Sieger-ward movement (pre-fix sieger-lead confound check)

- Sieger weight by step: prior 0.075 → s1=0.105, s2=0.124, s3=0.138, s4=0.149, s5=0.157, s6=0.164, s7=0.169, s8=0.176, s9=0.179, s10=0.182, s11=0.185, s12=0.187
- Steps with sieger-ward movement: 12/12; gate-vetoed steps: 0; vetoed sieger-ward steps: 0
- Confound status: no sieger-ward step was vetoed; the pre-fix sieger lead did not bind in this series (veto requires a sieger-dominant generation).

## Verification & integrity

- Runner replay-verified: 24/24
- Harness sha256 (series): 469fd54f46d84d6ac8444469447767d39e8e985d12f07eb6350ebcf1fb2299d5
- Events: []
- Wall time total: 2.88 h (mean 432 s/match)
- End reasons: {'hq': 23, 'tick_cap': 1}

## Watch-agent addendum (2026-12-21)

- Llama ran with the FIXED strategy leads deployed from repo @c06a0c7 (Thor md5 02b7b8e6b6c677db3960b9b45de6d29e, py_compile OK) — the sieger-lead confound that was live for qwen does not apply here; the trajectory above shows sieger weight rising 0.075 -> 0.187 with 0 gate vetoes under the fixed lead.
- Independent re-verification (godot --verify-replay vs recorded hashes): pmar-adaptive_vs_scripted-hard__hs__s1 ok (0000000043b033a1, winner 1); pmar-adaptive_vs_gemma-sft-balanced__hs__s1 ok (000000005d4adaad, draw at tick cap); pmar-static_vs_gemma-sft-balanced__sh__s3 ok (00000000082e0bb3, winner 1). 3/3.
- Deficit, plainly: llama3.2:3b is far below the field ceiling — both arms reject ~60-64% of issued commands and lose every match except the adaptive arm's slot-3 tick-cap draw. Adaptation moved weights (KL 0.249) but bought no late-series margin (H1 FAIL by 0.04) and rejection rose across the series (H2 FAIL).
