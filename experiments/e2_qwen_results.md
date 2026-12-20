# E2 results — qwen (qwen3.5:9b)

Batch `pmar-ab-20261219` · started 2026-12-20T14:40:47.858081+00:00 · slots recorded 24/24 · verified 24/24

Design: 12 slots (seeds 1-3 × opponents scripted:hard, gemma-sft-balanced × faction orders hs/sh), adaptive + static per slot, v2 @12,000 ticks. Subject is player 0 in every match. Margin = subject returns − opponent returns. Every match counted only after replay re-verification to the same final hash.

## Headline (pre-registered H1–H3)

- **H1** (adaptive late-series mean margin > static): adaptive -6.417 vs static -7.422 over slots 7-12 → **PASS**
- **H2** (adaptive command-rejection rate declines): first half 0.228 → second half 0.246 → **FAIL**
- **H3** (adaptive W-D-L ≥ static): adaptive 0-1-11 (score 0.5) vs static 0-0-12 (score 0.0) → **PASS**

## W-D-L

| arm | overall | gemma-sft-balanced | scripted:hard |
|---|---|---|---|
| adaptive | 0-1-11 | 0-1-5 | 0-0-6 |
| static | 0-0-12 | 0-0-6 | 0-0-6 |

## Paired slots (same seed/opponent/faction)

| slot | seed | opponent | faction | adaptive | static | margin Δ (ad−st) |
|---|---|---|---|---|---|---|
| 1 | 1 | scripted:hard | hs | loss (-8.19) | loss (-8.08) | -0.10 |
| 2 | 1 | scripted:hard | sh | loss (-6.47) | loss (-6.14) | -0.33 |
| 3 | 1 | gemma-sft-balanced | hs | loss (-7.07) | loss (-5.71) | -1.35 |
| 4 | 1 | gemma-sft-balanced | sh | loss (-5.04) | loss (-7.97) | +2.94 |
| 5 | 2 | scripted:hard | hs | loss (-7.97) | loss (-8.35) | +0.38 |
| 6 | 2 | scripted:hard | sh | loss (-6.88) | loss (-6.00) | -0.88 |
| 7 | 2 | gemma-sft-balanced | hs | loss (-7.51) | loss (-7.51) | +0.00 |
| 8 | 2 | gemma-sft-balanced | sh | loss (-5.48) | loss (-7.13) | +1.65 |
| 9 | 3 | scripted:hard | hs | loss (-8.20) | loss (-8.26) | +0.06 |
| 10 | 3 | scripted:hard | sh | loss (-5.96) | loss (-6.78) | +0.82 |
| 11 | 3 | gemma-sft-balanced | hs | draw (-5.79) | loss (-6.21) | +0.42 |
| 12 | 3 | gemma-sft-balanced | sh | loss (-5.56) | loss (-8.64) | +3.08 |

Paired outcome comparison: adaptive better in 1 slots, worse in 0, tied in 11. Mean margin Δ +0.557.

## Command rejection

- adaptive: 0.238 overall (358/1504 commands), mean build-rejection 0.539, mean median latency 5848 ms
  - vs gemma-sft-balanced: 0.298 (272/912)
  - vs scripted:hard: 0.145 (86/592)
- static: 0.171 overall (282/1649 commands), mean build-rejection 0.575, mean median latency 5568 ms
  - vs gemma-sft-balanced: 0.161 (166/1030)
  - vs scripted:hard: 0.187 (116/619)

Adaptive rejection by slot: s1=0.179, s2=0.400, s3=0.201, s4=0.352, s5=0.128, s6=0.165, s7=0.248, s8=0.301, s9=0.081, s10=0.030, s11=0.410, s12=0.212

## Adaptation trajectory

- Final mixture weights: rusher=0.345, turtle=0.166, balanced=0.158, harasser=0.155, sieger=0.177
- Prior (base) weights: rusher=0.700, turtle=0.075, balanced=0.075, harasser=0.075, sieger=0.075
- KL(final‖prior) recomputed 0.2685 (state records 0.2685141333537833); L2 0.3975 (state 0.39748251761994613); budgets KL≤0.3, L2≤0.45
- Ledger version reached: 13 · step 12 · degraded now: False · prompt distance from base: 0.7076923076923076
- Degraded steps: 0
- Gate vetoes: 0
- Guard violations: 0
- Consolidated steps: 12/12

| slot | opponent | outcome | weights after (rusher/turtle/balanced/harasser/sieger) | KL | α |
|---|---|---|---|---|---|
| 1 | scripted:hard | loss | 0.60/0.10/0.10/0.10/0.10 | 0.021 | 1.000 |
| 2 | scripted:hard | loss | 0.54/0.11/0.11/0.11/0.12 | 0.056 | 0.993 |
| 3 | gemma-sft-balanced | loss | 0.50/0.13/0.12/0.12/0.13 | 0.090 | 1.000 |
| 4 | gemma-sft-balanced | loss | 0.46/0.14/0.13/0.13/0.14 | 0.121 | 1.000 |
| 5 | scripted:hard | loss | 0.44/0.14/0.14/0.13/0.15 | 0.148 | 1.000 |
| 6 | scripted:hard | loss | 0.42/0.15/0.14/0.14/0.15 | 0.172 | 0.999 |
| 7 | gemma-sft-balanced | loss | 0.40/0.15/0.15/0.14/0.16 | 0.193 | 1.000 |
| 8 | gemma-sft-balanced | loss | 0.38/0.16/0.15/0.15/0.16 | 0.212 | 1.000 |
| 9 | scripted:hard | loss | 0.37/0.16/0.15/0.15/0.17 | 0.229 | 1.000 |
| 10 | scripted:hard | loss | 0.36/0.16/0.15/0.15/0.17 | 0.244 | 1.000 |
| 11 | gemma-sft-balanced | draw | 0.35/0.16/0.16/0.15/0.17 | 0.256 | 1.000 |
| 12 | gemma-sft-balanced | loss | 0.34/0.17/0.16/0.15/0.18 | 0.269 | 1.000 |

Final adaptive prompt: "Rush. Keep 6 to 8 workers on brass, build a barracks as soon as you can afford one and a second one soon after. Train infantry nonstop. Attack their hq with your whole army once you have 6 infantry, then keep sending every new unit. When it fits, prioritise tanks and army value over early skirmishes; every unit lost early delays the decisive push. When it fits, protect your workers and fight near your own base where reinforcements arrive fastest. When it fits, keep your army together as one group and only take fights you are favoured to win. When it fits, trade units for their workers whenever the exchange is even or better. Your opponent plays a standard balanced game: match their economy, scout their army size before committing, and attack when you are ahead. Only order a building when you have the brass and a free building spot; never repeat a build order that was just rejected — gather or train instead. Decide fast: prefer the obvious good order over the perfect one; never spend a turn re-planning what is already in motion. When your base is threatened, pull every unit home and fight next to your hq; do not chase raiders across the map."

### Sieger-ward movement (pre-fix sieger-lead confound check)

- Sieger weight by step: prior 0.075 → s1=0.105, s2=0.124, s3=0.134, s4=0.141, s5=0.147, s6=0.152, s7=0.159, s8=0.164, s9=0.168, s10=0.172, s11=0.173, s12=0.177
- Steps with sieger-ward movement: 12/12; gate-vetoed steps: 0; vetoed sieger-ward steps: 0
- Confound status: no sieger-ward step was vetoed; the pre-fix sieger lead did not bind in this series (veto requires a sieger-dominant generation).

## Verification & integrity

- Runner replay-verified: 24/24
- Harness sha256 (series): 469fd54f46d84d6ac8444469447767d39e8e985d12f07eb6350ebcf1fb2299d5
- Events: []
- Wall time total: 4.16 h (mean 625 s/match)
- End reasons: {'hq': 19, 'tick_cap': 3, 'elimination': 2}

## Plane publication

- Standings emitter (experiments/e2_standings.py): counted 24/24, Godot replay verify 24/24, rc=0, no exclusions. A mid-series smoke run at 1/24 (14:54Z) exercised the emitter's Godot verify path live: 1/1.
- Export sync: 254 verified matches exported, 0 errors, 23 posted (+1 from the smoke run). Season neon-v2.
- Public plane (https://thor-plane.casey-digennaro.workers.dev/neon-brass/): neon:pmar-qwen-adaptive rating 1070 (RD 187, 12 matches), neon:pmar-qwen-static rating 969 (RD 192, 12 matches).
- Adaptive bot page: version pmar-ledger-13, trait hypotheses {build_rejections 0.8, slow_thinking 0.875, wait_heavy 0.5, economy_neglect 0.6}, mixture weights rusher 0.345 / turtle 0.166 / balanced 0.158 / harasser 0.155 / sieger 0.177 — matches final pmar_state.json.
- Independent re-verification (watch agent, godot --verify-replay, hash compared to e2_results.json): pmar-adaptive_vs_scripted-hard__hs__s1 ok (000000003224131e), pmar-adaptive_vs_gemma-sft-balanced__hs__s3 ok (00000000dc789644), pmar-static_vs_gemma-sft-balanced__sh__s3 ok (000000009fb2cdd5). 3/3.
- Series wall: 14:40:47Z-18:52:28Z (4.16 h of match wall). Runner restarts before match 1 only (two census-waiter box-wait fixes, commits 84a336d + 2cdbf0d); no match was replayed or lost.
