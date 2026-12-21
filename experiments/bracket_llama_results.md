# League bracket results — llama (pmar-llama-adaptive, frozen E2 prompt)

Batch `pmar-bracket-llama-e2` · ran 2026-12-21T06:59Z–14:57Z (matches 08:17Z–14:55Z after box-waiting ~80 min behind the wide census lanes) · 36 matches, replay verify 36/36 · season neon-v2

The bracket froze the E2 llama adaptive bot's final prompt (890 chars, ledger 13, step 12; weights rusher 0.187 / turtle 0.286 / balanced 0.204 / harasser 0.135 / sieger 0.187) as league profile `pmar-llama-adaptive` and played it statically against the six neon-v2 headline field seats (seeds 1–3 × both faction orders, v2 @12,000 ticks). Serving mirrors the E2 arm (Ollama llama3.2:3b via the direct E2 seat, per repo dbfdb53 — the 890-char prompt exceeds the game profile loader's 600-char cap, so the seat is built directly; the profile .md remains the record).

## Results (W-D-L for pmar-llama-adaptive)

| opponent | W-D-L |
|---|---|
| scripted:hard | 0-0-6 |
| scripted:normal | 0-0-6 |
| gemma-sft-balanced | 0-0-6 |
| qwen35-rusher | 0-4-2 |
| llama32-turtle | 0-6-0 |
| nemotron30-balanced | 0-6-0 |
| **overall** | **0-16-20** |

No wins. All 20 losses are to the scripted seats, Gemma, and two tick-cap margins vs qwen35-rusher (sh s2/s3). Against the three LLM field seats: 0-16-2 — it draws llama32-turtle and nemotron30-balanced at the cap every time but cannot convert any cap margin into a win, unlike the qwen bracket bot (4-14-0 vs the same three seats).

## Plane

- Standings landed 2026-12-21T14:56:45Z; export timers posted all 36 matches before the watch agent's manual sync (350 exported, 0 errors, 0 new on re-sync).
- Public rating after bracket: **961 (RD 78)**, 48 matches total (12 E2 + 36 bracket). The static twin sits at 997 (RD 203, E2 only) — the adaptive bot's lower point estimate comes with far tighter RD after 36 more rated matches against the strong field; the two are not separable on rating alone.
- Bot page shows version pmar-ledger-13 with trait hypotheses {build_rejections 0.364, slow_thinking 0.143, wait_heavy 0.5, economy_neglect 0.875} and the final mixture weights.
- Independent re-verification (watch agent, godot --verify-replay vs standings hashes): pmar-llama-adaptive_vs_qwen35-rusher__sh__s2 ok (000000003307f038, winner 1); pmar-llama-adaptive_vs_llama32-turtle__hs__s1 ok (000000004d8e6eac, draw); pmar-llama-adaptive_vs_scripted-normal__hs__s1 ok (00000000f1686155, winner 1). 3/3.

## Reading

The llama bracket agrees with its E2 A/B (H1 FAIL, H2 FAIL, H3 PASS only via one tick-cap draw): adaptation moved the mixture (KL 0.249) but llama3.2:3b's execution ceiling — ~60-64% command rejection in both arms — leaves nothing for the adapted prompt to convert. Where the adapted qwen prompt went unbeaten against the LLM field seats, the adapted llama prompt merely survives them to the cap. The deficit is model capacity, not adaptation mechanics: weights moved every step, zero vetoes, zero degraded steps, under the fixed sieger lead.
