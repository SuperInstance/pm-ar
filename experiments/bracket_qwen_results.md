# League bracket results — qwen (pmar-qwen-adaptive, frozen E2 prompt)

Batch `pmar-bracket-qwen-e2` · ran 2026-12-20T19:02Z–2026-12-21T03:47Z · 36 matches, replay verify 36/36 (league verify_batch_replays) · season neon-v2

The bracket froze the E2 qwen adaptive bot's final prompt (1158 chars, ledger 13, step 12; weights rusher 0.345 / turtle 0.166 / balanced 0.158 / harasser 0.155 / sieger 0.177) as league profile `pmar-qwen-adaptive` and played it statically against the six neon-v2 headline field seats (seeds 1–3 × both faction orders, v2 @12,000 ticks). Serving mirrors the E2 arm (Ollama qwen3.5:9b, think off, 20 s think cap, max_tokens 384).

Launch note: the game's profile loader caps profile prompts at 600 chars, so the adaptive seat is built directly with the E2 serving controller shape (repo dbfdb53) — the exact converged prompt plays; the profile .md remains the human record. E2 match configs already carried this prompt directly (slot 12 ran and verified at 1158 chars), so bracket serving is comparable to E2 serving.

## Results (W-D-L for pmar-qwen-adaptive)

| opponent | W-D-L |
|---|---|
| scripted:hard | 0-0-6 |
| scripted:normal | 0-0-6 |
| gemma-sft-balanced | 0-0-6 |
| qwen35-rusher | 3-3-0 |
| llama32-turtle | 1-5-0 |
| nemotron30-balanced | 0-6-0 |
| **overall** | **4-14-18** |

All 18 losses are to the scripted seats and Gemma (the field's top three). Against the three LLM field seats the adapted bot is unbeaten: 4 wins, 14 draws, 0 losses in 18 matches — every LLM-vs-LLM match reached the 12,000-tick cap, so wins/draws split on the cap returns margin.

## Plane

- Standings landed 2026-12-21T03:46:56Z; the 10-minute export timer posted all 36 matches before the watch agent's manual sync (290 exported, 0 errors, 0 new on re-sync).
- Public rating after bracket: **1031 (RD 81)**, 48 matches total (12 E2 + 36 bracket). For reference on the same ladder: qwen35-rusher 1005, pmar-qwen-static 969 (E2 only), llama32-turtle and nemotron30-balanced below.
- Bot page shows version pmar-ledger-13 with trait hypotheses {build_rejections 0.8, slow_thinking 0.875, wait_heavy 0.5, economy_neglect 0.6} and the final mixture weights.
- Independent re-verification (watch agent, godot --verify-replay vs standings hashes): pmar-qwen-adaptive_vs_qwen35-rusher__hs__s2 ok (00000000038bd98e), pmar-qwen-adaptive_vs_llama32-turtle__hs__s2 ok (000000009195b44d), pmar-qwen-adaptive_vs_scripted-normal__sh__s3 ok (00000000a407f6ed). 3/3.

## Reading

The adapted prompt did not beat the scripted/Gemma tier (nobody in the LLM field does), but it separated from its own static twin's peer group: unbeaten against the three LLM seats including a 3-3-0 against qwen35-rusher, the same base model playing its unadapted rusher profile. The E2 A/B (adaptive 0-1-11 vs static 0-0-12, paired margin +0.56) and the bracket agree in direction: adaptation bought margin and cap-draws against LLM peers, not wins against the scripted ceiling.
