# Neon Brass Gemma checkpoint — Thor serving configuration (shared record)

Checkpoint: akshayrakheja/neon-brass-gemma4-e2b-sft-v2g-c610 (Gemma 4 E2B SFT v2g c610).
This file is the shared evidence base for serving decisions: PM-AR and wide-experiment
programmes should read latency numbers from here so cross-programme comparisons stay
honest. Owned by the gemma-test-improve lane (coordinator-verified; seat findings in
system/gemma-eval/findings-*.md). Every row: same decision eval (eval_v2.jsonl, 300 items,
3 seeds), same drills (10 seeds), same fixed league bracket (v2@12000 vs scripted:normal +
scripted:hard, seeds 1-3, replay-verified) unless labelled otherwise.

## Trade-off table (filled as measured; blank = not yet measured)

| Variant | Eval agreement | Valid | Parse | Drills v2 mean | League W-D-L (fixed bracket) | ms/decision (median, league) | TTFT / tok-s (probe) | Memory (VRAM/RSS) | Cold load | Thermals (sustained) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ollama q4_0 (baseline, authors GGUF) | | | | | 0-12-0 vs scripted (round-2 cells) | ~1050 | | 1.6 GiB VRAM (api/ps) | | |
| llama-server q4_0, flash-attn on, KV f16, ctx 8192 | | | | | | | | | | |
| llama-server q4_0, flash-attn off | | | | | | | | | | |
| llama-server q4_0, KV q8_0 | | | | | | | | | | |
| llama-server q8_0 (local convert) | | | | | | | | | | |
| llama-server q5_k_m (local convert) | | | | | | | | | | |
| llama-server q4_k_m (local convert) | | | | | | | | | | |
| llama-server f16 (local convert) | | | | | | | | | | |
| Observation-trimmed prompts (levels T1/T2/T3) | | | | | | | | | | |
| TensorRT-LLM | | | | | | | | | | |
| MLC-LLM | | | | | | | | | | |

## Recommended configuration

_(pending measurement)_

## Method notes

- Decision eval: authors halo_task scoring unmodified (score.py/items.py), OpenAI backend,
  temperature 0.7, per-item seed = seed*100003+index. Authors bf16/H100 reference:
  agreement 0.291, valid 0.990, parse 1.000.
- League latency: median latency_ms from trace decision records; cost_ticks share reported
  alongside (thinking cost in game ticks).
- Contention discipline: all measurements taken with no league match live, or labelled
  contended. Resident services (:8001 Coder, :8002 VL, portal) never evicted.
