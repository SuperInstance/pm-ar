# LoRA-basis feasibility spike

**Question.** Can the Gemma SFT checkpoints serve as PM-AR basis-bank
bases behind the `ModelBackend` protocol — i.e. can the prompt-level
strategy mixture become a weight-space mixture ΔW_u = Σ w_m ΔW_m?

**Verdict: feasible, with one training programme in the way.** The
serving and guard machinery is wired and tested
(`pm_ar/adaptation/peft_backend.py`); what does not exist yet is a set
of *parallel strategy bases on a common base*. The published
adapters are sequential SFT rounds, not strategy variants. Everything
below is measured on the real adapter files unless marked estimate.

## What exists (measured)

Two public LoRA adapters from the Neon Brass authors
(`akshayrakheja/neon-brass-gemma4-e2b-sft-v2f-c360`,
`-v2g-c610`), each 96.7 MB, r=32, α=64, all-linear targets
(q/k/v/o/gate/up/down) on the text tower of Gemma-4-E2B-it. Both
files were downloaded and sha256-verified against their HF LFS oids.
ΔW geometry, streamed per module (`experiments/lora_spike.py`,
results in `experiments/lora_spike_results.json`):

| quantity | v2f | v2g |
|---|---|---|
| modules | 205 | 205 |
| ΔW dimension | 1.836 B params | 1.836 B |
| ‖ΔW‖₂ | 5.11 | 4.98 |
| largest module | layer-28 gate_proj (0.76) | layer-26 gate_proj (0.75) |
| effective rank of largest module | 8.7 / 32 | 8.2 / 32 |
| energy by type | gate 3.29, up 3.09, q 1.64, down 1.22, o 1.12, k 0.37, v 0.32 | gate 3.22, up 3.02, q 1.62, down 1.14, o 1.10, k 0.36, v 0.32 |

Three readings matter for PM-AR:

1. **Round-to-round cosine is 0.075.** Successive SFT rounds are
   nearly orthogonal in ΔW space (caveat: v2g is relative to
   v2f-merged weights, v2f to v2d-merged — the vectors share a
   parameter space, so the cosine is a direction-alignment measure,
   not a same-base orthogonality proof). If *sequential* rounds
   already explore near-orthogonal directions, parallel
   strategy-conditioned rounds have every chance of clearing the
   spec's basis-orthogonality gate (|cos| ≲ 0.3). This is the single
   most encouraging number in the spike.
2. **Effective rank ≈ 8 of 32.** One adapter's largest module uses
   about a quarter of its rank budget. A strategy basis does not need
   r=32; r=8–16 bases would be 2–4× smaller and faster to train,
   with headroom to spare. (Per-module-type energy is MLP-dominated:
   gate+up carry ~64% of ‖ΔW‖².)
3. **Dense bank maths does not scale to 1.8 B-dim bases — streamed
   Gram maths does.** Stacking five bases densely is ~37 GB of
   float32. But the divergence guard only needs
   ‖Σ(w−w0)_m ΔW_m‖, which factorises through the 5×5 Gram matrix
   G[i,j] = ⟨ΔW_i, ΔW_j⟩. Precompute G once (streamed; ~22 s CPU for
   a 5-basis synthesis pass measured here, seconds on GPU), then
   every guard check is O(M²) arithmetic. `PeftBackend.gram_matrix /
   mixture_l2 / pairwise_cosine` implement this; tests assert Gram
   L2 equals dense L2 exactly on the fake backend.

## What it would take

1. **A common base.** Serve from the published merged model
   (`-v2g-c610-merged`, already the league's GGUF source) and train
   strategy bases on top of it — no 9 GB base download needed beyond
   the merged weights (~4–5 GB bf16 text+vision; the GGUF on the
   Thor is 3.3 GB but training needs safetensors).
2. **Five parallel LoRA runs** (rusher / turtle / balanced / harasser
   / sieger) on strategy-filtered SFT data built from league traces:
   our corpus already carries archetype labels per player-sample
   (E1's identifiability result, 98.4%, says the labels are real).
   Each run mirrors the authors' recipe (r=32, ~600 steps).
   *Estimate, to be probed:* 1–3 h per run on the Thor (E2B LoRA,
   bf16, batch 8–16); a 20-step timing probe settles it before
   committing. Data build: format traces as obs→tool-call SFT pairs
   in the authors' chat template — a day of pipeline work, mostly
   mechanical.
3. **Serving.** PEFT in-process on the Thor (torch 2.11.0 + peft
   0.21.2 already installed; adapters declare peft 0.22.0 — load
   compatibility to verify in the probe). Synthesis per match via
   `add_weighted_adapter` (linear) — the mixture changes between
   matches, never mid-match, so synthesis cost is irrelevant.
   *To measure in probe:* transformers generate latency vs the
   Ollama GGUF path (median 1.6–1.95 s/decision today; think cap is
   20 s, so even 3× slower is playable).
4. **Guard + gate unchanged.** KL term reads mixture weights (same
   as prompt level); L2 term reads Gram-based ΔW distance with a
   LoRA-scale budget (‖ΔW‖ ≈ 5 per basis, so the spec's default
   0.25 cap would need rescaling to ~1.0–1.5 — calibrate from the
   measured Gram matrix, as the game budget was calibrated).

## Costs summary

| item | cost | status |
|---|---|---|
| bank storage (5 adapters) | 483 MB | measured |
| Gram precompute | ~22 s CPU / seconds GPU | measured (CPU) |
| merged base weights | ~4–5 GB download | estimate |
| 5 LoRA training runs | 5–15 h Thor total | estimate — probe first |
| SFT data pipeline | ~1 day | estimate |
| serving latency delta vs GGUF | unknown | measure in probe |
| code | done: `peft_backend.py` + tests | measured (39 tests green) |

## Probe plan (next step, ~1 h box time)

Download merged safetensors; load with peft 0.21.2; time (a) adapter
load + weighted synthesis, (b) 20 training steps, (c) 50 generations
vs GGUF latency. If (b) extrapolates past 3 h/run or (c) past ~6 s
median, rethink (smaller r, or merge→GGUF per series instead of
in-process PEFT). No probe has been run yet — this spike is
assessment + wiring only, per its brief.
