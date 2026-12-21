# PM-AR league entry: adaptive bot vs the neon-v2 field

Prepared 2026-12-20 while E2 (qwen) ran. **Both brackets have since
run (2026-12-21)**: qwen 4-14-18, plane rating 1031; llama 0-16-20,
plane rating 961 — 36/36 replay-verified each. This document is now
the record of the prep and the run; outcomes are summarised below,
full numbers in `experiments/bracket_qwen_results.md` and
`experiments/bracket_llama_results.md`.

## Outcomes (2026-12-21)

- **Qwen bracket** (`pmar-bracket-qwen-e2`,
  2026-12-20T19:02Z–2026-12-21T03:47Z): 36/36 replay-verified.
  `pmar-qwen-adaptive` went 4-14-18 — 0-0-6 vs
  scripted:hard/normal/gemma, 3-3-0 vs qwen35-rusher, 1-5-0 vs
  llama32-turtle, 0-6-0 vs nemotron30-balanced; unbeaten against
  the three LLM field seats (4-14-0). Plane rating **1031**
  (RD 81) vs the static twin's 969. Numbers:
  `experiments/bracket_qwen_results.md`.
- **Llama bracket** (`pmar-bracket-llama-e2`,
  2026-12-21T06:59Z–14:57Z): 36/36 replay-verified.
  `pmar-llama-adaptive` went 0-16-20 — survives the LLM seats to
  the tick cap, converts none. Plane rating **961** (RD 78).
  Numbers: `experiments/bracket_llama_results.md`.
- One launch fix was needed (repo dbfdb53): the game profile
  loader caps profile prompts at 600 chars vs the 1158-char
  adapted qwen prompt, so the adaptive seat is built directly
  with the E2 serving controller shape; the profile .md remains
  the human record.

## What this is

The adapted bot (`pmar-qwen-adaptive`) enters the headline neon-v2
season as a frozen league profile — the prompt PM-AR converged to,
played statically — and plays a star bracket against every field seat
of the season. Its public Glicko rating then sits in the same table,
computed by the same exporter pass, as the bots it was measured
against in E1/E2. Live adaptation continues in series mode
(`e2_series.py`); the bracket measures the converged prompt, not the
adapting process.

## The matrix (36 matches)

| Opponent | Seeds | Faction orders | Matches |
|---|---|---|---|
| scripted:hard | 1, 2, 3 | hackers-first, suits-first | 6 |
| scripted:normal | 1, 2, 3 | both | 6 |
| gemma-sft-balanced | 1, 2, 3 | both | 6 |
| qwen35-rusher | 1, 2, 3 | both | 6 |
| llama32-turtle | 1, 2, 3 | both | 6 |
| nemotron30-balanced | 1, 2, 3 | both | 6 |

Ruleset **v2 @ 12,000 ticks** (the neon-v2 headline configuration),
serial (`--parallel 1`, so decision-latency numbers stay clean),
batch id **`pmar-bracket-qwen-e2`**. Match ids:
`pmar-qwen-adaptive_vs_<opponent>__<hs|sh>__s<seed>`.

Field-vs-field pairings are deliberately excluded: they already exist
in the season (`league-20261219-b`, 90 matches) and the exporter
recomputes Glicko over the whole season chronologically, so replaying
them would double-count and add ~11 h that measures nothing about the
adaptive bot. The adaptive bot enters the rating pool at the standard
1200/350 seed against the field's evolved ratings — the correct
league-entry semantics.

## Expected duration (prep estimate; actuals in Outcomes)

**~8–11 hours serial**, from measured `league-20261219-b` wall times
(90 matches): per-opponent medians for the qwen seat — gemma 833 s,
llama 944 s, nemotron 1190 s, scripted:hard 368 s, scripted:normal
418 s; the qwen-vs-qwen mirror has no league precedent and is proxied
by the slowest qwen pairing (1190 s). Median-sum ≈ 8.2 h; scaled by
the league's mean/median ratio (1.32) ≈ 10.9 h. Add model warm-ups
and 36 replay verifications (minutes). Book the Thor window in
`SuperInstance/agent-inbox schedule/thor.md` before starting; the
runner waits for other lanes to clear the box on its own.

## The path, end to end

1. **Profile.** `experiments/league_bracket.py` writes
   `system/profiles/pmar-qwen-adaptive.md` from `pmar_state.json`:
   body = the adapted prompt; frontmatter `model: ollama:qwen3.5:9b`,
   `think: false`, `max_think_ms: 20000` (the E2 adaptive arm's
   serving). The profile name **is** the state `user_id` — the
   exporter keys PM-AR traits by `neon:<user_id>`, so any other name
   would silently lose trait attachment and split the bot's plane
   identity. (The pre-prep bracket named it `pmar-adaptive-qwen`;
   that was a live bug, fixed.)
2. **Batch.** The runner builds `results/batches/pmar-bracket-qwen-e2/batch.json`
   with exactly the 6 star pairings (controllers as the game builds
   them, via `harness/profiles.py list --json`), copies the frozen
   `pmar_state.json` snapshot into the batch dir, and plays it with
   `harness/run_batch.py --parallel 1 --resume` (resumable: finished
   matches are skipped on re-run).
3. **Standings.** `league.parse_batch` + `league.verify_batch_replays`
   — every finished match re-runs its replay under Godot and must
   reproduce its final hash — then
   `results/pmar-bracket-qwen-e2-standings.json` in the league's
   existing format, plus a `bracket` metadata block (source state
   batch/step/ledger).
4. **Export.** `system/plane/nb-exporter.mjs` picks up the standings
   file. The batch is pre-registered in `SEASON_REGISTRY`
   (`pmar-bracket-qwen-e2 → neon-v2`, committed to neon-brass-thor
   and live on the Thor). Only `verified === true, status "ok"`
   matches export; the exporter cross-checks its W-D-L against the
   standings table and errors loudly on mismatch.
5. **Traits.** The exporter attaches `trait_hypotheses`
   (= state `traits`, hypothesis → posterior weight) and
   `mixture_weights` (= state `weights`) to the adaptive bot's
   participants and stamps its version `pmar-ledger-<ledger_version>`.
   Trait source: `loadPmarTraits` scans every
   `results/batches/*/pmar_state.json`; the bracket's snapshot copy
   wins by sorted order (`pmar-bracket-…` > `pmar-ab-…`), pinning the
   traits to bracket time.
6. **Plane.** The export timer (10 min) posts results + replays to
   thor-plane. Standings: https://thor-plane.casey-digennaro.workers.dev/neon-brass/
   — the bot page for `neon:pmar-qwen-adaptive` renders the trait
   hypotheses and mixture weights per version (Worker joins
   `bot_versions` to `neon_pmar_traits` on `(bot_id, version)`).

## Run command (as run, 2026-12-21)

```sh
ssh -F ~/workspace/ssh/thor.config thor
cd ~/pm-ar-thor
python3 experiments/league_bracket.py \
  --state ~/neon-brass-thor/system/results/batches/pmar-ab-20261219/pmar_state.json \
  --dry-run          # re-validate against the final state first
python3 experiments/league_bracket.py \
  --state ~/neon-brass-thor/system/results/batches/pmar-ab-20261219/pmar_state.json
```

The runner refuses a step-0 state (unadapted base prompt) unless
`--allow-step0` is passed deliberately, refuses to overwrite a
differing profile or batch definition without `--force`, waits for
the box, warms models, and prints the head-to-head table and plane
checklist at the end.

## Verification steps

- **Before:** `--dry-run` prints 15 checks (state validity, profile
  identity/serving, template-drift, matrix completeness, batch-id
  freedom, season registration, trait payload, duration estimate) and
  writes `batch.json` + `matrix.txt` + `dry-run-report.json` to
  `~/pm-ar-thor/bracket-dryrun-pmar-bracket-qwen-e2/`. Godot-free and
  box-free; safe while another lane runs.
- **During:** `results/batches/pmar-bracket-qwen-e2/manifest.json`
  grows match by match; the LAN dashboard (thor.local/neon-brass)
  merges partial batches live.
- **After matches:** the runner reports `replay verify N/36`. If any
  finished match fails verification, the exporter will flag the W-D-L
  cross-check — investigate the failed replay; never hand-edit
  standings.
- **Plane:** within ~10 min the export timer posts; or sync manually:
  `node ~/neon-brass-thor/system/plane/export-and-post.mjs --system-dir ~/neon-brass-thor/system --out ~/neon-brass-thor/system/results/plane-outbox`.
  Check `export-report.json` (errors 0), then the public standings
  and the `neon:pmar-qwen-adaptive` bot page: version
  `pmar-ledger-<n>`, trait hypotheses and mixture weights rendered,
  rating history across the 36 matches. Spot-check one replay:
  download it from the plane and re-run Godot `--verify-replay`
  against its published `final_state_hash`.

## Prep proof (2026-12-20, step-0 state)

- Dry-run against the live step-0 `pmar_state.json`: **15/15 PASS**,
  36-match matrix generated (`bracket-dryrun-pmar-bracket-qwen-e2/`).
- Exporter leg proven on a synthetic bracket batch in a temp system
  dir (2 fabricated verified matches): exported with 0 errors /
  0 warnings; adaptive participant carried traits + weights with
  version `pmar-ledger-1`; field bots carried profile-hash versions;
  Glicko computed (win vs scripted:hard 1200 → 1324).
- `trait-sync --dry-run` against the live system dir: payload valid,
  `neon:pmar-qwen-adaptive pmar-ledger-1`.
- Season pre-registered (`nb-exporter.mjs`, Thor + GitHub) and a
  `ROUND_DEFS` entry added to `league.py` so the LAN dashboard shows
  the bracket as its own round.

## Honest edges

- **Serving delta:** E2's controller sets `max_tokens: 384`; the
  game's profile format has no `max_tokens` key, so league play uses
  the game default. `think: false` and the 20 s cap do carry over.
  The bracket bot is therefore the E2 bot modulo one serving knob
  the profile format cannot express — recorded here rather than
  silently absorbed.
- **Frozen, not adapting:** the bracket plays the converged prompt
  statically. Cross-match adaptation *during* league play is series
  mode's question (E2), not the bracket's.
- **E2's own plane presence** is separate: `e2_series.py` emits no
  league-format standings. That gap is closed by
  `experiments/e2_standings.py` (2026-12-20): it re-verifies every
  finished E2 replay under Godot, emits
  `pmar-ab-20261219-standings.json` in league format (adaptive and
  static as two plane bots, `neon:pmar-qwen-adaptive` /
  `neon:pmar-qwen-static`), registers the static profile, and
  derives the season from the batch's own configs (v2 @12,000 ->
  neon-v2; the batch was already registered). Run at E2 completion:
  `python3 experiments/e2_standings.py --batch pmar-ab-20261219`.
  The bracket path remains complete standalone.
- **Trait freshness:** the exporter stamps the *current* trait
  payload on every export, so a later state (e.g. the llama series
  reusing the qwen user_id — it won't; subjects have distinct
  user_ids) or a re-export after further qwen adaptation would
  restamp bracket matches to the newer ledger version. The bracket's
  snapshot copy pins the payload until the state file changes.
