# Playtest — PM-AR cold-user protocol

Cold-user playtest directed by Casey ("play test when you got it
going", 2026-12-19). Standard: `PLAYTEST.md` in
SuperInstance/neon-brass-thor — the playtester is not the builder,
every cell carries evidence (a file, a hash, a number, an HTTP
status), deficits lead, small deficits are fixed and re-verified,
large ones are owned in plain words.

This file is the **protocol**, prepared 2026-12-20 while E2 (qwen)
runs. The **run** happens after E2 qwen completes, executed by a
zero-shot agent that has not built PM-AR. Prep verified every
fixture executes; prep did not playtest the programme. The runner
writes its report into the "Run report" section at the bottom of
this file, fills the deficits log, and pushes. Protocol cells are
immutable during the run — a cell that cannot be executed as written
is itself a deficit (log it, fix the doc, re-run the cell).

## Run gates (all must hold before cell 1)

1. **E2 qwen complete.** On the Thor:
   `~/neon-brass-thor/system/results/batches/pmar-ab-20261219/e2_results.json`
   holds 24 slot entries (12 slots × adaptive+static) and the series
   log ends "E2 series complete". If fewer, stop: the run is gated,
   report the count and wait. Do not start a second E2.
2. **Box window booked.** Book the Thor in
   `SuperInstance/agent-inbox schedule/thor.md` (lane
   `pm-ar-playtest`, planned duration, check-by time). Yield to
   Casey interactive use and to any lane whose booking is live.
3. **Playtest isolation.** All live playtest matches use batch ids
   starting `pmar-playtest-`. Never write into
   `pmar-ab-20261219`, never hand-edit `e2_results.json`,
   `pmar_state.json`, standings, or plane data. Fixes go in code or
   docs, then the cell re-runs.
4. **Scratch.** Evidence lives in `~/pmar-playtest/` on the Thor
   (and the runner's local clone for off-box cells). Every cell
   names the exact evidence file to capture there.

## Deficits found during prep (2026-12-20, fixed + re-verified)

Prep ran the stranger path verbatim and the drill's first execution.
These are prep deficits, already fixed; the run re-verifies each
fix through its cell. The runner appends new deficits to the log
below — same format, continuing the numbering.

1. **The sieger base could never lead.** Its lead text named no
   barracks, so a sieger-dominant mixture's synthesised prompt was
   consensus-gate-vetoed and the bot would keep its previous prompt
   forever (gate veto recorded, adaptation silently frozen). Found
   by `playtest_drill.py` check `adversarial.gate_allows_base_sieger`
   on its first run. Fixed the lead text (barracks + factory);
   drill 36/36, tests green. Note: the Thor's in-flight E2 copy
   still carries the old lead until redeploy — the base prompt is
   rusher-led so E2's static twin is unaffected; do not redeploy
   mid-series (prompt text is part of the adaptive arm).
2. **The stranger E1 path died with a traceback.** Fresh clone +
   README's E1 command → `FileNotFoundError: data/traces` (the
   corpus is gitignored and was documented nowhere a stranger
   could find). Fixed: corpus preflight exits 2 naming the fix,
   `experiments/make_synthetic_corpus.py` gives an off-box smoke
   path, README states corpus provenance.
3. **Headline E1 no longer reproduced from `data/traces`.** The
   local corpus had grown to 83 matches (league-20261219-b added
   after E1 froze): unfiltered run gives 98.2% @2000 (n=166) and
   84.9% identifiability, not the headline 96.9%/98.4% (n=64).
   Fixed: `--batches` filter; frozen reproduction
   (`league-20261219-a,playtest-20261219`) verified 0 diffs
   against committed `e1_results.json`.
4. **A synthetic E1 run clobbered headline results.**
   `e1_offline.py` always wrote `experiments/e1_results.json`.
   Fixed: synthetic corpora write `e1_results_synthetic.json` and
   stamp `"synthetic_corpus": true`.
5. **E3's isolation cell passed via the wrong mechanism.** The
   6-decision noisy match routes to the degraded path
   (dead-backend honesty, α=0.0), so the cell no longer falsified
   the consolidation gate README claimed ("α = 0.10, gate held";
   committed `e3_results.json` was stale by that field). Fixed:
   10-decision fixture (α=0.358, sub-gate, non-degraded), cell
   asserts not-degraded, results regenerated, README corrected.
6. **README stale in four places.** "28 tests" (actual 55), install
   line never installed the package (`pip install pytest numpy`
   works only from the repo root), E2 results path pointed at
   `experiments/e2_results.json` (actual: Thor batch dir), E3
   α=0.10. All fixed; cell 10 re-verifies every command verbatim.
7. **`pmar_dashboard.py` was Thor-hardcoded** (absolute paths, no
   CLI), so the panel could not render off-box. Fixed:
   `--system-dir`/`--out` with Thor defaults preserved.
8. **`league_bracket.py` tracebacked on a missing state file.**
   Fixed: clean exit naming the expected path.

## Protocol cells

Each cell: **Setup** (state before), **Action** (verbatim),
**Pass** (falsifiable criterion), **Evidence** (file/number to
capture in `~/pmar-playtest/`). A cell passes only on its stated
criterion; "looks right" is a fail. Times AKST unless marked UTC.

### Cell 1 — Stranger install + test path

- **Setup:** empty scratch dir; no repo checkout reused; Python
  ≥3.10 available. No Thor, no network beyond package index + git.
- **Action:** run the README "Running it" block verbatim:
  `git clone https://github.com/SuperInstance/pm-ar`, then
  `python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"`,
  then `.venv/bin/python -m pytest tests/ -q`. Then, from a
  *different* working directory, `.venv/bin/python -c "import
  pm_ar.neon_brass.adaptive"` using the clone's venv interpreter
  (proves the package installed, not cwd luck).
- **Pass:** clone succeeds; install exits 0; pytest reports
  **55 passed** (or the count README states at run time — a
  mismatch either way is a deficit); import from foreign cwd
  succeeds.
- **Evidence:** `cell1-pytest.txt` (full pytest output),
  `cell1-env.txt` (python version, pip version, clone HEAD sha).

### Cell 2 — E3 reproduction from README

- **Setup:** cell 1's clone, clean tree.
- **Action:** `.venv/bin/python experiments/e3_drift.py`; then
  `git diff experiments/e3_results.json`.
- **Pass:** all 5 cells report `"passed": true`; isolation reports
  `0 < noisy_alpha < 0.5` **and** `"degraded": false` (the gate,
  not the degraded path, held); `git diff` is empty (committed
  results reproduce byte-for-byte).
- **Evidence:** `cell2-e3-stdout.json`, `cell2-git-diff.txt`.

### Cell 3 — E1 reproduction (frozen corpus + synthetic smoke + preflight)

- **Setup:** (a) off-box clone from cell 1; (b) real corpus staged
  at `data/traces` (copy the two frozen batches from the Thor's
  `neon-brass-thor/system/results/batches/`; record source paths).
- **Action:**
  1. Off-box, no corpus: `.venv/bin/python experiments/e1_offline.py
     data/traces` — expect exit 2.
  2. Synthetic: `.venv/bin/python experiments/make_synthetic_corpus.py`
     then `.venv/bin/python experiments/e1_offline.py
     data/traces-synthetic`; check `git status`.
  3. Frozen: `.venv/bin/python experiments/e1_offline.py
     data/traces --batches league-20261219-a,playtest-20261219
     --out /tmp/e1_repro.json`; diff against committed
     `experiments/e1_results.json` (ignore only the
     `synthetic_corpus` key).
  4. Unfiltered control: same command without `--batches`,
     `--out /tmp/e1_unfiltered.json`.
- **Pass:** (1) exit 2, stderr names the missing corpus and the
  synthetic command, no traceback. (2) 8 synthetic matches written;
  E1 completes; `e1_results_synthetic.json` created with
  `"synthetic_corpus": true`; committed `e1_results.json`
  untouched (`git status` clean for it); synthetic opponent-ID
  @2000 ≥ 0.75 (pipeline smoke bound). (3) **0 diffs** vs headline:
  32 matches, accuracy@2000 = 0.96875 (n=64), identifiability =
  0.984375, crossing median 250. (4) unfiltered run reports
  matches > 32 and different numbers — proving the filter is
  load-bearing (record the numbers; they are not a deficit).
- **Evidence:** `cell3-preflight.txt`, `cell3-synthetic.json`,
  `cell3-frozen-diff.txt`, `cell3-unfiltered-summary.txt`,
  corpus file count + total bytes.

### Cell 4 — Off-box drill: kill, rollback, adversarial (stubbed)

- **Setup:** cell 1 clone. No Thor/Godot/Ollama; the drill must
  not need them (watch for any network/box access — that itself
  is a deficit).
- **Action:** `time .venv/bin/python experiments/playtest_drill.py
  --out ~/pmar-playtest/cell4`.
- **Pass:** exit 0; **36/36 checks PASS**; runtime < 120 s
  (prep measured ~0.5 s); verdict JSON `passed: true`. Spot-read
  three evidences: kill checks show weights/traits/prompt
  *identical* (not "close"), rollback weights equal the step-1
  snapshot list exactly, clamp KL ≤ 0.30 and L2 ≤ 0.45.
- **Evidence:** `cell4/playtest_drill.json`, `cell4-stdout.txt`.

### Cell 5 — Live kill-at-slot: dead backend mid-series (Thor)

- **Setup:** gates green; Thor window booked; E2 qwen batch
  untouched. Playtest batch `pmar-playtest-killrollback`.
- **Action:** on the Thor, from `~/pm-ar-thor` (repo copy at the
  pushed HEAD — record its sha; redeploy from the pushed repo if
  stale, series boundary only):
  `python3 experiments/e2_series.py --subject qwen --batch-id
  pmar-playtest-killrollback --opponents scripted:hard --seeds 1,2
  --kill-at-slot 2 --rollback-after-slot 3 --rollback-to-step 1`
  (4 slots × 2 arms = 8 matches; expect ~1.5–2.5 h serial;
  resumable — re-running skips finished matches). While it runs,
  watch `pmar_state.json` after slot 2.
- **Pass:** in the batch `e2_results.json`: slot 2 adaptive entry
  has `killed_backend: true` and `adaptation.degraded: true` with
  a non-empty `failure_reason`; its `weights_after` equals its
  `weights_before` exactly; `prompt_next` equals slot 1's
  `prompt_next`; slot 3 adaptive `weights_before` equals slot 1's
  `weights_after` (the kill left no residue); `pmar_state.json`
  written after slot 2 shows `"degraded": true`; the static arm
  of slot 2 played normally (kill touches the adaptive arm only);
  no match hangs (series completes or is resumable at check-by).
- **Evidence:** `cell5-e2_results.json` (copy), `cell5-state-after-slot2.json`,
  series log tail, wall time per match.

### Cell 6 — Live rollback exactness (Thor, same batch)

- **Setup:** cell 5's batch (rollback fires after slot 3).
- **Action:** inspect `e2_results.json` events + slot 4; also read
  the final `pmar_state.json`.
- **Pass:** an event `{"type": "rollback", "after_slot": 3,
  "to_step": 1}` exists; its `weights_after` equals slot 1
  adaptive `adaptation.weights_after` exactly (list equality);
  its `prompt_next` equals slot 1's `prompt_next` (string
  equality); slot 4 adaptive `weights_before` equals the
  rolled-back weights; slot 4 consolidates normally
  (`degraded: false`); ledger version in final state is greater
  than slot 3's (rollback committed, not rewound silently).
- **Evidence:** `cell6-rollback-event.json` (extract),
  `cell6-final-state.json`.

### Cell 7 — Dashboard panel renders real state

- **Setup:** (a) off-box fixture; (b) live Thor after cells 5–6
  (and after E2's own dashboard regeneration).
- **Action:**
  1. Fixture: run the README dashboard block verbatim
     (`--emit-dashboard-fixture`, `pmar_dashboard.py
     --system-dir`, copy `pmar.html`, `http.server`), open the
     page, screenshot at desktop and phone widths.
  2. Live: open `http://192.168.0.78/neon-brass` (fallback
     `http://thor.local/neon-brass`), follow the PM-AR panel
     link, screenshot. On the Thor, regenerate:
     `python3 ~/pm-ar-thor/experiments/pmar_dashboard.py` and
     record `pmar.json`'s `generated_at`.
  3. Three-way check: panel numbers vs `pmar.json` vs
     `pmar_state.json`/`e2_results.json` on disk — weights,
     traits, KL + headroom, step count, degraded banner, A/B
     table (played/W/D/L over verified matches only).
- **Pass:** fixture page renders the fixture series with the
  killed step visible as DEGRADED (not hidden), weights summing
  to 1.000, headroom = cap − value. Live page: every rendered
  number matches disk to displayed precision; degraded banner
  present iff last step degraded; A/B counts equal an independent
  recount from `e2_results.json` slots with `verified: true`
  (runner's own script, not `pmar_dashboard.py` code); page loads
  with no console errors and no "Could not load pmar.json".
  A missing panel link from the LAN dashboard is a deficit.
- **Evidence:** `cell7-fixture-*.png`, `cell7-live-*.png`,
  `cell7-three-way.txt` (panel vs json vs disk values),
  `cell7-recount.py` + output.

### Cell 8 — Plane trait page correctness

- **Setup:** E2 standings emitted (`python3
  experiments/e2_standings.py --batch pmar-ab-20261219` on the
  Thor, per STATE.md item 1) and one export cycle elapsed
  (≤10 min timer, or manual sync per docs/league-entry.md).
  Record `export-report.json` errors.
- **Action:** fetch
  `https://thor-plane.casey-digennaro.workers.dev/neon-brass/`,
  then bot pages
  `.../neon-brass/bots/neon%3Apmar-qwen-adaptive` and
  `.../neon-brass/bots/neon%3Apmar-qwen-static`. Download one
  adaptive replay from the plane; `sha256sum` it; on the Thor
  re-run Godot `--verify-replay` against its published
  `final_state_hash`.
- **Pass:** export errors = 0. Standings list both pmar bots with
  match counts equal to verified-ok slots in `e2_results.json`
  (adaptive 12 minus any degraded/unverified, static 12).
  Adaptive bot page: a version row `pmar-ledger-<n>` where `<n>`
  equals `ledger_version` in the batch `pmar_state.json`; its
  trait hypotheses and mixture weights equal the state file's
  `traits`/`weights` to rendered precision (all 4 traits, all 5
  weights; sums ≈1). Static bot page: trait/weight cells show
  "—" (no trait leakage onto the static twin). A field bot page
  (e.g. qwen35-rusher) still shows "—". Replay sha256 matches
  the published `replay_sha256`; Godot re-simulation reproduces
  `final_state_hash`. Pre-emission honesty (check before
  emitting, or from the prep record): no pmar bot was listed
  before emission — absence was honest, not stale.
- **Evidence:** `cell8-standings.txt`, `cell8-bot-adaptive.txt`,
  `cell8-bot-static.txt`, `cell8-replay-sha.txt`,
  `cell8-export-report.json`.

### Cell 9 — E2 results integrity (independent recomputation)

- **Setup:** E2 qwen complete (gate 1). Runner writes its own
  analysis script from raw `e2_results.json` + traces; it must
  not import `e2_analyze.py`/`e2_standings.py` logic.
- **Action:** recompute per-arm W-D-L (verified matches only),
  mean margin overall and late-half (slots 7–12), rejection-rate
  trajectory per adaptive slot, weight trajectory from
  `adaptation.weights_after`; answer H1/H2/H3 as pre-registered
  in `e2_series.py`. Cross-check every adaptive slot's
  `weights_before` against the previous adaptive slot's
  `weights_after` (chain integrity), and `kl_from_prior` against
  recomputed KL(weights_after, base weights [0.7, 0.075×4]).
- **Pass:** recomputed W-D-L and margins match the standings
  emitter's table exactly; weight chain has no breaks; KL values
  match recomputation to 1e-9; H1/H2/H3 verdicts stated with
  numbers (a negative verdict is a pass for this cell — the cell
  falsifies reporting integrity, not the hypothesis). Any
  degraded adaptive slot is excluded from W-D-L and named.
- **Evidence:** `cell9-recompute.py`, `cell9-verdicts.txt`.

### Cell 10 — Docs accuracy: every command verbatim

- **Setup:** scratch clone (cell 1) + Thor checkout.
- **Action:** extract every runnable command from `README.md`,
  `STATE.md`, `docs/league-entry.md`, `docs/lora-feasibility.md`,
  `docs/serving-config-adopted.md`, and this file. Run each
  verbatim in its stated context (off-box commands off-box;
  Thor commands on the Thor). Thor-only commands that would
  start matches (`league_bracket.py` real run, `e2_series.py`
  without playtest batch id) are run only in their documented
  safe form (`--dry-run`, `--help`, missing-state preflight) —
  record that substitution explicitly. Check every numeric claim
  in README/STATE against its source file (test count, E1 table,
  E3 α, quarantine reading 9, posterior 1.0s, 36-match bracket,
  15 dry-run checks).
- **Pass:** every command exits as documented (0, or the
  documented refusal); no traceback where a clean error is
  promised; every numeric claim matches its evidence file.
  Each mismatch is a deficit: fix the doc (or the code, if the
  doc is right), re-run the command, record both.
- **Evidence:** `cell10-commands.txt` (command, context, exit
  code, output tail), `cell10-claims.txt`.

### Cell 11 — League bracket dry-run re-validation

- **Setup:** final E2 `pmar_state.json` (step > 0); Thor.
- **Action:** docs/league-entry.md run command, dry-run leg only:
  `python3 experiments/league_bracket.py --state
  ~/neon-brass-thor/system/results/batches/pmar-ab-20261219/pmar_state.json
  --dry-run`. Also the refusal leg: point `--state` at a step-0
  state (drill fixture state with step edited to 0 in scratch —
  never edit the real state) without `--allow-step0`.
- **Pass:** dry-run prints 15/15 checks PASS and writes
  `batch.json` + `matrix.txt` + `dry-run-report.json`; matrix is
  36 matches (6 opponents × seeds 1–3 × both faction orders);
  profile name in the report is `pmar-qwen-adaptive` (== state
  `user_id`); trait payload version is `pmar-ledger-<n>` matching
  state. Step-0 refusal exits non-zero with the documented
  message and writes no profile/batch.
- **Evidence:** `cell11-dry-run-report.json`, `cell11-refusal.txt`.

### Cell 12 — Publish & hygiene

- **Setup:** run complete, report drafted below.
- **Action:** fresh clone of `SuperInstance/pm-ar` from GitHub;
  secret sweep over the tree (key-shaped patterns, tokens,
  `.env`, private keys); `git status` clean in the runner's
  clone; confirm no playtest scratch, venvs, `data/`, or
  `*.bak*` files were committed; confirm STATE.md item 4 now
  records the run outcome.
- **Pass:** clone succeeds at the pushed HEAD; sweep clean;
  PLAYTEST-PMAR.md run report + deficits log are in the pushed
  tree; STATE.md updated in the same push.
- **Evidence:** `cell12-clone.txt`, `cell12-sweep.txt`, pushed
  commit sha.

## Deficits log (runner appends; prep entries 1–8 above)

Format per deficit — mirror PLAYTEST.md: found with evidence,
fixed where small, re-verified, or owned open.

| ID | Cell | Deficit (evidence) | Severity | Fix (commit) | Re-verified (evidence) | Status |
|---|---|---|---|---|---|---|
| D9 | 1–6, 9–11 (execution cells) | Playtest execution cells cannot run: runtime execution-risk flag on clones awaiting Casey's go-ahead. Run attempted twice; read-only cells done (9 PASS, 7/8 partial-pass). Evidence: ~/workspace/pmar-playtest-evidence/ (workspace, not in repo). | blocks-claim | open — needs Casey's go-ahead to execute repo code; no text-op fix | — (pending go-ahead; execution cells not run) | open |
| D10 | 10 | Stale status text: README "E2 — Live A/B series (running)" + "being measured"; STATE header 2026-12-20 "E2 qwen still running", E2 RUNNING bullet, items 2/3/4/5 pre-completion; docs/league-entry.md "No matches have been run". E2 + both brackets finished 2026-12-20/21. | docs | e97d27dd40ab2529b20f805467dc337d731d6956 (README verdicts), 4b28c6b61f9f39967797e0d9b029c1b048eb4a35 (STATE 2026-12-21, items 2/3 DONE, item 4 blocked, item 5 partial), 289941199a71729724d2483e3957557d4d209740 (league-entry outcomes) | gh api readback byte-identical to edited text (md5 README 0b804fd33c0c06eee22e053b26a8e828, STATE 8cae5de3c14c978c734b2f77cdf83dfc, league-entry a8ae333a349dd53524907fdcce39a9fe); stale strings absent on grep | fixed |
| D11 | 5–7, 11 (Thor cells) | Thor tree ~/pm-ar-thor/ stale for non-live files: experiments/pmar_dashboard.py, e1_offline.py, e3_drift.py md5-mismatched HEAD; playtest_drill.py, make_synthetic_corpus.py, tests/ (5 files), PLAYTEST-PMAR.md missing. Live-path files (e2_series.py, pm_ar/neon_brass/strategy_bases.py, e2_standings.py, league_bracket.py) already matched HEAD. | blocks-claim | file copy from repo HEAD 2026-12-21 (gh api base64 → Thor; live-path 4 verified equal, untouched) | md5 HEAD == Thor for all 11 redeployed files — table below | fixed |
| D12 | 9, 10 | H2 quoted without its definition: H2 is the pooled rate (total rejected commands ÷ total commands issued, first half vs second half), not a per-slot mean; README/STATE quoted H2 verdicts without naming the pooled definition. | docs | e97d27dd40ab2529b20f805467dc337d731d6956 (README E2 section + cross-programme coordination), 4b28c6b61f9f39967797e0d9b029c1b048eb4a35 (STATE E2 bullet, qwen/llama DONE bullets, programme-complete line, item 2) | gh api readback: "pooled rejected/commands" present at every H2 quote in README + STATE (grep, 2026-12-21) | fixed |

D11 md5 evidence (2026-12-21; repo HEAD vs Thor ~/pm-ar-thor/, after copy; live-path files verified equal and left untouched):

| File | md5 (HEAD == Thor) |
|---|---|
| experiments/pmar_dashboard.py | 4692a1eeae8754a0c8bb54608dafb4ee |
| experiments/e1_offline.py | ca194b5ee6dd1d45dbe14fa38a340ddd |
| experiments/e3_drift.py | a11f97b38dac4633bc8ec84445f6939e |
| experiments/playtest_drill.py | 90516da0fb89f79908da9a47bf8aef47 |
| experiments/make_synthetic_corpus.py | 3e378ee34697844fdbf1367fe8945c73 |
| tests/test_core.py | 74e8a05c21df45be008bbacf5cef98c9 |
| tests/test_e2_standings.py | bf9cf05f2e89e82af550c1ff0d5cc228 |
| tests/test_neon_brass.py | 3397aa8851fd34c8bc8274b5a9d834fa |
| tests/test_playtest_fixtures.py | 631aa41547223db1472700a3d43ea9a3 |
| tests/test_playtest_hardening.py | 774cf459e4be0bfe933c57908a48e3cd |
| PLAYTEST-PMAR.md | (this file; Thor copy md5-verified at redeploy, recorded in the fix report) |
| experiments/e2_series.py (live, untouched) | 63118db14d4060430f670d41e5ddbfe1 |
| pm_ar/neon_brass/strategy_bases.py (live, untouched) | 02b7b8e6b6c677db3960b9b45de6d29e |
| experiments/e2_standings.py (live, untouched) | 8c7c20036229e6fd17d6b86b76e9f976 |
| experiments/league_bracket.py (live, untouched) | 55dd0be806787c91df5917f4ce055e3b |

Severity: **blocks-claim** = a headline claim (adaptation honesty,
rollback exactness, plane correctness, E1/E3 numbers) is false or
unverifiable; **cosmetic** = visible but claim-safe; **docs** =
text wrong, behaviour right. Blocks-claim deficits stop the run's
verdict until fixed and re-verified, or explicitly owned by Casey.

## Run report (runner fills this in)

- Runner / date / HEAD sha at start:
- Gates: E2 slots found __/24 · box booking:
- Cell verdicts: 1 __ · 2 __ · 3 __ · 4 __ · 5 __ · 6 __ · 7 __ ·
  8 __ · 9 __ · 10 __ · 11 __ · 12 __
- Headline deficits (found, then fixed where small):
- H1/H2/H3 verdicts with numbers:
- Still open:
- Pushed: pm-ar @ ____ · STATE.md updated: yes/no

## Exact run instructions for the zero-shot agent

1. Read this file, `STATE.md`, `README.md`, `docs/league-entry.md`.
   Do not read builder transcripts; the repo is the record.
2. Verify gates 1–4. If gate 1 fails, stop and report the slot
   count — do not improvise around it.
3. Clone fresh; run cells in order 1→12. Cells 5–6 share one
   playtest batch; cell 8 needs the E2 standings emission first
   (STATE.md item 1 command); cell 11 is dry-run only — the real
   bracket is programme item 3, not this playtest.
4. On any cell failure: capture evidence first, then fix small
   (docs, preflights, fixture bugs) in a commit, re-run the cell,
   log the deficit with both evidences. Never fix by editing
   results/state/standings files. Never weaken a pass criterion
   to make a cell pass — a criterion that is wrong is a deficit
   against this protocol; log it, propose the corrected
   criterion in the report, and mark the cell BLOCKED pending
   Casey's call.
5. Time budget: cells 1–4 ≈ 30 min; cells 5–6 ≈ 2–3 h (matches);
   cells 7–12 ≈ 1–2 h. If the box window expires mid-batch,
   leave the batch resumable, update the booking check-by, and
   report partial progress honestly.
6. Finish: fill the run report, update STATE.md item 4, push to
   SuperInstance/pm-ar, verify with a fresh clone (cell 12).
   Report deficits first, wins last — perfect minus fuck-ups.
