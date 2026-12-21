# PM-AR highlights

Real artifacts only. Every visual in this package traces to a
replay-verified match or experiment record, and every number in a
caption names its source. Built 2026-12-21, after the E2 programme
completed (qwen H1 PASS / H2 FAIL / H3 PASS; llama H1 FAIL / H2 FAIL /
H3 PASS) and both league brackets landed on the public plane
(pmar-qwen-adaptive 1031, RD 81; pmar-llama-adaptive 961, RD 78 —
checked 2026-12-21).

Records behind everything below:
[E2 qwen](../../experiments/e2_qwen_results.md) ·
[E2 llama](../../experiments/e2_llama_results.md) ·
[qwen bracket](../../experiments/bracket_qwen_results.md) ·
[llama bracket](../../experiments/bracket_llama_results.md) ·
[E1 frozen numbers](../../experiments/e1_results.json) ·
[plane ladder](https://thor-plane.casey-digennaro.workers.dev/neon-brass/) ·
[pmar-qwen-adaptive bot page](https://thor-plane.casey-digennaro.workers.dev/neon-brass/bots/neon%3Apmar-qwen-adaptive) ·
[pmar-llama-adaptive bot page](https://thor-plane.casey-digennaro.workers.dev/neon-brass/bots/neon%3Apmar-llama-adaptive)

How the frames were made: the game ships a replay renderer
(`neon-brass/scripts/make_video.sh`, Godot Movie Maker). Each moment
below is an 8 s clip at speed 1 from a recorded start tick; the frame
is the 4 s frame (start + 80 ticks at 20 ticks/s), and the HUD clock
in each frame cross-checks the tick. The capture step was replicated
verbatim in `experiments/highlights_frames.py` because the Thor's
ffmpeg (8.0.1, no libx264, no scale filter) cannot run the script's
encode step; encoding ran on a full ffmpeg. Each frame is paired with
a board-state diagram reconstructed from the trace's decision
observations at-or-before the frame tick — labelled as a
reconstruction, never passed off as a screenshot. The underlying
extractions (board state, HQ trajectory, beliefs, replay hashes) are
in [`moments.json`](moments.json).

## 1. Who is across the board? (E1)

![E1 posterior curve](e1-posterior-curve.svg)

The opponent-identification curve: leave-one-match-out archetype
accuracy and mean posterior on the true archetype, by ticks observed,
over the frozen E1 corpus (league-20261219-a, 20 matches, plus
playtest-20261219, 12 matches; 64 player samples). Identification
reaches 96.9% at 2,000 ticks against a 34.4% majority baseline, and
the mean posterior on the true archetype tracks accuracy almost
exactly — the model is not just right, it knows how right it is.
Verification note: the curve previously in this directory was computed
on a larger 83-match corpus with matched-horizon training and read
97.6% at 2,000 ticks. It has been regenerated with E1's own estimator
(train on 3,000-tick opening features, test at each horizon) on the
frozen corpus, and now reproduces the frozen horizons exactly —
76.6% @500, 84.4% @1000, 96.9% @2000, 96.9% @3000
(`experiments/highlights_e1.py` asserts this before writing).
Sources: [`e1-posterior-curve.json`](e1-posterior-curve.json);
[`experiments/e1_results.json`](../../experiments/e1_results.json)
(`e1a_opponent_id.horizons`).

## 2. How the mixture moved (E2 trajectories)

Qwen (batch `pmar-ab-20261219`, qwen3.5:9b):

![Qwen mixture weights](trajectory-pmar-ab-20261219-weights.svg)
![Qwen beliefs and rejection](trajectory-pmar-ab-20261219-beliefs.svg)
![Qwen budget spend](trajectory-pmar-ab-20261219-budget.svg)

Llama (batch `pmar-ab-llama-20261220`, llama3.2:3b):

![Llama mixture weights](trajectory-pmar-ab-llama-20261220-weights.svg)
![Llama beliefs and rejection](trajectory-pmar-ab-llama-20261220-beliefs.svg)
![Llama budget spend](trajectory-pmar-ab-llama-20261220-budget.svg)

Twelve adaptation steps each, one per adaptive match, every step
consolidated (12/12 both subjects; zero gate vetoes, zero degraded
steps, zero guard violations). Qwen started as a near-pure rusher
(prior rusher 0.700) and was pulled steadily towards the middle:
rusher 0.345, turtle 0.166, balanced 0.158, harasser 0.155, sieger
0.177 at ledger 13, spending KL 0.269 of its 0.3 cap (headroom
0.031) and L2 0.397 of 0.45 (headroom 0.053) — the budget chart shows
both subjects approaching their KL caps asymptotically, spending most
of the budget early and then inching. Llama started turtle-heavy
(prior turtle 0.550) and moved the other way: turtle 0.286, rusher
0.187, sieger 0.187, KL 0.249, L2 0.323. In both series the top
opponent posterior after every match is 1.0 on the correct archetype
(scripted vs scripted:hard, balanced vs gemma-sft-balanced) — opponent
identification was never the bottleneck. Execution was: qwen's
command-rejection rate went 0.228 → 0.246 across the halves (H2 FAIL)
and llama's 0.613 → 0.662 (H2 FAIL), which is why the beliefs panels
pair the flat gold posterior line with the blue rejection line that
refuses to fall. Sources:
[`trajectory-pmar-ab-20261219.json`](trajectory-pmar-ab-20261219.json),
[`trajectory-pmar-ab-llama-20261220.json`](trajectory-pmar-ab-llama-20261220.json)
(per-step weights, KL, recomputed L2, posteriors, match ids and final
hashes; generated by `experiments/highlights_trajectory.py` from each
batch's `e2_results.json`).

## 3. The margin story (E2 A/B, every slot)

![Margin story](margin-story.svg)

Paired margin delta (adaptive minus static twin, same seed, opponent
and faction order) for all 12 slots of both subjects — nothing
selected. Qwen's deltas turn positive and stay there: slots 7–12 are
+0.00, +1.65, +0.06, +0.82, +0.42, +3.08, giving the pre-registered
H1 pass (late-series mean margin −6.417 adaptive vs −7.422 static;
mean delta over all slots +0.557). The single outcome improvement in
either series is qwen slot 11, the draw in §4.3. Llama's chart is the
honest flat line: deltas scatter either side of zero and the late
window fails H1 by 0.040 (−6.223 vs −6.183; mean delta −0.089).
Adaptation bought qwen margin against LLM peers; for llama3.2:3b,
whose both arms reject roughly three commands in five, there was
nothing to convert. Source: [`margin-story.json`](margin-story.json)
(per-slot margins, outcomes, match ids and final hashes for both
arms; generated by `experiments/highlights_margins.py`).

## 4. Four moments

### 4.1 The adapted rusher takes the rusher's HQ apart

![Qwen bracket win vs qwen35-rusher, tick 11240](moment-qwen-bracket-rusher-win.png)
[8 s clip](moment-qwen-bracket-rusher-win.mp4) ·
[state diagram](moment-qwen-bracket-rusher-win-state.svg)

Match `pmar-qwen-adaptive_vs_qwen35-rusher__hs__s2` (batch
`pmar-bracket-qwen-e2`), frame at tick ≈11240 (clip start 11160;
HUD clock 09:21). The adapted bot — the same qwen3.5:9b base model as
its opponent, playing its ledger-13 prompt — has just ordered the
attack its frame panel shows: at tick 11128 it decided "I have 14
infantry ready and the enemy HQ is visible. I will attack the enemy
HQ with my entire infantry force" (trace decision record). At the
frame tick it fields pop 22 with a 14-unit army (700 hp) against the
rusher's pop 12 and no army at all; the rusher HQ, first damaged at
tick 11176 (2183/2200), falls to 2106 by tick 11301 and 1673 by the
12,000-tick cap, while the adapted bot's HQ is never touched
(2000/2000). At the cap, HQ percentage decides: 100% vs 76.0%, a win
with returns 0.6336 vs −1.639. It is one of three wins in a 3-3-0
series against qwen35-rusher. Beliefs in force: the frozen ledger-13
mixture (rusher 0.345 / turtle 0.166 / balanced 0.158 / harasser
0.155 / sieger 0.177; KL 0.269, L2 0.397 — `pmar_state.json` in the
bracket batch). The opponent posterior shown in state is frozen at
its last E2 value (balanced 1.0 after E2 slot 12); adaptation does
not run during the bracket, so no posterior for this opponent was
ever computed — the caption does not invent one. replay_sha256
`9d479c79af6955ec069b614c5702abaf32957e492bfcab1d2553b9a0be8cbd1d`;
final_state_hash `00000000038bd98e`. This match was independently
re-verified by Godot replay (bracket results, 3/3 sample).

### 4.2 Eleven infantry, an empty base

![Qwen bracket win vs llama32-turtle, tick 10790](moment-qwen-bracket-turtle-win.png)
[8 s clip](moment-qwen-bracket-turtle-win.mp4) ·
[state diagram](moment-qwen-bracket-turtle-win-state.svg)

Match `pmar-qwen-adaptive_vs_llama32-turtle__hs__s2` (batch
`pmar-bracket-qwen-e2`), frame at tick ≈10790 (clip start 10710;
HUD clock 08:59). At tick 10665 the adapted bot grouped 11 infantry
and sent them at the enemy HQ at (62,62) (trace decision record,
visible in the frame's tool-call panel). The honest context: the
turtle bot never got started — it gathered 0 brass and built 0 units
in 12,000 ticks (match-end stats), its pop is 0 at the frame tick,
and its frame panel shows the same degenerate unit-id list output
that caps the llama subject in §4.4. The adapted bot's 11 infantry
(523 hp) walk into an undefended base; the turtle HQ, first damaged
at tick 10730 (2126/2200), ends at 1720/2200, and the cap awards the
win on HQ percentage (returns 0.126 vs −2.5886). This is the adapted
bot's only win in a 1-5-0 series against llama32-turtle, and it is a
win over an opponent that failed to play — recorded as such.
Beliefs in force: frozen ledger-13 mixture as in §4.1.
replay_sha256
`79e4675014e96955283bd8231268eab7a84d607b0c500ee1a0ed3fdea873d0e2`;
final_state_hash `000000009195b44d`. Independently re-verified by
Godot replay (bracket results, 3/3 sample).

### 4.3 Outnumbered four to one, HQ untouched

![Qwen E2 draw vs Gemma, tick 11500](moment-qwen-e2-gemma-draw.png)
[8 s clip](moment-qwen-e2-gemma-draw.mp4) ·
[state diagram](moment-qwen-e2-gemma-draw-state.svg)

Match `pmar-adaptive_vs_gemma-sft-balanced__hs__s3` (batch
`pmar-ab-20261219`, E2 slot 11), frame at tick ≈11500 (clip start
11420; HUD clock 09:34). This is the qwen series' only non-loss, and
the frame shows why it is a draw rather than a win: at the frame tick
the adaptive bot has pop 14 and a 10-unit army (487 hp) against
Gemma's pop 60 and 18-unit army (1890 hp); over the match it gathered
1,800 brass to Gemma's 6,870 and built 12 units to 39 (match-end
stats). Neither HQ was ever damaged (2000/2000 and 2200/2200 at the
cap), so equal HQ percentage makes it a draw. The static twin lost
the same slot at margin −6.21; the adaptive arm drew at −5.79
(delta +0.42, §3). The frame's decision panel is also the execution
story in miniature: the tick-11450 decision issued 6 commands and
all 6 were rejected (trace results); the match rejection rate was
0.410 (93/227). Beliefs: mixture in force rusher 0.3615 / turtle
0.1614 / balanced 0.1542 / harasser 0.1506 / sieger 0.1723
(`e2_results.json` slot 11 `weights_before`); posterior after this
match: balanced 1.0, ledger 12, KL 0.256. replay_sha256
`df7f2d5639d1c92b37979fcf553fe058d7194ed59e247a9a7f586e701dbdfd1d`;
final_state_hash `00000000dc789644`. Independently re-verified by
Godot replay (E2 qwen results, 3/3 sample).

### 4.4 No army, no workers, HQ under fire

![Llama E2 capacity failure, tick 5450](moment-llama-e2-capacity-failure.png)
[8 s clip](moment-llama-e2-capacity-failure.mp4) ·
[state diagram](moment-llama-e2-capacity-failure-state.svg)

Match `pmar-adaptive_vs_scripted-hard__sh__s1` (batch
`pmar-ab-llama-20261220`, E2 slot 2), frame at tick ≈5450 (clip start
5370; HUD clock 04:32). The llama adaptive bot (player 0, Suits) has
pop 0, no workers and no army; its HQ is at 1471/2200 and falling —
1350 by tick 5472, 395 by tick 5832, destroyed at tick 6015. Over
the whole match it gathered 0 brass and built 0 units (match-end
stats); its workers were gone by about tick 3762, and the frame's
decision panel shows that tick's 17,450 ms decision dissolving into a
list of unit ids, with the HQ sweep ability as its only effective
weapon (the end stats credit 8 kills and 432 value destroyed with no
army ever fielded). Its command-rejection rate this match was 0.762
(48/63), the highest of any adaptive slot in the llama series. This
is the capacity ceiling the llama verdict rests on: the adaptation
machinery worked — weights moved, posterior correct — and the model
underneath could not execute. Beliefs: mixture in force rusher
0.1046 / turtle 0.4786 / balanced 0.2366 / harasser 0.0756 / sieger
0.1046 (`e2_results.json` slot 2 `weights_before`); posterior after
this match: scripted 1.0, ledger 3, KL 0.056. replay_sha256
`48a102e3117e7468d7bdc00cd1f5a176951ab7aef6c63724920b92d9ebffa11e`;
final_state_hash `0000000046f638a8`.

## 5. The dashboard, as Casey sees it

Captured 2026-12-21 on the Thor (Firefox under Xvfb, real
`pmar.json` regenerated from the batch state files at
2026-12-21T15:41:56Z; all four series at step 12, ledger v13). The
rendered data file is [`dashboard-pmar.json`](dashboard-pmar.json);
the panel source is [`dashboard/pmar.html`](../../dashboard/pmar.html),
generated by `experiments/pmar_dashboard.py`.

iPad width (820×1180 window):

![Dashboard at iPad width](dashboard-pmar-ipad.png)

Desktop width (1440×900 window):

![Dashboard at desktop width](dashboard-pmar-desktop.png)

Scrolled to the qwen adaptation-steps table and converged prompt
(slot 11's draw and the ledger-13 prompt are visible):

![Dashboard scrolled to steps table](dashboard-pmar-ipad-scroll.png)

The panel's own footer states the provenance rule: every number is
rendered from `pmar.json`, generated from the series state files on
disk, and degraded steps are shown, not hidden. There were none to
show: both subjects read "Healthy: last step consolidated normally"
at ledger v13, with the qwen budget at KL 0.269/0.30 and L2
0.397/0.45 — the same numbers as §2, because they are the same
record.

## What this package does not claim

- The bracket wins in §4.1–4.2 are tick-cap HQ-percentage wins
  against LLM field seats, one of which (§4.2) never built a unit.
  Against scripted:hard, scripted:normal and Gemma the adapted qwen
  bot lost all 18 bracket matches; the llama bracket bot won none of
  36. The full tables are in the bracket results.
- The E2 margin improvement (§3) is a margin improvement inside
  losses: qwen adaptive went 0-1-11. H1 passed; no E2 match was won
  by either adaptive arm.
- Bracket captions carry no opponent posterior for the bracket
  opponent, because adaptation was frozen and none was computed.
- Frame ticks are clip start + 80 ticks, cross-checked against each
  frame's HUD clock; the state diagrams use each player's latest
  decision observation at-or-before the frame tick (observation ticks
  are printed on each diagram).
