# ESC180 Pong AI: optimization results

Everything below was measured with the tools in this folder. No result is estimated or carried over without a measurement, and where a number has a caveat it is stated next to it.

## 0. Summary

| | |
|---|---|
| Final submission | `pong_ai.py` (single file, pure Python: `math`, `random`, `time` only) |
| Baseline | `baseline_v14.py`, the version submitted before this work (md5 13e34518…) |
| Strong pool (12 bots, used for tuning) | **+5.75 +- 0.59** per 100-point game vs v14 (9.7 sigma; 576 games, fixed mode); ahead of v14 against all 12 opponents |
| Held-out pool (7 bots never tuned against) | **+1.53 +- 0.30** per 100-point game vs v14 (5.1 sigma; 224 games). These bots are much weaker (every version wins about 90% of the points), so the margin has little room to move |
| vs the official chaser, to 1000, both sides | **2000-6** (99.7% of points; 0 points lost on reachable balls) |
| Per-call time (907,379 calls) | median 7.8 us, p99 57.5 us, p99.9 119 us; 95 calls (0.01%) over 300 us; **0 timeouts** with the official wrapper |
| Changed game settings (tie-break robustness) | `max_angle` 60: **+30.6 +- 5.6** per 50-point game vs v14 (v14's margin halves; the final bot learns the angle). 10 other changed settings: equal or better than v14, none significantly worse. 0 exceptions |

**What changed vs the submitted v14**
1. **Ball tracking fix** (the main gain): paddle bounces are replayed from the exact point in the frame where the ball crossed the contact line. Before, a late-in-frame hit gave 1–2 frames of wrong velocity (up to 9 px/frame) after many opponent hits.
2. **Right-side timing fix**: when playing on the right, the left paddle has already moved this frame when the bot is called. Bounce replays now use where the left paddle was when the ball actually hit it (the old code was 1 px off, which shifts the replayed hit offset by 0.0145).
3. **Opponent replies never come back empty**: when the range of hit offsets the opponent can reach falls between two of the 11 sampled offsets, the closest sample is used. Before, the reply list came back empty in about 1% of recovery frames and 0.5% of shot evaluations; the bot then waited at the table centre and treated the shot as risk-free. Worth +1.63 +- 0.49 on its own (§7b).
4. **Tie-break robustness**, all inactive at default settings (identical games, see §6):
   - learns the max bounce angle from observed bounces (tested: locks onto 60.0° / 30.0° when the engine uses those);
   - forgets old paddle-speed counts (leaky counts), so a changed paddle speed takes over quickly;
   - detects a new game in the same Python process (centre serve + a paddle teleport) and resets the opponent model and angle.

**Tried and rejected** (details in §7): predicting where the opponent's paddle will be when I hit (worse in every form tried), a per-flight cache of shot geometry, more shots per frame.

---

## 1. Audit of the submitted bot (v14)

| Area | What the code actually does |
|---|---|
| Imports | `math` (cos, sin, sqrt, pi, floor), `random.random`, `time.perf_counter`. No NumPy, no other dependencies. |
| `_table` | Precomputes cos/sin of the paddle angle for every candidate hit offset, for both sides. |
| `_fold` | O(1) wall-reflection unfolding: arrival y and the sign of vy at arrival. |
| `_bounce` | The engine's paddle bounce (rotate, flip, rotate back), its minimum-horizontal-speed hack, and the 1.2x speedup. |
| `_replies` | Every return the opponent can make from its reachable paddle positions: (arrival y, frames) on my side. |
| `_cover` | Minimax waiting spot: the position that minimises my worst-case lateness over those returns. |
| `pong_ai` | try/except wrapper; on any exception it just follows the ball. |
| `_move` | Tracking, opponent/game model, recovery positioning, shot search, move. |
| Shot search | 41 hit offsets (edges first), at most 7 scored per frame, at least 3, stops after 0.1 ms (self-timed). Scores persist for the whole incoming flight and are re-scored in rotation (each about every 6 frames). |
| Shot score | Unreachable for the opponent = winner (1000 + margin, capped, random tie-break among comfortable winners). Otherwise: opponent margin minus a safety penalty for my worst lateness after its best reply, plus a rally-speed term (`_VXW`). |
| Opponent model | Opponent hit-offset window (last 16 hits), reaction delay (median of 9), paddle speeds (most common step), bounce speedup (median of 9). |
| Persistent state | Dicts keyed by side (left/right), so a mirror match in one process is safe. |
| Complexity per call | O(1) tracking + at most 7 x 11 bounce evaluations + O(41) best-shot pick. Bounded. |
| Division by zero | All divisions guarded (vx != 0 checks, `|ox| >= 1.2` after the engine's hack, pre-speed > 0). |

**Problems found in the audit**

1. **Tracking on paddle-bounce frames (real bug, fixed).** The tracker only replayed a paddle bounce when the frame's raw x-movement changed sign. When the ball hits late in a frame, its net movement for that frame still points toward the paddle. The tracker then took the raw (half-in, half-out) movement as the velocity. On the next frame it "replayed" a bounce from that wrong velocity. Result: 1-2 frames of a wrong velocity after many opponent hits (errors up to 9 px/frame), and wall bounces close to a paddle were also missed. In real games, 1% of frames had a wrong velocity.
2. **Learned paddle speed never forgets.** Step sizes were counted forever, so after a long match a changed paddle speed (tie-break settings, or a second match in the same process) would take a very long time to be picked up.
3. **State carries over between matches.** Nothing reset the opponent model when a new game starts in the same Python process.
4. **Max bounce angle is hard-coded (45 degrees).** If a tie-break changes it, every bounce prediction is wrong.
5. **Wall + paddle in the same sub-step (not fixed, rare).** When the ball reaches a paddle exactly in a corner, the engine reflects off the wall first. This happened in 5 of 2,992 random test states (0.17%), only with the paddle at the very top or bottom.

## 2. Game physics, derived from PongAIvsAI.py

| Quantity | Value / rule (default settings) |
|---|---|
| Table | 440 x 280 |
| Ball | 15 x 15; serve from the centre at speed 2, 18-54 degrees off horizontal, random side |
| Paddles | 10 x 70, centred at x = 20 and x = 420; move exactly `paddle_speed` (1) px per frame, clamped to the table |
| Frame order | check_point (score/serve) -> left AI + move -> right AI + move -> ball moves in `int(speed)` sub-steps of 1/int(speed) each (1 step if speed < 1) |
| What the AI sees | the ball, and its own paddle, as they were during the previous frame's ball movement. The other paddle: for the left bot, also as it was then; for the right bot, *already moved this frame* (the left AI moves first), so up to `paddle_speed` px from where it was when the ball last moved. Replaying a left-paddle hit from the right side must use the left paddle's previous position. |
| Walls | pygame integer Rects (coordinates truncated): the top wall is hit when `ball.y <= -1`, the bottom when `ball.y >= H - 14`. So the ball centre reflects at y = 6.5 and 273.5 (`bh/2 - 1`, `H - bh/2 + 1`). The ball backs off in 0.1-velocity steps, then the velocity becomes `(wall_bounce * vx * r1, -wall_bounce * vy * r2)` with dust noise `r1, r2` in `1 +- dust_error` (defaults 1.0 and 0, so just vy negated), then it re-advances. This leaves at most 0.55 px of position noise, measured. |
| Paddle hit | Ball and paddle rects overlap and the ball centre is on the facing side. The ball backs off in 0.1-velocity steps, then the angle comes from the ball-centre y: `rel = clamp((y - paddle_centre) / 70, -0.5, 0.5)`, `theta = sign * rel * 45 deg` (sign = +1 right paddle, -1 left). |
| Bounce | rotate v by theta, negate x, rotate back by -theta. If the outgoing horizontal speed is below 1, set it to 1 and keep the speed. Then multiply by 1.2 (not if the same paddle bounced last). |
| Contact line | ball centre x = 32.5 (left paddle face + 7.5) and 407.5 (right) |
| Speed | never capped; x1.2 per paddle hit; horizontal speed >= 1.2 after any hit |
| Paddle motion | does not affect the bounce at all (only where on the paddle the ball hits matters) |
| Mirroring | the left paddle uses the same maths with the angle sign flipped |

Prediction in the bot is closed-form: unfold the wall reflections between the two planes (`_fold`), O(1), any number of bounces. The bounce is the engine's formula with precomputed cos/sin.

## 3. Test harness and method

- `benchmark.py` drives the real `Paddle`, `Ball` and `check_point` classes from `PongAIvsAI.py`, with the same frame loop as `game_loop()` minus drawing. **Validated:** 4 games with identical seeds gave identical final scores in the harness and in the official `game_loop` (`python3 benchmark.py --fixed validate`; re-checked with the final bot and with the repo's own copy of `PongAIvsAI.py`). Without `--fixed`, the bot's self-timing can make two runs of the same game drift apart (one of the 4 then differed by a point).
- **Paired evaluation.** A candidate plays exactly the same (opponent, seed) games as the baseline, on both sides, to 100 points. The reported difference is the mean per-game difference with its standard error. 24 seeds x 12 strong opponents x 2 sides = 576 games per bot.
- **Opponent pools** (`opponents.py`):
  - `strong`: earlier versions of this bot and tuned variants (used for tuning).
  - `heldout`: 6 independently written bots (perfect-physics defender, edge-angle attacker, conservative, random-offset, greedy opponent-aware, from-scratch 2-ply minimax) plus the basic predictor. Never tuned against.
  - `weak`: the official chaser, a random bot and exploitable predictors.
  - `make(name)` loads a fresh module per instance, so a bot and its copy never share memory.
- The harness always calls the bots the way the course's `PongAIvsAI.py` is distributed (`Paddle.move` calls the bot directly). Copies of `PongAIvsAI.py` that switch on the thread-based timeout inside `Paddle.move` therefore behave the same in the harness; the time limit is measured separately (§10).
- **Deterministic evaluation (`--fixed`).** The bot (and the v14 baseline) self-time their search: they stop scoring shots after 0.1 ms. This Mac is an Apple M5 with 4 performance and 6 efficiency cores. With 10 worker processes most games run on efficiency cores, where the budget cuts the search short, and how the OS spreads work changes with power state (battery vs AC) and other load. Self-timed runs made hours apart were therefore not strictly comparable. `--fixed` turns the time cut-off off in every bot that has one, so each frame scores the full 7 shots. Games are then fully deterministic (checked: the same job run twice gives identical games). This equals what the bot does on an idle performance core, where 99.99% of calls finish well inside the budget (see §10). **All final comparisons in §5-§9 use `--fixed`.** Numbers from earlier self-timed runs are marked as such.
- Failure analysis (`points lost on reachable balls`): when each ball is hit, the harness checks with exact physics whether the receiver could still reach it. A point lost on a reachable ball is an avoidable defensive error.

## 4. Physics and tracking accuracy (`python3 benchmark.py physics`)

Random states (2,992 trials, speed 2-20, both directions, any number of wall bounces), predicted vs the real engine:

| Error | mean | p95 | p99 | max |
|---|---|---|---|---|
| arrival y at the contact line, no paddle | 0.047 px | 0.18 px | 0.32 px | 0.55 px |
| contact y with a paddle | 0.043 px | 0.15 px | 0.28 px | 0.57 px |
| outgoing velocity after the paddle bounce | 0 (p99) | 0 | 0 | 5 corner cases (0.17%): wall + paddle in the same sub-step |

The remaining sub-pixel error comes from the engine's 0.1-velocity back-off steps. It doesn't grow with speed.

Velocity tracking in real games (my bot vs 4 opponents):

| Tracker | frames with exact velocity | worst error |
|---|---|---|
| submitted v14 | 99.03% | 9.1 px/frame for 1-2 frames after many opponent hits |
| fixed (bounce replayed from the exact crossing point) | 99.4%; the remaining misses are 0.001-0.1 px/frame on bounce frames | 2.3 px/frame (one rare paddle-corner hit) |
| **final bot** (re-measured: `benchmark.py physics pong_ai.py`) | 99.41%, mean error 0.0074 px/frame | 84.9 px/frame on an isolated frame (cause not investigated) |

## 5. Strong pool (fixed mode)

24 seeds x 12 opponents x 2 sides = 576 games per bot, to 100 points. "Margin" = my points minus the opponent's per 100-point game, averaged over both sides. The change column compares the final bot with v14 on exactly the same games.

| Opponent | Final bot's margin | Change vs v14 |
|---|---|---|
| v3 | 89.5 | +0.9 |
| v5 | 69.0 | +2.3 |
| v6slow | 69.8 | +5.1 |
| v7 | 37.0 | +9.9 |
| v8 | 36.7 | +7.3 |
| v9 | 47.7 | +8.3 |
| v10 | 36.9 | +7.2 |
| v12 | 25.1 | +7.7 |
| s_aggr | 46.6 | +6.6 |
| s_safe | 32.5 | +2.7 |
| s_flat | 68.6 | +5.5 |
| mirror (v14 itself) | 8.3 | +5.5 |
| **all 576 games** | **47.31** | **+5.75 +- 0.59 (9.7 sigma)** |

- One opponent's row has a std err of about 2 (24 game pairs), so single rows are noisy; the overall line is the result.
- Points lost on balls I could have reached: 198 of 30,239 lost (0.7%). Winners: 18.6% of my hits. Exceptions: 0.

Where the gain comes from (fixed mode, same games, paired):

| Step | Change per 100-point game |
|---|---|
| v14 -> c1: tracking fix | +3.83 +- 0.60 (6.4 sigma) |
| c1 -> c10: right-side timing fix (the robustness pieces play identical games at default settings, §6) | +0.28 +- 0.35 (0.8 sigma: neutral within noise; kept because it is a measured correctness fix, see §4) |
| c10 -> final (c11): replies never empty | +1.63 +- 0.49 (3.3 sigma) |
| **v14 -> final** | **+5.75 +- 0.59 (9.7 sigma)** |

## 6. Tie-break robustness

**Free at default settings.** c5 (c1 + right-side fix) and the final bot (c5 + the three robustness pieces) played move-for-move identical games against all 12 strong opponents (24 of 24 games, fixed mode, same seeds).

**Max-angle learning works.** Engine max angle changed, final bot vs v12, one 30-point game per side:

| Engine max angle | Learned | Frames until learned | Score vs v12 (left / right side) |
|---|---|---|---|
| 60° | 60.01° / 60.03° | 1,164 / 1,115 | 30-3 / 30-0 |
| 30° | 30.00° / 29.99° | 1,272 / 2,289 | 30-2 / 30-5 |
| 45° (default) | never changed | - | 30-23 / 30-20 |

**Changed game settings** (`benchmark.py --fixed robust`; 4 opponents: chaser, pred, perfect, mirror = v14; 3 seeds x 2 sides, games to 50). Each cell: mean margin per 50-point game over 24 games. Last column: final bot minus v14 on the same games.

| Setting | v14 | c1 (tracking fix only) | final | final - v14 |
|---|---|---|---|---|
| default | 34.9 | 38.5 | 37.2 | +2.3 +- 1.0 |
| `paddle_speed` 2 | 33.1 | 35.3 | 36.9 | +3.8 +- 1.9 |
| paddles 10x50 | 33.5 | 34.1 | 35.3 | +1.8 +- 0.8 |
| table 600x400 | 34.9 | 36.4 | 36.8 | +1.8 +- 1.0 |
| ball 10x10 | 37.0 | 36.3 | 36.8 | -0.2 +- 0.5 |
| `paddle_bounce` 1.1 | 37.2 | 36.6 | 36.9 | -0.3 +- 1.7 |
| `paddle_bounce` 1.3 | 35.2 | 35.0 | 35.0 | -0.1 +- 0.7 |
| serve speed 4 | 30.8 | 32.8 | 34.8 | +4.0 +- 2.1 |
| **`max_angle` 60** | **17.8** | **19.8** | **48.4** | **+30.6 +- 5.6** |
| `dust_error` 0.05 | 34.9 | 34.3 | 35.8 | +0.9 +- 0.9 |
| `wall_bounce` 0.9 | 36.9 | 38.0 | 38.0 | +1.2 +- 0.6 |

- **Max angle is the one setting that breaks the old versions:** v14's mean margin halves (34.9 -> 17.8) and the tracking fix alone doesn't help (19.8). The final bot learns the angle and does better than at default, because its opponents still assume 45° (against v14 itself at 60°: +47.7 per 50 points).
- **Everything else:** the final bot is equal to or better than v14; no setting is significantly worse (the lowest is -0.3 +- 1.7).
- Exceptions: 0 in every game. (Call times in this test mean nothing: fixed mode has no time cut-off and the CPU was shared. §10 has the real timing.)

## 7. Tried and rejected

| Idea | Result (per 100-point game) | Decision |
|---|---|---|
| **Predict where the opponent's paddle will be when I hit**, from its observed style (stays put / returns to centre / chases the ball / covers my shots), picking whichever style has had the smallest tracked prediction error, and score my shots against that predicted position | self-timed, vs c1: full model -6.62 (c4), after the right-side fix -6.29 (c7), only while the opponent is still moving toward the predicted spot -3.07 +- 0.54 (c9). **Fixed mode:** c9 vs c10 -2.87 +- 0.55; the guess on its own (c9 vs c8, the same code without the guess) **-1.73 +- 0.57** | rejected |
| **Per-flight cache of shot geometry** (compute each shot's landing spot once per flight instead of re-scoring it from the latest arrival estimate) | self-timed, vs c1: -1.61 +- 0.54 (c8 without the position guess). Fixed mode, vs c10 (same code without the cache): **-1.14 +- 0.50** | rejected; it is also not needed for speed, 7 shots already fit in the budget |
| **More shots per frame** (61 or 81 offsets, or 10 per frame) | earlier tests: not stronger | rejected |

A likely reason the position guess fails (not proven): strong opponents re-target as soon as they see my shot, so their current position is a better guide to what they can reach than a guess about where they were heading.

## 7b. Found by an ablation: empty reply lists (fixed in the final bot)

`_replies` lists every return the opponent can make: it takes the range of paddle hit offsets the opponent can reach in time (narrowed to its observed habits once it has 6 hits on record) and evaluates the 11 sampled offsets inside that range. When the range is narrower than the 0.1 spacing and falls between two samples, nothing is evaluated and the list comes back empty. The caller then skips its safety maths: the recovery spot falls back to the table centre for that frame, and the shot being scored gets no safety penalty.

Measured in 12 games (final-bot-minus-fix vs 6 strong opponents, both sides, to 50): 0.97% of recovery frames and 0.53% of shot evaluations had an empty list. The fix uses the sampled offset closest to the middle of the range when nothing falls inside it (an empty list is now impossible; "opponent can't reach" is still reported separately).

| Fix, paired on the same games (fixed mode) | Change per 100-point game |
|---|---|
| strong pool, 576 games | +1.63 +- 0.49 (3.3 sigma); better against 10 of 12 opponents |
| held-out pool, 224 games | +1.14 +- 0.26 (4.3 sigma) |

## 8. Held-out pool (never tuned against)

16 seeds x 7 opponents x 2 sides = 224 games per bot, to 100 points, fixed mode. These bots were written independently of this bot's code and never used for tuning.

| Opponent | v14 | c10 | final (c11) | final - v14 |
|---|---|---|---|---|
| perfect (exact-physics defender) | 91.0 | 92.1 | 93.0 | +2.0 |
| angle (always aims for the steepest angle) | 89.1 | 90.8 | 91.3 | +2.2 |
| conservative | 89.8 | 90.2 | 91.2 | +1.5 |
| randshot (random hit offset) | 91.2 | 92.0 | 92.6 | +1.4 |
| greedy (opponent-aware, best single shot) | 81.5 | 81.9 | 84.7 | +3.2 |
| minimax (from-scratch 2-ply search) | 87.6 | 86.7 | 88.0 | +0.4 |
| pred (basic predictor) | 93.8 | 93.0 | 93.8 | +0.0 |
| **all 224 games** | **89.14** | **89.54** | **90.67** | **+1.53 +- 0.30 (5.1 sigma)** |

- **The gain carries over to bots it never trained on**: the final bot is better than v14 against 6 of 7 and level with the 7th.
- **Ceiling effect:** every version wins about 90% of the points against these bots, so the margin can't show much. c10 alone was only +0.39 +- 0.32 here; the empty-reply fix added +1.14 +- 0.26.
- **Defense:** points lost on balls the bot could have reached: v14 37 of 2,432 (1.5%), c10 10 of 2,344 (0.4%), final 17 of 2,089 (0.8%).

## 9. Ablations (fixed mode, strong pool, 8 seeds; each row removes one piece from the final bot)

Run on c10 (the final bot without the empty-reply fix, §7b). Each row: 8 seeds x 12 opponents x 2 sides = 192 games to 100, compared with unmodified c10 on the same games (its margin on these games: 46.33).

| Piece removed | How | Change per 100-point game |
|---|---|---|
| **Recovery at the cover spot** (wait where my worst-case lateness over the opponent's possible replies is smallest) | wait at the centre instead (`cand/abl10_center.py`) | **-54.20 +- 2.52** (21.5 sigma) |
| **Safety term** (penalise shots that leave me late for the opponent's best reply) | `_SAFE` = 0 | **-4.30 +- 1.11** (3.9 sigma) |
| Rally-speed term | `_VXW` = 0 | -0.35 +- 0.90 |
| Opponent model (hit-offset window, reaction delay, speed and speed-up learning) | `_OPP_REL`, `_OPP_DELAY`, `_ADAPT` off | +0.31 +- 0.84 |
| Probable winners | `_LIKELY` = 0 | +0.04 +- 0.04 (1 of 96 game pairs differed) |
| Random tie-break among winners | `_JIT` = 0 | +0.24 +- 0.83 |
| Search per frame: 3 shots instead of 7 (the slow-machine floor) | `_PER_CALL` = 3 | **-2.80 +- 1.05** (2.7 sigma) |
| Coarser shot grid: 21 offsets instead of 41 | `_NSHOT` = 21 | **-13.19 +- 1.18** (11.2 sigma) |

- **Positioning is almost everything.** Waiting at the cover spot instead of the centre is worth about 54 points per 100 against strong opponents; the safety term adds about 4.
- **Aiming resolution matters a lot.** Halving the shot grid to 21 offsets (0.05 of the paddle apart; by the bounce geometry, 0.05 turns the outgoing direction by about 4.5°, roughly 30 px of landing spot across the table) costs 13 points per 100.
- **A slow tournament PC would cost a little.** If the time budget only allowed the minimum 3 shots per frame, the bot would lose about 3 points per 100.
- **No measurable effect** against this pool: rally speed, the opponent model, probable winners, randomness. Notes: these opponents react instantly, so the probable-winner rule (which needs a learned reaction delay) almost never fires. At default settings the speed learning only re-learns the default values, so this test can't show what it does when a tie-break changes paddle speed or bounce (not measured separately). Randomness can't matter against bots that don't model my habits; it is kept as cheap insurance against ones that do.
- **A flawed first attempt, kept for the record.** The first "small search" ablation also cut the opponent-reply grid from 11 to 5 offsets. It scored -54.01 +- 2.81, the same as the centre ablation, and that turned out to be the cause: with offsets 0.25 apart, the window of offsets the opponent can actually reach often contains none of them, `_replies` returns an empty list, and the recovery spot silently falls back to the centre. The same gap exists at a smaller scale in the real bot (0.97% of recovery frames and 0.53% of shot evaluations had an empty reply list). §7b has the fix.

## 10. Timing (real self-timing, idle CPU)

`python3 benchmark.py timing pong_ai.py --wrapper`: 907,379 calls over 12 games against 6 opponents (both sides, including cold starts), with the real 0.1 ms self-timing.

| median | mean | p95 | p99 | p99.9 | p99.99 | max | calls > 300 us |
|---|---|---|---|---|---|---|---|
| 7.8 us | 18.8 us | 52.1 us | 57.5 us | 118.8 us | 304.3 us | 5,835.7 us | 95 (0.010%) |

- Calls over 200 us: 189; over 150 us: 367. Cold-start first call: at most 4.1 us.
- **Official thread-based timeout wrapper (0.3 ms): 0 timeouts in 19,804 calls**; a do-nothing bot also had 0 in 14,526.
- The search stops itself after 0.1 ms and 99.9% of calls finish under 119 us. The rare long calls are pauses outside the bot's code (OS scheduling, garbage collection): no code path in the bot does more than a bounded amount of work, and a 5.8 ms call can't come from the search. This run was on a Mac that was also in normal use, so the extreme tail is noisier than a dedicated machine would show; an earlier run of the same search on a quieter machine had 1 call over 300 us in 914,170.
- If a call ever did time out in the tournament, the cost is one frame without a paddle move.
- The budget is deliberately 100 us rather than closer to 300 us: each call also pays the wrapper's thread start-up, and the tournament machine's speed is unknown. The ablation in §9 puts the cost of a slow machine (3 shots per frame instead of 7) at about 3 points per 100.

## 11. NumPy vs pure Python (`python3 benchmark.py numpy`)

Cost of scoring N candidate shots (bounce + fold + reachability margin):

| N | 1 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|---|---|---|
| pure Python (us) | 0.3 | 1.1 | 2.1 | 4.3 | 7.6 | 16.3 | 31.8 | 64.7 | 128.9 |

NumPy is not installed on this Mac, and it isn't guaranteed on ECF; a failed import would crash the bot. The bot scores at most 7 shots per call (about 2 us of arithmetic). A NumPy call costs roughly 1 us of fixed overhead per array operation, and this kernel needs about 15 operations, so NumPy can't win at this size. It would also add a dependency and worst-case latency (array allocation, possible import cost). **Decision: pure Python in the submission.** If you want measured NumPy numbers, install NumPy and rerun `python3 benchmark.py numpy`; the NumPy column fills in automatically.

## 12. Offline evolutionary tuning (`optimize.py`)

(mu+lambda) evolution over 6 constants (`_EDGE`, `_SAFE`, `_PAD`, `_TRAVEL`, `_VXW`, `_CAP`). Every generation re-scores everyone on **fresh seeds** (so a lucky score can't survive), on the training pool only. The winner then gets a paired check on the held-out pool. Run: `optimize.py --fixed --gens 4 --pop 8 --keep 2 --seeds 2 --target 60` (768 game pairs to 60, plus 168 held-out pairs to 100; about 75 minutes alongside other work).

| Generation | Best score (training pool, per 100 points) | Hand-tuned start, same games |
|---|---|---|
| 0 | 48.75 | 45.56 |
| 1 | 46.98 | 43.51 |
| 2 | 46.28 | 45.83 |
| 3 | 49.24 | 44.48 |

- The same setting topped generations 0-2 on fresh seeds each time (`_VXW` 5.36 instead of 2.0, `_SAFE` 3.44, `_TRAVEL` 0.012, `_CAP` 68.5, `_EDGE` 0.505). A mutation of it won generation 3: `_SAFE` 2.17, `_PAD` 19.1, `_VXW` 4.90, `_TRAVEL` 0.012, `_CAP` 68.5, `_EDGE` 0.505.
- The "best" column is the maximum of 8 noisy scores (each from 48 games to 60 points), so it is biased upward.
- **Held-out check of the final pick: -0.86 +- 0.42 per 100 points (2.1 sigma worse).** Verdict: rejected; the hand-tuned constants stay.
- Interpretation: faster rallies (`_VXW` up) seem to exploit the training pool, which is made of this bot's own earlier versions, and don't carry over to independent bots. A stronger independent opponent set would be needed before tuning further (the held-out bots lose about 90% of points to every version, which leaves little to measure).

## 13. Edge cases (all measured on the final bot)

| Case | Result |
|---|---|
| The same module (one function object) playing both sides | game finished 44-50, 0 exceptions (state is kept per side) |
| Four games in a row in one Python process, changing opponent and settings (chaser default, v12 at max_angle 60, v14 default, pred at paddle_speed 2) | 0 exceptions; learned 60.1° in the 60° game, back to 45.0° in the next game (new-game reset); won 30-0, 30-2, 30-26, 30-6 |
| Odd geometry vs chaser: 300x200 table; 10x20 paddles; 30x30 ball; 800x500 table with paddle speed 3 | won 30-0, 30-2, 30-0, 30-1; 0 exceptions |
| Raw calls: first call ever, paddle against the wall, ball inside my paddle, ball off the table | valid return values (`None` / `"down"`), no exception |
| `wall_bounce` 0.9 and 1.1 (speed changes at every wall hit; not modelled), one game pair to 60 vs v12 and vs chaser each | vs v12: won 60-29 (0.9) and lost 52-56 (1.1), with 2 and 1 points lost on reachable balls; vs chaser 60-0 and 60-1 |
| Any exception inside the bot | caught; it falls back to following the ball. Exceptions in all games in this report: 0 |

## 14. Remaining weaknesses

1. **Wall and paddle in the same sub-step.** When the ball meets a paddle right at the top or bottom wall, the engine reflects off the wall first and the bot's prediction is wrong for that one hit (0.17% of random test states).
2. **`wall_bounce` and `dust_error` are not modelled.** Predictions across a wall bounce are off until the bounce happens; the tracker re-measures after it. Defense held in tests (§13), but long-range shot planning is less accurate under those settings.
3. **Slow tournament machines.** The search stops itself after 0.1 ms. On a slow PC it scores fewer shots per frame (never fewer than 3), which makes shot choice slightly worse. The fixed-mode numbers in this report correspond to an idle fast core.
4. **Opponent modelling is shallow.** It learns the opponent's hit-offset spread, reaction delay, paddle speed and bounce speed-up. Predicting where the opponent's paddle will be was tried in four forms and always lost points (§7).
5. **Mirror match.** Against the submitted v14 the edge is small: +4.3 points per 100-point game over 48 games (std err about 2). The two bots share most of their logic.
6. **Calibration time.** The opponent model needs about 6 opponent hits before it is used, and the max-angle learner about 5 clean bounces (about 1,100 frames in the 60° test).
7. **Open lead: finer aiming.** Going from 41 to 21 shot offsets costs 13 points per 100 (§9), so 61 or 81 offsets might gain something. An earlier self-timed test said no, but that method was unreliable (§3). The fixed-mode probe was stopped unfinished because of the submission deadline, so this is untested.
8. **Not run for the final version because of the deadline:** the round-robin leaderboard (`benchmark.py rr`; the command was only smoke-tested).

## 15. Final parameters (`pong_ai.py`)

| Constant | Value | Meaning |
|---|---|---|
| `_EDGE` | 0.50 | furthest hit offset tried (fraction of paddle height from centre; 0.5 = the edge, maximum angle) |
| `_NSHOT` | 41 | candidate hit offsets, edges first |
| `_NREP` | 11 | opponent replies considered per shot |
| `_PER_CALL` / `_MIN_CALL` | 7 / 3 | shots scored per frame (max / min) |
| `_BUDGET` | 0.0001 s | stop scoring more shots after 0.1 ms in a call |
| `_SAFE` | 3.2 | weight of my worst-case lateness after the opponent's best reply |
| `_PAD` | 15.3 px | safety buffer added to that lateness |
| `_WIN` | 1000 | score bonus for a shot the opponent cannot reach |
| `_CAP` | 60 px | winner margins beyond this all count the same |
| `_JIT` | 5.0 | random tie-break among comfortable winners (unpredictability) |
| `_LIKELY` | 1.0 | weight of a probable winner: a shot the opponent could reach only if it reacted faster than its learned reaction delay |
| `_TRAVEL` | 0.02 / px | small cost per pixel my paddle must move to play the shot |
| `_VXW` | 2.0 | rally-speed term: speed the ball up when the opponent is worse placed than me, slow it down otherwise |
| `_REL_WIN` / `_REL_MIN` | 16 / 6 | opponent hit-offset window: last 16 hits, used after 6 |
| learned at run time | | max bounce angle (starts 45°), bounce speed-up (starts 1.2), both paddle speeds (start 1), opponent reaction delay |

## 16. How to reproduce

From this folder (Python 3.9+, `pygame` installed, as for the course):

```bash
python3 benchmark.py --fixed validate             # harness == official game loop
python3 benchmark.py physics pong_ai.py           # prediction / tracking accuracy
python3 benchmark.py timing pong_ai.py --wrapper  # per-call timing (run on an idle machine)
python3 benchmark.py --fixed pool pong_ai.py --pool strong --seeds 24 --base baseline_v14.py
python3 benchmark.py --fixed pool pong_ai.py --pool heldout --seeds 16 --base baseline_v14.py
python3 benchmark.py --fixed robust baseline_v14.py pong_ai.py
python3 benchmark.py match pong_ai.py chaser 1 1000
python3 optimize.py --fixed --gens 4 --pop 8 --keep 2 --seeds 2 --target 60
```

Results are cached in `results/` by file contents and settings, so re-running a command prints instantly; delete the folder to measure from scratch. A full 24-seed strong-pool run takes about 17 minutes per bot on 10 cores.

## 17. Files

| File | What it is |
|---|---|
| `pong_ai.py` | **the submission** (single file) |
| `baseline_v14.py` | the previously submitted version, unchanged (baseline) |
| `benchmark.py` | headless harness on the real engine classes: validate, physics, timing, match, pool, round robin (Elo), robust, numpy |
| `opponents.py` | opponent pools: earlier versions, independent exact-physics bots (defender, angle, conservative, random-offset, greedy, 2-ply minimax), simple bots |
| `optimize.py` | (mu+lambda) evolutionary tuning with fresh seeds per generation and a held-out check |
| `results.md` | this report |
| `cand/` | every candidate tested (c1-c10, ablation variants) |
| `versions/` | earlier versions used as opponents |
| `PongAIvsAI.py`, `chaser_ai.py` | unmodified course files |

## 18. Round 2: the 17-point optimization list (30-minute pass)

All runs: `--fixed` (deterministic), `PONG_STRICT=1` (opponents.py swaps `pong_ai` for `_move`, so exceptions are
counted, not hidden by the fallback), paired against the submitted final (c11) on identical seeds, 6 seeds x 2 sides
to 100. Std errors are wider than in earlier rounds because there were only 6 seeds.

| claim | verdict on the code | change made |
|---|---|---|
| 1 reachability ignores incoming time `t` | true: margin and replies used `ot` only | c12: use `t + ot` in both |
| 2 cached scores go stale | partly: scores are re-made every ~6 frames | c12: cache `(land, ot)`, redo the winner check every frame with the current opp position |
| 3 learned `rmin/rmax` cut off possible returns | true (ablation earlier: model worth +0.31, n.s.) | c12 flag `_PHYS_SAFE` |
| 4 `_cover` assumes speed 1 | true | c12/c13: `_cover(reps, mspd)` |
| 5 confidence-dependent edge limits | not done (no time to test) | none |
| 6 `_MIN_CALL` ignores the clock | true | c12/c13: hard stop at 1.8 x budget (0.18 ms) even below the minimum |
| 7 narrow window gives no replies | already fixed in c11 (nearest-sample fallback) | c12 flag `_ENDPTS`: exact ends + middle |
| 8 physics | verified earlier (sec. 2, 4: 99.41% exact) | none |
| 9 fixed 30 px reset | **true and worse than listed**: any ball faster than 30 px/frame in x was treated as a new serve every frame, so tracking switched off | c12/c13: reset only on the serve position or a jump over 40% of the table |
| 10-12 discrete-move audit, deeper search, re-tuning | not done in 30 min; earlier optimizer run overfit (sec. 12) | none |
| 16 hidden exceptions | harness counted exceptions only outside `pong_ai` | `PONG_STRICT` mode; 0 exceptions in every run below |

Results (DIFF vs c11, per 100-pt game, mean +- std err):

| candidate | strong | held-out | other |
|---|---|---|---|
| c12: claims 1, 2, 4, 6, 9 | -0.42 +- 1.05 | +0.50 +- 0.43 | big swings vs v9 (-8.4), v10 (-6.4) |
| c12 + `_PHYS_SAFE` + `_ENDPTS` | -0.47 +- 1.28 | not run | |
| c13: claims 4, 6, 9 only | +0.10 +- 0.27 | +0.01 +- 0.01 | paddle_speed 2: +3.00 +- 2.02 (2 seeds) |

Reading: the reachability rewrite (1, 2) is more correct in the worst case but makes the bot claim fewer winners
early, and it did not win more points; same for the physical-only safety and endpoint sampling. None of these is
adopted. c13 is identical to c11 in normal games and helps where its fixes apply (faster paddles, very fast balls).

Timing of c13 (real self-timing, 914,082 calls): median 7.9, p95 52.5, p99 57.0, p99.9 66.7, max 5170 us (OS stall);
22 calls over 300 us (c11: 95 of 907,379; p99.9 118.8). Chaser check (strict mode): 400-0 over 2 seeds x 2 sides to 100, 0 errors.
c13 is the new pong_ai.py (md5 e48f6a1a...); c11 = the earlier final.

### 18b. Two more tries (15-minute pass), vs c13, strong pool, 6 seeds, fixed + strict

| candidate | DIFF vs c13 | verdict |
|---|---|---|
| c14a: redo the winner check every frame with the opp's current spot (claim 2 alone, `ot` only) | -1.29 +- 0.91 | rejected |
| c14b: always sample exact ends + middle of the opp's reachable window (claim 7) | -2.38 +- 1.23 | rejected |

0 exceptions in both. pong_ai.py stays c13 (md5 e48f6a1a...).
