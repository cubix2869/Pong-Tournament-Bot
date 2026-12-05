# Pong AI

My entry for the ESC180 Pong AI tournament. The bot is in `pong_ai.py` and plugs into the course's PongAIvAI game.

## Run it

You need Python 3 and pygame:

```bash
pip install pygame
python PongAIvsAI.py
```

The chaser AI plays on the left and my bot on the right, then they swap sides.

## How the bot works

- **Ball tracking:** gets the ball's velocity from frame-to-frame movement. Paddle bounces are replayed from the exact point in the frame where the ball crossed the paddle, and wall bounces are corrected the same way.
- **Prediction:** unfolds wall bounces to find exactly where and when the ball reaches each paddle.
- **Shot selection:** tries up to 41 hit points on the paddle and copies the game's bounce math to see where each return lands. It picks returns the opponent can't reach, and prefers the edges where the angle is steepest.
- **Safety check:** for returns the opponent can reach, it checks every reply they could make and avoids shots that leave it out of position.
- **Positioning:** while the ball is heading to the opponent, it moves to the spot that covers all of their possible returns.
- **Rally speed:** speeds rallies up when the opponent is worse placed and slows them down when it is.
- **Opponent modelling:** learns the opponent's reaction delay, where they tend to hit on their paddle, and the paddle and ball speeds.
- **Tie-break settings:** learns the bounce angle if it isn't 45°, picks up changed paddle speeds quickly, and resets what it learned when a new game starts in the same program.
- **Timing:** each move times itself and stops searching after about 0.1 ms, with a hard stop at 0.18 ms, well under the 0.3 ms limit.
- **Fast balls:** tracking keeps working however fast the ball gets (it only resets on a new serve).

## Results

All measured with the testing tools in this repo (details and every number in [results.md](results.md)):

- Beats `chaser_ai` 2000-6 over two games to 1000.
- Against the version I first submitted (`baseline_v14.py`): **+5.75 points per 100-point game** (std err 0.59) over 576 games against 12 strong bots, and +1.53 (std err 0.30) against 7 independently written bots it was never tuned on.
- If the bounce angle is changed to 60°, the old version's margin halves; this one learns the angle and wins by more than before.
- Per move: median 7.9 µs, 99.9% of moves under 67 µs; 22 of 914,082 moves over 0.3 ms (the earlier final had 95).
- The last round of changes (high-speed tracking fix, recovery using the learned paddle speed, hard time stop) plays the same in normal games and helps with faster paddles; changes that tested worse were left out (results.md §18).

## Testing tools

| File | What it does |
|---|---|
| `benchmark.py` | headless games on the real game code: physics accuracy, timing, matches, paired pool tests with std errors, changed settings, round robin |
| `opponents.py` | opponent pools: my earlier versions (`versions/`) and independently written bots |
| `optimize.py` | evolutionary tuning of the bot's constants, checked on held-out bots |
| `results.md` | the full report |
| `cand/` | every candidate version that was tested |

Example: `python3 benchmark.py --fixed pool pong_ai.py --pool strong --seeds 24 --base baseline_v14.py`

## Credits

`PongAIvsAI.py` and `chaser_ai.py` are by Michael Guerzhoy and Denis Begun (GPL v3). My changes to `PongAIvsAI.py`: a small path fix so it runs in Pyzo, the official timeout switched on, and my bot plugged in.
