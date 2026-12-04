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

- **Ball tracking:** gets the ball's velocity from frame-to-frame movement, correcting for wall and paddle bounces.
- **Prediction:** unfolds wall bounces to find exactly where and when the ball reaches each paddle.
- **Shot selection:** tries up to 41 hit points on the paddle and copies the game's bounce math to see where each return lands. It picks returns the opponent can't reach, and prefers the edges where the angle is steepest.
- **Safety check:** for returns the opponent can reach, it checks every reply they could make and avoids shots that leave it out of position.
- **Positioning:** while the ball is heading to the opponent, it moves to the spot that covers all of their possible returns.
- **Rally speed:** speeds rallies up when the opponent is worse placed and slows them down when it is.
- **Opponent modelling:** learns the opponent's reaction delay, where they tend to hit on their paddle, and the paddle and ball speeds.
- **Timing:** each move times itself and stops searching after about 0.1 ms, well under the 0.3 ms limit.

## Results

- Beats `chaser_ai` by about 1000–3 in games to 1000.
- Beats my earlier versions by about 16 points per 100 in head-to-head testing.

## Credits

`PongAIvsAI.py` and `chaser_ai.py` are by Michael Guerzhoy and Denis Begun (GPL v3). My only change to `PongAIvsAI.py` is a small path fix so it runs in Pyzo.
