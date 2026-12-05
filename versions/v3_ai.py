# ESC180 Pong tournament entry.
#
# 1. Track the ball: velocity = change in position since the previous call.
# 2. Predict where it will reach our paddle (unfolding wall bounces, with the
#    wall planes calibrated against the game's own collision code).
# 3. Optimal return target: for every candidate hit offset on our paddle we
#    replay the game's exact bounce maths to get the outgoing velocity, predict
#    where and when the ball reaches the opponent, and score how far that is
#    from everywhere the opponent (speed 1) can be by then -- both its full
#    reach and where its current direction of travel is taking it.
# 4. When the ball is moving away we head back to the middle.

from math import cos, sin, sqrt, pi

_prev = {}
_oprev = {}

_OFFS = tuple(i / 20.0 for i in range(-10, 11))   # -0.5 .. 0.5 of paddle height
_MAXA = 45 * pi / 180
_LO = 6.5      # lowest / highest ball-centre y the game reflects at
_HI = 273.5
_HEAD = 0.3    # weight on "where the opponent is heading"


def _fold(y):
    span = _HI - _LO
    u = (y - _LO) % (2 * span)
    if u > span:
        u = 2 * span - u
    return _LO + u


def _outgoing(vx, vy, rel, left):
    """Ball velocity after bouncing off our paddle at relative offset rel."""
    th = (-rel if left else rel) * _MAXA
    c = cos(th)
    s = sin(th)
    a = -(c * vx - s * vy)
    b = s * vx + c * vy
    x = c * a + s * b
    y = c * b - s * a
    d = 1 if left else -1
    if x * d < 1:
        r = x * x + y * y - 1
        if r < 0:
            r = 0
        y = sqrt(r) if y >= 0 else -sqrt(r)
        x = d
    return x * 1.2, y * 1.2


def pong_ai(paddle_frect, other_paddle_frect, ball_frect, table_size):
    W = table_size[0]
    H = table_size[1]
    pw, ph = paddle_frect.size
    bw, bh = ball_frect.size
    half = ph / 2
    pc = paddle_frect.pos[1] + half
    left = paddle_frect.pos[0] < W / 2

    bx = ball_frect.pos[0] + bw / 2
    by = ball_frect.pos[1] + bh / 2
    oc = other_paddle_frect.pos[1] + half

    p = _prev.get(left)
    _prev[left] = (bx, by)
    op = _oprev.get(left)
    _oprev[left] = oc
    odir = 0.0 if op is None else oc - op   # opponent's last move (-1, 0, +1)

    vx = 0.0
    vy = 0.0
    if p is not None:
        vx = bx - p[0]
        vy = by - p[1]
        if vx > 30 or vx < -30:  # reset after a point
            vx = 0.0
            vy = 0.0

    if left:
        incoming = vx < 0
        tx = paddle_frect.pos[0] + pw + bw / 2
        dist = bx - tx
        speed = -vx
    else:
        incoming = vx > 0
        tx = paddle_frect.pos[0] - bw / 2
        dist = tx - bx
        speed = vx

    if not incoming or dist < 0:
        goal = H / 2
    else:
        t = dist / speed
        y = _fold(by + vy * t)

        reach = t - 1
        c_lo = max(half, pc - reach)
        c_hi = min(H - half, pc + reach)
        otx = other_paddle_frect.pos[0] + (pw + bw / 2 if left else -bw / 2)
        gap = abs(otx - tx)
        catch = half + bh / 2

        goal = None
        best = -1e9
        for rel in _OFFS:
            c = y - rel * ph
            if c < c_lo or c > c_hi:
                continue
            ox, oy = _outgoing(vx, vy, rel, left)
            ot = gap / (ox if ox > 0 else -ox)
            land = _fold(y + oy * ot)
            # opponent can be anywhere in [oc - ot, oc + ot] when it arrives
            d = land - oc
            if d < 0:
                d = -d
            margin = d - catch - ot
            # ...and it is most likely continuing the way it is heading
            if odir > 0:
                likely = oc + (ot if ot < 140 else 140)
            elif odir < 0:
                likely = oc - (ot if ot < 140 else 140)
            else:
                likely = oc
            if likely < half:
                likely = half
            elif likely > H - half:
                likely = H - half
            e = land - likely
            if e < 0:
                e = -e
            score = margin + _HEAD * e - 0.01 * abs(c - pc)
            if score > best:
                best = score
                goal = c
        if goal is None:
            goal = y

    if goal < pc - 0.5:
        return "up"
    if goal > pc + 0.5:
        return "down"
    return None
