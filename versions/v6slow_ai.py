# ESC180 Pong tournament entry.
#
# 1. Track the ball: velocity = change in position since the previous call.
# 2. Predict where (and with which vertical direction) it reaches a paddle,
#    unfolding wall bounces; wall planes calibrated against the game's code.
# 3. Optimal return target: for each candidate hit offset on our paddle we
#    replay the game's exact bounce maths, predict where/when the ball reaches
#    the opponent, and score how far that is outside everything the opponent
#    (speed 1) can reach in time, plus where it is heading.  Shots that would
#    leave us unable to cover the opponent's possible replies are penalised.
# 4. While the ball is heading to the opponent we work out every reply it can
#    make (every offset it can reach in time) and wait at the spot that
#    minimises our worst-case lateness for those replies.

from math import cos, sin, sqrt, pi, floor

_prev = {}
_oprev = {}
_trk = {}
_TRACK = True
_PADFIX = True

_OFFS = tuple(i / 20.0 for i in range(-10, 11))   # -0.5 .. 0.5 of paddle height
_ROFFS = tuple(i / 5.0 for i in range(-5, 6))     # coarser grid for replies
_MAXA = 45 * pi / 180
_LO = 6.5      # lowest / highest ball-centre y the game reflects at
_HI = 273.5
_SPAN = _HI - _LO
_HEAD = 0.0    # weight on "where the opponent is heading"
_SAFE = 2.0
_MINIMAX = True
_WIN = 1000.0
_PAD = 10.0


def _fold(y, vy):
    """Position and vertical velocity after unfolding wall reflections."""
    u = y - _LO
    k = floor(u / _SPAN)
    u -= k * _SPAN
    if k % 2:
        return _HI - u, -vy
    return _LO + u, vy


def _outgoing(vx, vy, rel, left):
    """Ball velocity after bouncing off the left/right paddle at offset rel."""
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


def _replies(vx, vy, land, t_arr, oc, olo, ohi, half, ph, gap, me_left):
    """(y, time) at our paddle for every reply the opponent can reach."""
    lo = oc - t_arr
    hi = oc + t_arr
    if lo < olo:
        lo = olo
    if hi > ohi:
        hi = ohi
    r_lo = (land - hi) / ph
    r_hi = (land - lo) / ph
    if r_lo > 0.5 or r_hi < -0.5:
        return None          # opponent cannot reach it at all
    out = []
    for r in _ROFFS:
        if r < r_lo - 0.05 or r > r_hi + 0.05:
            continue
        rx, ry = _outgoing(vx, vy, r, not me_left)
        t2 = gap / (rx if rx > 0 else -rx)
        y2, _ = _fold(land + ry * t2, ry)
        out.append((y2, t2))
    return out


def _cover(reps):
    """Waiting spot minimising worst-case lateness, and that lateness."""
    a = -1e9
    b = 1e9
    for y2, t2 in reps:
        if y2 - t2 > a:
            a = y2 - t2
        if y2 + t2 < b:
            b = y2 + t2
    return (a + b) / 2, (a - b) / 2


def pong_ai(paddle_frect, other_paddle_frect, ball_frect, table_size):
    W = table_size[0]
    H = table_size[1]
    pw, ph = paddle_frect.size
    bw, bh = ball_frect.size
    half = ph / 2
    pc = paddle_frect.pos[1] + half
    left = paddle_frect.pos[0] < W / 2
    clo = half
    chi = H - half
    catch = half + bh / 2

    bx = ball_frect.pos[0] + bw / 2
    by = ball_frect.pos[1] + bh / 2
    oc = other_paddle_frect.pos[1] + half

    p = _prev.get(left)
    _prev[left] = (bx, by)
    op = _oprev.get(left)
    _oprev[left] = oc
    odir = 0.0 if op is None else oc - op

    # --- ball tracking -------------------------------------------------
    # In free flight the per-frame displacement equals the true velocity
    # exactly.  On a frame where the ball bounces off a wall the game's
    # back-off-and-replay collision code makes the displacement wrong in
    # both x and y, so there we keep the previous velocity, reflected.
    vx = 0.0
    vy = 0.0
    st = _trk.get(left)
    if p is not None:
        rx = bx - p[0]
        ry = by - p[1]
        if rx > 30 or rx < -30:  # reset after a point
            st = None
        else:
            vx = rx
            vy = ry
            if _TRACK and st is not None:
                lrx, lry, evx, evy = st
                if abs(rx - lrx) > 1e-6 or abs(ry - lry) > 1e-6:
                    m = evy if evy > 0 else -evy
                    near_wall = by < bh / 2 + m + 3 or by > H - bh / 2 - m - 3
                    ax = evx if evx > 0 else -evx
                    near_pad = bx < 40 + ax or bx > W - 40 - ax
                    if near_wall and not near_pad and (rx > 0) == (evx > 0):
                        vx = evx
                        vy = m if by < H / 2 else -m
                    elif near_pad and (rx > 0) != (evx > 0) and _PADFIX:
                        # bounced off a paddle: replay the bounce from the
                        # hitting paddle's (known) position
                        hl = bx < W / 2
                        hc = pc if hl == left else oc
                        rel = (by - ry * 0.5 - hc) / ph
                        if rel > 0.5:
                            rel = 0.5
                        elif rel < -0.5:
                            rel = -0.5
                        vx, vy = _outgoing(evx, evy, rel, hl)
            st = (rx, ry, vx, vy)
    _trk[left] = st

    if left:
        tx = paddle_frect.pos[0] + pw + bw / 2
        otx = other_paddle_frect.pos[0] - bw / 2
        incoming = vx < 0
    else:
        tx = paddle_frect.pos[0] - bw / 2
        otx = other_paddle_frect.pos[0] + pw + bw / 2
        incoming = vx > 0
    gap = abs(otx - tx)

    goal = H / 2
    if vx != 0 and not incoming:
        # ball heading to the opponent: position for its possible replies
        if _MINIMAX:
            t1 = abs((otx - bx) / vx)
            land, lvy = _fold(by + vy * t1, vy)
            reps = _replies(vx, lvy, land, t1, oc, clo, chi, half, ph, gap, left)
            if reps:
                goal, _ = _cover(reps)
                if goal < clo:
                    goal = clo
                elif goal > chi:
                    goal = chi
    elif incoming:
        dist = abs(bx - tx)
        t = dist / abs(vx)
        y, avy = _fold(by + vy * t, vy)

        reach = t - 1
        c_lo = max(clo, pc - reach)
        c_hi = min(chi, pc + reach)

        goal = None
        best = -1e9
        for rel in _OFFS:
            c = y - rel * ph
            if c < c_lo or c > c_hi:
                continue
            r = 0.5 if rel > 0.5 else (-0.5 if rel < -0.5 else rel)
            ox, oy = _outgoing(vx, avy, r, left)
            ot = gap / (ox if ox > 0 else -ox)
            land, lvy = _fold(y + oy * ot, oy)
            d = land - oc
            if d < 0:
                d = -d
            margin = d - catch - ot
            score = margin
            if margin > 0:
                score += _WIN          # opponent cannot reach it: winner
            elif _SAFE:
                # opponent can return it.  After the shot we have ot ticks to
                # get from c to a waiting spot; find the best one we can
                # reach and our worst-case lateness over all its replies.
                reps = _replies(ox, lvy, land, ot, oc, clo, chi, half, ph, gap, left)
                if reps:
                    wp, _ = _cover(reps)
                    if wp > c + ot:
                        wp = c + ot
                    elif wp < c - ot:
                        wp = c - ot
                    worst = -1e9
                    for y2, t2 in reps:
                        late = abs(y2 - wp) - catch - t2
                        if late > worst:
                            worst = late
                    if worst > -_PAD:
                        score -= _SAFE * (worst + _PAD)
            if _HEAD and odir:
                likely = oc + (ot if odir > 0 else -ot)
                if likely < clo:
                    likely = clo
                elif likely > chi:
                    likely = chi
                e = land - likely
                score += _HEAD * (e if e > 0 else -e)
            score -= 0.01 * abs(c - pc)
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
