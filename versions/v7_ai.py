# ESC180 Pong tournament entry.
#
# 1. Ball tracking.  In free flight the change in the ball's position between
#    calls equals its true velocity exactly.  On a frame where it bounces, the
#    game's back-off-and-replay collision code makes that change wrong, so we
#    rebuild the velocity instead: reflected for a wall, and for a paddle by
#    replaying the game's bounce maths at the (visible) paddle position.
# 2. Prediction.  Where, when and in which vertical direction the ball reaches
#    a paddle, unfolding wall bounces (wall planes calibrated to the game).
# 3. Optimal return target.  For each candidate hit offset on our paddle we
#    replay the game's exact bounce maths, predict where/when the ball reaches
#    the opponent, and measure how far that is outside everything the opponent
#    (speed 1) can reach in time.  Shots it cannot reach win outright; among
#    the rest we avoid ones whose possible replies we could not cover.
#    The search is spread over several frames (the ball's velocity is constant
#    during a flight) so every call stays far below the 0.3 ms limit.
# 4. Positioning.  While the ball is heading to the opponent we work out every
#    reply it can make and wait where our worst-case lateness is smallest.

from math import cos, sin, sqrt, pi, floor

_EDGE = 0.54   # aim this far off-centre (x paddle height); the game clamps
               # the angle at 0.5, so slightly past it is the same shot with
               # a little more room for error
_NSHOT = 21    # candidate hit offsets
_NREP = 11     # candidate opponent replies
_PER_CALL = 3  # shot candidates evaluated per call
_LO = 6.5      # lowest / highest ball-centre y the game reflects at
_HI = 273.5    # (ball radius - 1 from each wall; recomputed from the
_SPAN = _HI - _LO  # actual table and ball size on every call)
_SAFE = 2.0    # weight on our own lateness after the shot
_PAD = 10.0    # safety margin (px) for that lateness
_WIN = 1000.0  # bonus for a shot the opponent cannot reach
_MAXA = 45 * pi / 180


def _table(rels):
    """(rel, cos, sin) for each offset, for a left and a right paddle."""
    out = {True: [], False: []}
    for r in rels:
        rc = 0.5 if r > 0.5 else (-0.5 if r < -0.5 else r)
        for left in (True, False):
            th = (-rc if left else rc) * _MAXA
            out[left].append((r, cos(th), sin(th)))
    return out


# hit offsets ordered edges-first, so the first frames of a flight already
# consider the strongest shots
_S = [(i / (_NSHOT - 1) - 0.5) * 2 * _EDGE for i in range(_NSHOT)]
_S.sort(key=lambda r: -abs(r))
_SHOTS = _table(_S)
_REPS = _table([i / (_NREP - 1) - 0.5 for i in range(_NREP)])

_prev = {}
_trk = {}
_plan = {}


def _fold(y, vy):
    """Position and vertical velocity after unfolding wall reflections."""
    u = y - _LO
    k = floor(u / _SPAN)
    u -= k * _SPAN
    if k % 2:
        return _HI - u, -vy
    return _LO + u, vy


def _bounce(vx, vy, c, s, left):
    """The game's paddle bounce (rotate, mirror, rotate back, min x-speed)."""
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


def _replies(vx, vy, land, t_arr, oc, clo, chi, ph, gap, opp_left):
    """(y, time) at our paddle for every reply the opponent can reach."""
    lo = oc - t_arr
    hi = oc + t_arr
    if lo < clo:
        lo = clo
    if hi > chi:
        hi = chi
    r_lo = (land - hi) / ph - 0.05
    r_hi = (land - lo) / ph + 0.05
    if r_lo > 0.55 or r_hi < -0.55:
        return None              # it cannot reach the ball at all
    out = []
    for r, c, s in _REPS[opp_left]:
        if r < r_lo or r > r_hi:
            continue
        rx, ry = _bounce(vx, vy, c, s, opp_left)
        t2 = gap / (rx if rx > 0 else -rx)
        out.append((_fold(land + ry * t2, ry)[0], t2))
    return out


def _cover(reps):
    """Waiting spot that minimises worst-case lateness over the replies."""
    a = -1e9
    b = 1e9
    for y2, t2 in reps:
        if y2 - t2 > a:
            a = y2 - t2
        if y2 + t2 < b:
            b = y2 + t2
    return (a + b) / 2


def pong_ai(paddle_frect, other_paddle_frect, ball_frect, table_size):
    try:
        return _move(paddle_frect, other_paddle_frect, ball_frect, table_size)
    except Exception:
        # never expected; fall back to simply following the ball
        c = paddle_frect.pos[1] + paddle_frect.size[1] / 2
        b = ball_frect.pos[1] + ball_frect.size[1] / 2
        return "down" if c < b else "up"


def _move(paddle_frect, other_paddle_frect, ball_frect, table_size):
    global _LO, _HI, _SPAN
    W = table_size[0]
    H = table_size[1]
    pw, ph = paddle_frect.size
    bw, bh = ball_frect.size
    half = ph / 2
    pc = paddle_frect.pos[1] + half
    oc = other_paddle_frect.pos[1] + half
    left = paddle_frect.pos[0] < W / 2
    clo = half
    chi = H - half
    catch = half + bh / 2
    bx = ball_frect.pos[0] + bw / 2
    by = ball_frect.pos[1] + bh / 2
    if _LO != bh / 2 - 1 or _HI != H - bh / 2 + 1:
        _LO = bh / 2 - 1
        _HI = H - bh / 2 + 1
        _SPAN = _HI - _LO

    # ball-centre x at which it touches the left / right paddle
    if left:
        xl = paddle_frect.pos[0] + pw + bw / 2
        xr = other_paddle_frect.pos[0] - bw / 2
    else:
        xl = other_paddle_frect.pos[0] + pw + bw / 2
        xr = paddle_frect.pos[0] - bw / 2

    # ---- 1. tracking ---------------------------------------------------
    p = _prev.get(left)
    _prev[left] = (bx, by)
    vx = 0.0
    vy = 0.0
    st = _trk.get(left)
    if p is not None:
        rx = bx - p[0]
        ry = by - p[1]
        if rx > 30 or rx < -30:          # ball was reset after a point
            st = None
        else:
            vx = rx
            vy = ry
            if st is not None:
                lrx, lry, evx, evy = st
                if abs(rx - lrx) > 1e-6 or abs(ry - lry) > 1e-6:
                    m = evy if evy > 0 else -evy
                    ax = evx if evx > 0 else -evx
                    near_wall = by < bh / 2 + m + 3 or by > H - bh / 2 - m - 3
                    near_pad = bx < xl + ax + 8 or bx > xr - ax - 8
                    if near_wall and not near_pad and (rx > 0) == (evx > 0):
                        vx = evx
                        vy = m if by < H / 2 else -m
                    elif near_pad and (rx > 0) != (evx > 0):
                        hl = bx < W / 2
                        rel = (by - ry * 0.5 - (pc if hl == left else oc)) / ph
                        if rel > 0.5:
                            rel = 0.5
                        elif rel < -0.5:
                            rel = -0.5
                        th = (-rel if hl else rel) * _MAXA
                        vx, vy = _bounce(evx, evy, cos(th), sin(th), hl)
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
    gap = otx - tx if otx > tx else tx - otx

    goal = H / 2
    if vx != 0 and not incoming:
        # ---- 4. ball going to the opponent: cover its possible replies --
        _plan[left] = None
        t1 = (otx - bx) / vx
        if t1 > 0:
            land, lvy = _fold(by + vy * t1, vy)
            reps = _replies(vx, lvy, land, t1, oc, clo, chi, ph, gap, not left)
            if reps:
                goal = _cover(reps)
                if goal < clo:
                    goal = clo
                elif goal > chi:
                    goal = chi
    elif incoming:
        # ---- 2. where will it reach us ---------------------------------
        t = (bx - tx) / -vx
        if t < 0:
            t = 0
        y, avy = _fold(by + vy * t, vy)
        reach = t - 1
        c_lo = pc - reach
        if c_lo < clo:
            c_lo = clo
        c_hi = pc + reach
        if c_hi > chi:
            c_hi = chi

        # ---- 3. choose the shot (a few candidates per call) -------------
        key = (vx > 0, round(vx, 6), round(avy, 6))
        pl = _plan.get(left)
        if pl is None or pl[0] != key:
            pl = [key, 0, {}]
            _plan[left] = pl
        shots = _SHOTS[left]
        scores = pl[2]
        n = len(shots)
        for _ in range(_PER_CALL if n > _PER_CALL else n):
            i = pl[1]
            pl[1] = (i + 1) % n
            rel, cs, sn = shots[i]
            c = y - rel * ph
            if c < clo or c > chi:
                scores[i] = None
                continue
            ox, oy = _bounce(vx, avy, cs, sn, left)
            ot = gap / (ox if ox > 0 else -ox)
            land, lvy = _fold(y + oy * ot, oy)
            d = land - oc
            if d < 0:
                d = -d
            margin = d - catch - ot      # > 0: opponent cannot get there
            score = margin
            if margin > 0:
                score += _WIN
            else:
                reps = _replies(ox, lvy, land, ot, oc, clo, chi, ph, gap, not left)
                if reps:
                    wp = _cover(reps)
                    if wp > c + ot:
                        wp = c + ot
                    elif wp < c - ot:
                        wp = c - ot
                    worst = -1e9
                    for y2, t2 in reps:
                        late = (y2 - wp if y2 > wp else wp - y2) - catch - t2
                        if late > worst:
                            worst = late
                    if worst > -_PAD:
                        score -= _SAFE * (worst + _PAD)
            scores[i] = score

        goal = None
        best = -1e18
        for i, score in scores.items():
            if score is None:
                continue
            c = y - shots[i][0] * ph
            if c < c_lo or c > c_hi:
                continue
            sc = score - 0.01 * (c - pc if c > pc else pc - c)
            if sc > best:
                best = sc
                goal = c
        if goal is None:
            # no evaluated shot is reachable: get as close to an edge hit
            # as we can, or at least get the ball onto the paddle
            e = _EDGE * ph
            g1 = y - e
            g2 = y + e
            goal = g1 if abs(g1 - pc) < abs(g2 - pc) else g2
            if goal < c_lo:
                goal = c_lo
            elif goal > c_hi:
                goal = c_hi
            if abs(goal - y) > catch - 2:
                goal = y

    if goal < pc - 0.5:
        return "up"
    if goal > pc + 0.5:
        return "down"
    return None
