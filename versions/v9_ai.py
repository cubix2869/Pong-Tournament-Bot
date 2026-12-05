from math import cos, sin, sqrt, pi, floor

_EDGE = 0.54   # aim a bit past the edge, angle maxes out at 0.5 anyway
_NSHOT = 21    # shots to try
_NREP = 11     # opp replies to try
_PER_CALL = 3  # shots checked per frame
_LO = 6.5      # where ball bounces off top/bottom
_HI = 273.5    # (updated from table size)
_SPAN = _HI - _LO
_SAFE = 2.0    # how much i care about being late after
_PAD = 10.0    # extra px buffer
_WIN = 1000.0  # opp can't reach it = free point
_MAXA = 45 * pi / 180
_MULT = 1.2    # speedup per hit, learns it if diff
_STICK = 20.0  # bonus for sticking w/ the shot i already picked


def _table(rels):
    # precompute cos/sin for each offset, both sides
    out = {True: [], False: []}
    for r in rels:
        rc = 0.5 if r > 0.5 else (-0.5 if r < -0.5 else r)
        for left in (True, False):
            th = (-rc if left else rc) * _MAXA
            out[left].append((r, cos(th), sin(th)))
    return out


# edges first so best shots get checked first
_S = [(i / (_NSHOT - 1) - 0.5) * 2 * _EDGE for i in range(_NSHOT)]
_S.sort(key=lambda r: -abs(r))
_SHOTS = _table(_S)
_REPS = _table([i / (_NREP - 1) - 0.5 for i in range(_NREP)])

_prev = {}
_trk = {}
_plan = {}
_opc = {}      # opp paddle last frame
_om = {}       # stuff learned about opp/game

_OPP_REL = True    # learn where opp hits on its paddle
_OPP_DELAY = True  # learn opp reaction time
_ADAPT = True      # learn paddle speeds + bounce speedup
_REL_WIN = 16      # keep last 16 hits
_REL_MIN = 6       # need 6 before using it


def _fold(y, vy):
    # where ball ends up after wall bounces + its y dir
    u = y - _LO
    k = floor(u / _SPAN)
    u -= k * _SPAN
    if k % 2:
        return _HI - u, -vy
    return _LO + u, vy


def _bounce(vx, vy, c, s, left):
    # same bounce math as the game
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
    return x * _MULT, y * _MULT


def _replies(vx, vy, land, t_arr, oc, clo, chi, ph, gap, opp_left,
             ospd=1.0, rmin=-0.55, rmax=0.55):
    # every return opp can make -> (y, time) on my side
    lo = oc - t_arr * ospd
    hi = oc + t_arr * ospd
    if lo < clo:
        lo = clo
    if hi > chi:
        hi = chi
    r_lo = (land - hi) / ph - 0.05
    r_hi = (land - lo) / ph + 0.05
    if r_lo > 0.55 or r_hi < -0.55:
        return None              # opp can't get there
    if rmin > r_lo:
        r_lo = rmin
    if rmax < r_hi:
        r_hi = rmax
    if r_lo > r_hi:
        # habits don't fit, just use physics
        r_lo = (land - hi) / ph - 0.05
        r_hi = (land - lo) / ph + 0.05
    out = []
    for r, c, s in _REPS[opp_left]:
        if r < r_lo or r > r_hi:
            continue
        rx, ry = _bounce(vx, vy, c, s, opp_left)
        t2 = gap / (rx if rx > 0 else -rx)
        out.append((_fold(land + ry * t2, ry)[0], t2))
    return out


def _cover(reps):
    # best spot to wait so i'm least late in worst case
    a = -1e9
    b = 1e9
    for y2, t2 in reps:
        if y2 - t2 > a:
            a = y2 - t2
        if y2 + t2 < b:
            b = y2 + t2
    return (a + b) / 2



def _static_budget(t, left_to_do):
    # how many shot trajectories to work out this frame
    return _PER_CALL


def _dyn(c, ot, land, reps, oc, ospd, mspd, delay, rmin, rmax, catch, clo, chi, ph):
    # score one cached shot using where everyone is right now
    d = land - oc
    if d < 0:
        d = -d
    margin = d - catch - ot * ospd   # > 0 means opp can't make it
    if margin > 0:
        return _WIN + margin
    score = margin
    # opp could get there but if it's slow prob won't
    if delay > 0.5:
        lm = d - catch - (ot - delay if ot > delay else 0) * ospd
        if lm > 0:
            score += 0.5 * _WIN + lm
    # which replies can opp actually make from where it is
    lo = oc - ot * ospd
    hi = oc + ot * ospd
    if lo < clo:
        lo = clo
    if hi > chi:
        hi = chi
    r_lo = (land - hi) / ph - 0.05
    r_hi = (land - lo) / ph + 0.05
    if r_lo > 0.55 or r_hi < -0.55:
        return score
    h_lo = r_lo if r_lo > rmin else rmin
    h_hi = r_hi if r_hi < rmax else rmax
    if h_lo <= h_hi:
        r_lo = h_lo
        r_hi = h_hi
    a = -1e9
    b = 1e9
    for r, y2, t2 in reps:
        if r < r_lo or r > r_hi:
            continue
        t2 *= mspd
        if y2 - t2 > a:
            a = y2 - t2
        if y2 + t2 < b:
            b = y2 + t2
    if a < -1e8:
        return score
    # best spot i can get to after the shot, then worst-case lateness
    wp = (a + b) / 2
    mv = ot * mspd
    if wp > c + mv:
        wp = c + mv
    elif wp < c - mv:
        wp = c - mv
    worst = (a - wp if a - wp > wp - b else wp - b) - catch
    if worst > -_PAD:
        score -= _SAFE * (worst + _PAD)
    return score

def pong_ai(paddle_frect, other_paddle_frect, ball_frect, table_size):
    try:
        return _move(paddle_frect, other_paddle_frect, ball_frect, table_size)
    except Exception:
        # shouldn't happen, just follow ball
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

    # x where ball touches each paddle
    if left:
        xl = paddle_frect.pos[0] + pw + bw / 2
        xr = other_paddle_frect.pos[0] - bw / 2
    else:
        xl = other_paddle_frect.pos[0] + pw + bw / 2
        xr = paddle_frect.pos[0] - bw / 2

    # tracking
    p = _prev.get(left)
    _prev[left] = (bx, by)
    vx = 0.0
    vy = 0.0
    st = _trk.get(left)
    hit_rel = None
    if p is not None:
        rx = bx - p[0]
        ry = by - p[1]
        if rx > 30 or rx < -30:          # reset after point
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
                        hit_rel = (hl, rel, sqrt(evx * evx + evy * evy))
            st = (rx, ry, vx, vy)
    _trk[left] = st

    # opp/game model
    om = _om.get(left)
    if om is None:
        om = {"mspd": 1.0, "ospd": 1.0, "rels": [], "delay": 0.0,
              "wait": None, "mults": [], "pre": None, "lastpc": pc,
              "oh": {}, "mh": {}, "dls": []}
        _om[left] = om
    o_prev = _opc.get(left)
    _opc[left] = oc
    odv = 0.0 if o_prev is None else oc - o_prev
    if _ADAPT:
        # paddle speed = most common step size
        a = odv if odv > 0 else -odv
        if a > 1e-9:
            k = round(a, 3)
            oh = om["oh"]
            oh[k] = oh.get(k, 0) + 1
            if oh[k] > oh.get(om["ospd"], 0):
                om["ospd"] = k
        a = pc - om["lastpc"]
        if a < 0:
            a = -a
        if a > 1e-9:
            k = round(a, 3)
            mh = om["mh"]
            mh[k] = mh.get(k, 0) + 1
            if mh[k] > mh.get(om["mspd"], 0):
                om["mspd"] = k
    om["lastpc"] = pc
    if hit_rel is not None:
        if hit_rel[0] != left and _OPP_REL:
            rl = om["rels"]
            rl.append(hit_rel[1])
            if len(rl) > _REL_WIN:
                del rl[0]
        om["pre"] = hit_rel[2]       # speed before hit
    elif om["pre"] is not None and st is not None and st[0] == vx and st[1] == vy:
        # clean frame after hit, measure speedup
        if _ADAPT:
            pre = om["pre"]
            ratio = sqrt(vx * vx + vy * vy) / pre if pre > 0 else 0
            if 1.01 < ratio < 2.0:
                ml = om["mults"]
                ml.append(ratio)
                if len(ml) > 9:
                    del ml[0]
                srt = sorted(ml)
                global _MULT
                _MULT = srt[len(srt) // 2]
        om["pre"] = None
    mspd = om["mspd"]
    ospd = om["ospd"]
    rmin = -0.55
    rmax = 0.55
    rl = om["rels"]
    if _OPP_REL and len(rl) >= _REL_MIN:
        rmin = min(rl) - 0.1
        rmax = max(rl) + 0.1
    delay = om["delay"] if _OPP_DELAY else 0.0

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
        # ball going to opp, get in position for its return
        _plan[left] = None
        t1 = (otx - bx) / vx
        if t1 > 0:
            land, lvy = _fold(by + vy * t1, vy)
            # count frames till opp starts moving
            w = om["wait"]
            if w is None:
                need = land - oc
                if need > catch or need < -catch:
                    om["wait"] = [0, 1 if need > 0 else -1]
                else:
                    om["wait"] = [-1, 0]
            elif w[0] >= 0:
                if odv * w[1] > 0:
                    dl = om["dls"]
                    dl.append(w[0])
                    if len(dl) > 9:
                        del dl[0]
                    if _OPP_DELAY and len(dl) >= 5:
                        om["delay"] = sorted(dl)[len(dl) // 2]
                    w[0] = -1
                else:
                    w[0] += 1
            reps = _replies(vx, lvy, land, t1, oc, clo, chi, ph, gap, not left,
                            ospd, rmin, rmax)
            if reps:
                goal = _cover(reps)
                if goal < clo:
                    goal = clo
                elif goal > chi:
                    goal = chi
    elif incoming:
        om["wait"] = None
        # where it'll get to me
        t = (bx - tx) / -vx
        if t < 0:
            t = 0
        y, avy = _fold(by + vy * t, vy)
        reach = (t - 1) * mspd
        c_lo = pc - reach
        if c_lo < clo:
            c_lo = clo
        c_hi = pc + reach
        if c_hi > chi:
            c_hi = chi

        # pick shot. static stuff (trajectories) cached per flight,
        # dynamic stuff (opp position etc) redone every frame
        key = (vx > 0, round(vx, 6), round(avy, 6), round(y, 3))
        pl = _plan.get(left)
        if pl is None or pl[0] != key:
            pl = [key, 0, {}, None]
            _plan[left] = pl
        shots = _SHOTS[left]
        cache = pl[2]
        n = len(shots)
        todo = _static_budget(t, n - len(cache))
        while todo > 0 and len(cache) < n:
            i = pl[1]
            pl[1] = i + 1
            rel, cs, sn = shots[i]
            off = rel * ph
            c = y - off
            if c < clo or c > chi:
                cache[i] = None
                continue
            ox, oy = _bounce(vx, avy, cs, sn, left)
            ot = gap / (ox if ox > 0 else -ox)
            land, lvy = _fold(y + oy * ot, oy)
            reps = []
            for r, rc, rs in _REPS[not left]:
                rx, ry = _bounce(ox, lvy, rc, rs, not left)
                t2 = gap / (rx if rx > 0 else -rx)
                reps.append((r, _fold(land + ry * t2, ry)[0], t2))
            cache[i] = (c, ot, land, reps)
            todo -= 1

        goal = None
        best = -1e18
        bi = None
        for i, sh in cache.items():
            if sh is None:
                continue
            c, ot, land, reps = sh
            if c < c_lo or c > c_hi:
                continue
            score = _dyn(c, ot, land, reps, oc, ospd, mspd, delay, rmin, rmax,
                         catch, clo, chi, ph)
            score -= 0.01 * (c - pc if c > pc else pc - c)
            if i == pl[3]:
                score += _STICK          # don't flip-flop between shots
            if score > best:
                best = score
                goal = c
                bi = i
        pl[3] = bi
        if goal is None:
            # can't reach a good shot, just try to hit it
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
