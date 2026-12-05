from math import cos, sin, sqrt, pi, floor, atan2
from random import random
from time import perf_counter

_EDGE = 0.50   # aim right at the edge, that's where the angle maxes out
_NSHOT = 41    # shots to try
_NREP = 11     # opp replies to try
_PER_CALL = 7  # max shots checked per frame
_MIN_CALL = 3  # always check at least this many
_BUDGET = 0.0001  # stop adding more after 0.1 ms (slow pc = fewer shots)
_LO = 6.5      # where ball bounces off top/bottom
_HI = 273.5    # (updated from table size)
_SPAN = _HI - _LO
_SAFE = 3.2    # how much i care about being late after
_PAD = 15.3    # extra px buffer
_WIN = 1000.0  # opp can't reach it = free point
_MAXA = 45 * pi / 180
_MULT = 1.2    # speedup per hit, learns it if diff
_LIKELY = 1.0  # how much a 'prob winner' counts vs a sure one
_TRAVEL = 0.02 # small cost per px i have to move
_CAP = 60.0    # sure winners past this margin all count the same
_JIT = 5.0     # random tiebreak between those, so i'm not predictable
_VXW = 2.0     # rally speed: slow it down if i'm worse placed, speed up if opp is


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
_OPP_POS = True    # guess where opp will be when i hit it
_POS_MIN = 6       # flights before trusting the guess
_POS_GAIN = 1.0    # guess must beat 'opp stays put' by this many px


def _set_angle(a):
    # max bounce angle changed (or reset): redo the trig tables
    global _MAXA, _SHOTS, _REPS
    if abs(a - _MAXA) > 1e-9:
        _MAXA = a
        _SHOTS = _table(_S)
        _REPS = _table([i / (_NREP - 1) - 0.5 for i in range(_NREP)])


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


def pong_ai(paddle_frect, other_paddle_frect, ball_frect, table_size):
    try:
        return _move(paddle_frect, other_paddle_frect, ball_frect, table_size)
    except Exception:
        # shouldn't happen, just follow ball
        c = paddle_frect.pos[1] + paddle_frect.size[1] / 2
        b = ball_frect.pos[1] + ball_frect.size[1] / 2
        return "down" if c < b else "up"


def _move(paddle_frect, other_paddle_frect, ball_frect, table_size):
    global _LO, _HI, _SPAN, _MULT
    t0 = perf_counter()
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
    o0 = _om.get(left)
    q0 = _opc.get(left)
    if (bx == W / 2 and by == H / 2 and o0 is not None
            and (abs(pc - o0["lastpc"]) > o0["mspd"] + 0.5
                 or (q0 is not None and abs(oc - q0) > o0["ospd"] + 0.5))):
        # new serve + a paddle teleported = new game: forget the last opp
        for d in (_prev, _trk, _plan, _opc, _om):
            d.pop(left, None)
        _set_angle(45 * pi / 180)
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
    reset = False
    if p is not None:
        rx = bx - p[0]
        ry = by - p[1]
        if rx > 30 or rx < -30:          # reset after point
            st = None
            reset = True
        else:
            vx = rx
            vy = ry
            if st is not None:
                lrx, lry, evx, evy = st
                if abs(rx - lrx) > 1e-6 or abs(ry - lry) > 1e-6:
                    # something bounced last frame, replay it from where the ball was
                    x0, y0 = p
                    hl = evx < 0                 # paddle it was heading to
                    tau = ((xl if hl else xr) - x0) / evx if evx else 9.0
                    if -1.0 < tau <= 1.0:
                        # crossed that paddle's line during the frame
                        yc, vyc = _fold(y0 + evy * tau, evy)
                        if hl == left:
                            pcen = pc
                        elif left:
                            pcen = oc
                        else:
                            # i'm on the right: the left paddle already moved this
                            # frame before i got called, use where it was
                            q = _opc.get(left)
                            pcen = oc if q is None else q
                        if abs(yc - pcen) < catch + 1:
                            rel = (yc - pcen) / ph
                            if rel > 0.5:
                                rel = 0.5
                            elif rel < -0.5:
                                rel = -0.5
                            th = (-rel if hl else rel) * _MAXA
                            vx, vy = _bounce(evx, vyc, cos(th), sin(th), hl)
                            ye = yc + vy * (1 - tau)
                            if ye < _LO or ye > _HI:   # wall right after
                                vy = -vy
                            hit_rel = (hl, rel, sqrt(evx * evx + evy * evy), evx, vyc, ye < _LO or ye > _HI)
                    elif (rx > 0) == (evx > 0):
                        ye = y0 + evy
                        if ye <= _LO or ye >= _HI:     # wall bounce
                            vx = evx
                            vy = -evy
            st = (rx, ry, vx, vy)
    _trk[left] = st

    # opp/game model
    om = _om.get(left)
    if om is None:
        om = {"mspd": 1.0, "ospd": 1.0, "rels": [], "delay": 0.0,
              "wait": None, "mults": [], "pre": None, "lastpc": pc,
              "oh": {}, "mh": {}, "dls": [], "tp": None, "terr": {}, "tn": 0, "angs": [], "age": 0}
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
            if oh[k] > 64:
                for kk in oh:
                    oh[kk] //= 2
            if oh[k] > oh.get(om["ospd"], 0):
                om["ospd"] = k
        a = pc - om["lastpc"]
        if a < 0:
            a = -a
        if a > 1e-9:
            k = round(a, 3)
            mh = om["mh"]
            mh[k] = mh.get(k, 0) + 1
            if mh[k] > 64:
                for kk in mh:
                    mh[kk] //= 2
            if mh[k] > mh.get(om["mspd"], 0):
                om["mspd"] = k
    om["lastpc"] = pc
    if reset:
        om["tp"] = None
    if om["pre"] is not None:
        om["age"] += 1
    if hit_rel is not None:
        if hit_rel[0] != left and _OPP_REL:
            rl = om["rels"]
            rl.append(hit_rel[1])
            if len(rl) > _REL_WIN:
                del rl[0]
        om["pre"] = hit_rel          # speed etc before hit
        om["age"] = 0
    elif om["pre"] is not None and st is not None and st[0] == vx and st[1] == vy:
        # clean frame after hit, measure speedup
        if _ADAPT:
            hr = om["pre"]
            pre = hr[2]
            ratio = sqrt(vx * vx + vy * vy) / pre if pre > 0 else 0
            ar = hr[1] if hr[1] > 0 else -hr[1]
            if (om["age"] == 1 and not hr[5] and 0.12 < ar < 0.45
                    and (vx if vx > 0 else -vx) > 1.03 * _MULT):
                # solve the bounce for the paddle angle -> max angle
                th = (pi - atan2(hr[4], hr[3]) - atan2(vy, vx)) / 2
                while th > pi / 2:
                    th -= pi
                while th <= -pi / 2:
                    th += pi
                ma = th / (-hr[1] if hr[0] else hr[1])
                if 0.1 < ma < 1.5:
                    al = om["angs"]
                    al.append(ma)
                    if len(al) > 7:
                        del al[0]
                    if len(al) >= 5:
                        md = sorted(al)[len(al) // 2]
                        if abs(md - _MAXA) > 0.0175:
                            _set_angle(md)
            if 1.01 < ratio < 2.0:
                ml = om["mults"]
                ml.append(ratio)
                if len(ml) > 9:
                    del ml[0]
                srt = sorted(ml)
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
        tp = om["tp"]
        if tp is not None:
            # i just hit it: check my guesses of where opp would be
            om["tp"] = None
            terr = om["terr"]
            for nm, pv in tp.items():
                e = oc - pv if oc > pv else pv - oc
                terr[nm] = terr[nm] * 0.8 + e * 0.2 if nm in terr else e
            om["tn"] += 1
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

        # pick shot, few per frame
        key = (vx > 0, round(vx, 6), round(avy, 6))
        pl = _plan.get(left)
        if pl is None or pl[0] != key:
            pl = [key, 0, {}, [random() * _JIT for _ in range(len(_SHOTS[left]))], {}, False]
            _plan[left] = pl
        shots = _SHOTS[left]
        scores = pl[2]
        jit = pl[3]
        stat = pl[4]       # stuff that doesn't change this flight
        n = len(shots)

        # where will opp be when i hit it? (guess its target, it moves at ospd)
        oc_eff = oc
        if _OPP_POS:
            a = -1e9
            b = 1e9
            for s_ in stat.values():
                if s_ and c_lo <= s_[0] <= c_hi:
                    tt = s_[3] * ospd
                    if s_[4] - tt > a:
                        a = s_[4] - tt
                    if s_[4] + tt < b:
                        b = s_[4] + tt
            tg = {"center": H / 2, "chase": y}
            if a > -1e9:
                cv = (a + b) / 2
                tg["cover"] = clo if cv < clo else (chi if cv > chi else cv)
            mv = ospd * t
            terr = om["terr"]
            if om["tn"] >= _POS_MIN and terr:
                bm = min(terr, key=terr.get)
                if bm in tg and terr[bm] < terr.get("stay", 1e9) - _POS_GAIN:
                    dl = tg[bm] - oc
                    if odv * dl > 0:
                        # still on its way there (if it stopped, it already arrived)
                        oc_eff = oc + (mv if dl > mv else (-mv if dl < -mv else dl))
            if not pl[5] and len(stat) == n and "cover" in tg:
                # write down guesses once per flight, check them when i hit it
                pl[5] = True
                tp = {"stay": oc}
                for nm, g in tg.items():
                    dl = g - oc
                    tp[nm] = oc + (mv if dl > mv else (-mv if dl < -mv else dl))
                om["tp"] = tp
        for k in range(_PER_CALL if n > _PER_CALL else n):
            if k >= _MIN_CALL and perf_counter() - t0 > _BUDGET:
                break
            i = pl[1]
            pl[1] = (i + 1) % n
            sv = stat.get(i)
            if sv is None:
                rel, cs, sn = shots[i]
                c = y - rel * ph
                if c < clo or c > chi:
                    stat[i] = False
                    scores[i] = None
                    continue
                ox, oy = _bounce(vx, avy, cs, sn, left)
                ot = gap / (ox if ox > 0 else -ox)
                land, lvy = _fold(y + oy * ot, oy)
                stat[i] = (c, ox, oy, ot, land, lvy)
            elif sv is False:
                scores[i] = None
                continue
            else:
                c, ox, oy, ot, land, lvy = sv
            d = land - oc_eff
            if d < 0:
                d = -d
            margin = d - catch - ot * ospd   # > 0 means opp can't make it
            score = margin
            if margin > 0:
                score = _WIN + (margin if margin < _CAP else _CAP)
                if margin >= _CAP:
                    score += jit[i]      # comfy winners: pick one at random
            else:
                # opp could get there but if it's slow prob won't
                if delay > 0.5:
                    lm = d - catch - (ot - delay if ot > delay else 0) * ospd
                    if lm > 0:
                        score += _LIKELY * _WIN + lm
                reps = _replies(ox, lvy, land, ot, oc_eff, clo, chi, ph, gap, not left,
                                ospd, rmin, rmax)
                if reps:
                    wp = _cover(reps)
                    mv = ot * mspd
                    if wp > c + mv:
                        wp = c + mv
                    elif wp < c - mv:
                        wp = c - mv
                    worst = -1e9
                    for y2, t2 in reps:
                        late = (y2 - wp if y2 > wp else wp - y2) - catch - t2 * mspd
                        if late > worst:
                            worst = late
                    if worst > -_PAD:
                        score -= _SAFE * (worst + _PAD)
                    if _VXW:
                        # margin = how late opp is, worst = how late i am
                        ax = ox if ox > 0 else -ox
                        score += _VXW * ax if margin > worst else -_VXW * ax
            scores[i] = score

        goal = None
        best = -1e18
        for i, score in scores.items():
            if score is None:
                continue
            c = y - shots[i][0] * ph
            if c < c_lo or c > c_hi:
                continue
            sc = score - _TRAVEL * (c - pc if c > pc else pc - c)
            if sc > best:
                best = sc
                goal = c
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
