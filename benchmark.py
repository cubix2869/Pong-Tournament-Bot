"""Headless testing and profiling for pong_ai.py.

Uses the real classes from PongAIvsAI.py (Paddle, Ball, check_point) and the
same frame loop as game_loop(), just without drawing, so results match the
real game. Run `python3 benchmark.py validate` to check that.

Commands (run from this folder):
  validate                 harness gives the same scores as the official game_loop
  physics  [BOT]           prediction / bounce / tracking error vs the engine
  timing   [BOT]           per-call time percentiles, cold starts, timeout wrapper test
  match    A B [N] [T]     A vs B, both sides, N seeds to T points, full stats
  pool     BOT [options]   paired evaluation vs an opponent pool (with std errors)
  rr       BOT1 BOT2 ...   round robin, Elo-style leaderboard
  robust   [BOT]           changed game parameters (tie-break settings)
  numpy                    NumPy vs pure Python cost of scoring N candidate shots

A BOT is a .py path (e.g. pong_ai.py, baseline_v14.py) or a name from opponents.py.
pool options: --pool strong|heldout|weak|name,name  --seeds 24  --seed0 1500
              --target 100  --cfg '{"_VXW": 3}'  --base baseline_v14.py  --procs 10

--fixed (before the command, e.g. `benchmark.py --fixed pool pong_ai.py`): turns off the
0.1 ms self-timing in every bot that has it, so each frame scores the full shot count.
Games are then fully deterministic and results don't depend on CPU load or on which
core (performance / efficiency) a worker lands on. Use it for all A/B comparisons.
"""
import os, sys, json, math, time, random, hashlib, argparse, statistics, io, contextlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
import PongAIvsAI as G
import opponents


def _direct_move(self, enemy_frect, ball_frect, table_size):
    """Paddle.move exactly as the course distributes PongAIvsAI.py (the bot is called directly).
    Some copies switch on the thread-based timeout wrapper inside Paddle.move; the harness measures
    and enforces the time limit itself (see _wrap and `timing --wrapper`), so it always uses this."""
    direction = self.move_getter(self.frect.copy(), enemy_frect.copy(), ball_frect.copy(), tuple(table_size))
    if direction == "up":
        self.frect.move_ip(0, -self.speed)
    elif direction == "down":
        self.frect.move_ip(0, self.speed)
    to_bottom = (self.frect.pos[1]+self.frect.size[1])-table_size[1]
    if to_bottom > 0:
        self.frect.move_ip(0, -to_bottom)
    to_top = self.frect.pos[1]
    if to_top < 0:
        self.frect.move_ip(0, -to_top)


G.Paddle.move = _direct_move

DEFAULT = dict(table_size=(440, 280), paddle_size=(10, 70), ball_size=(15, 15), paddle_speed=1,
               max_angle=45, paddle_bounce=1.2, wall_bounce=1.0, dust_error=0.0,
               init_speed_mag=2, timeout=0.0003)


# ---------------------------------------------------------------- bots

def build(spec, cfg=None):
    """Fresh bot instance. cfg = module constants to override (for .py bots)."""
    if not spec.endswith(".py"):
        return opponents.make(spec)
    m = opponents.load_file(spec if os.path.isabs(spec) else os.path.join(HERE, spec))
    for k, v in (cfg or {}).items():
        setattr(m, k, v)
    if cfg and ("_EDGE" in cfg or "_NSHOT" in cfg):          # rebuild shot table
        S = [(i / (m._NSHOT - 1) - 0.5) * 2 * m._EDGE for i in range(m._NSHOT)]
        S.sort(key=lambda r: -abs(r))
        if hasattr(m, "_S"):
            m._S = S             # so a later trig-table rebuild (_set_angle) keeps the override
        m._SHOTS = m._table(S)
    if cfg and "_NREP" in cfg:
        m._REPS = m._table([i / (m._NREP - 1) - 0.5 for i in range(m._NREP)])
    fn = m.pong_ai
    fn.module = m
    return fn


# ---------------------------------------------------------------- game

class Side:
    def __init__(self):
        self.times = []          # ns per call
        self.errors = 0          # exceptions (official wrapper turns these into "no move")
        self.timeouts = 0        # calls over the limit
        self.points = 0
        self.hits = 0
        self.winners = 0         # hits the receiver could not reach
        self.miss_avoidable = 0  # points lost on a ball we could have reached
        self.miss_forced = 0     # points lost on a ball nobody could reach


def _wrap(fn, side, limit_ns, enforce):
    pc = time.perf_counter_ns

    def call(*a):
        t0 = pc()
        try:
            r = fn(*a)
        except Exception:
            side.errors += 1
            r = None
        dt = pc() - t0
        side.times.append(dt)
        if dt > limit_ns:
            side.timeouts += 1
            if enforce:
                return None
        if r not in ("up", "down", None):
            side.errors += 1
            r = None
        return r
    return call


def _reach(ball, recv, ts, speed):
    """Could the receiving paddle still reach this ball? (exact fold, current state)"""
    bw, bh = ball.size
    vx, vy = ball.speed
    if vx == 0:
        return True
    bx = ball.frect.pos[0] + bw / 2
    by = ball.frect.pos[1] + bh / 2
    tx = recv.frect.pos[0] + recv.frect.size[0] + bw / 2 if recv.facing else recv.frect.pos[0] - bw / 2
    t = (tx - bx) / vx
    if t < 0:
        return False
    lo, hi = bh / 2 - 1, ts[1] - bh / 2 + 1
    y = opponents.fold(by + vy * t, vy, lo, hi)[0]
    pc = recv.frect.pos[1] + recv.frect.size[1] / 2
    need = abs(y - pc) - (recv.frect.size[1] / 2 + bh / 2)
    return need <= t * speed + 1.0


def play(left, right, target, seed, cfg=None, enforce_timeout=False, sides=None, hook=None):
    """One game. Returns [left_score, right_score]; per-side stats go into `sides`."""
    c = dict(DEFAULT)
    c.update(cfg or {})
    ts = tuple(c["table_size"])
    random.seed(seed)
    P = [G.Paddle((20, ts[1] / 2), c["paddle_size"], c["paddle_speed"], c["max_angle"], 1, c["timeout"]),
         G.Paddle((ts[0] - 20, ts[1] / 2), c["paddle_size"], c["paddle_speed"], c["max_angle"], 0, c["timeout"])]
    S = sides if sides is not None else [Side(), Side()]
    lim = int(c["timeout"] * 1e9)
    P[0].move_getter = _wrap(left, S[0], lim, enforce_timeout)
    P[1].move_getter = _wrap(right, S[1], lim, enforce_timeout)
    mk = lambda: G.Ball(ts, c["ball_size"], c["paddle_bounce"], c["wall_bounce"], c["dust_error"], c["init_speed_mag"])
    ball = mk()
    score = [0, 0]
    rally = []                  # hits per point
    maxspd = 0.0
    hits = 0
    last_ok = None              # was the last ball still reachable for its receiver when it was hit?
    first = True
    while max(score) < target:
        old = score[:]
        ball, score = G.check_point(score, ball, ts)
        if score != old:
            loser = 0 if score[1] > old[1] else 1
            S[1 - loser].points += 1
            if last_ok:
                S[loser].miss_avoidable += 1
            else:
                S[loser].miss_forced += 1
            rally.append(hits)
            hits = 0
            last_ok = None
            first = True
        if hook:
            hook(P, ball, ts)
        P[0].move(P[1].frect, ball.frect, ts)
        P[1].move(P[0].frect, ball.frect, ts)
        vx0 = ball.speed[0]
        f = int((ball.speed[0] ** 2 + ball.speed[1] ** 2) ** .5)
        if f > 0:
            for i in range(f):
                ball.move(P, ts, 1. / f)
        else:
            ball.move(P, ts, 1)
        vx1 = ball.speed[0]
        if first and vx1 != 0:   # serve: judge reachability from the start
            last_ok = _reach(ball, P[1] if vx1 > 0 else P[0], ts, c["paddle_speed"])
            first = False
        if (vx0 > 0) != (vx1 > 0):   # paddle hit this frame
            shooter = 0 if vx1 > 0 else 1
            hits += 1
            S[shooter].hits += 1
            last_ok = _reach(ball, P[1 - shooter], ts, c["paddle_speed"])
            if not last_ok:
                S[shooter].winners += 1
            sp = math.hypot(*ball.speed)
            if sp > maxspd:
                maxspd = sp
    if sides is not None:
        sides.append({"rally": rally, "maxspd": maxspd})
    return score


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else 0


# ---------------------------------------------------------------- validate

def cmd_validate(a):
    """Same seed + bots: our loop vs the official game_loop (display off)."""
    import pygame
    pygame.init()
    screen = pygame.display.set_mode(DEFAULT["table_size"])
    pairs = [("chaser", "pred"), ("pong_ai.py", "chaser"), ("pong_ai.py", "v12"), ("minimax", "pong_ai.py")]
    allok = True
    for i, (l, r) in enumerate(pairs):
        seed = 100 + i
        ours = play(build(l), build(r), 21, seed)
        random.seed(seed)
        c = DEFAULT
        P = [G.Paddle((20, 140), c["paddle_size"], 1, 45, 1, c["timeout"]),
             G.Paddle((420, 140), c["paddle_size"], 1, 45, 0, c["timeout"])]
        P[0].move_getter, P[1].move_getter = build(l), build(r)
        ball = G.Ball(c["table_size"], c["ball_size"], 1.2, 1.0, 0.0, 2)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            G.game_loop(screen, P, ball, c["table_size"], 80, 3, 21, 0)
        official = json.loads(buf.getvalue().strip().splitlines()[-1])
        ok = official == ours
        allok &= ok
        print("%-12s vs %-12s harness %-9s official %-9s %s" % (l, r, ours, official, "MATCH" if ok else "DIFFERENT"))
    print("harness matches official engine" if allok else "MISMATCH")


# ---------------------------------------------------------------- physics

def cmd_physics(a):
    bot = a.bot or "pong_ai.py"
    m = opponents.load_file(os.path.join(HERE, bot))
    rng = random.Random(1)
    ts = DEFAULT["table_size"]
    W, H = ts
    bw, bh = DEFAULT["ball_size"]
    m._LO, m._HI = bh / 2 - 1, H - bh / 2 + 1
    m._SPAN = m._HI - m._LO
    e_arr, e_con, e_vx, e_vy = [], [], [], []
    byspd = {}
    N = a.n
    for trial in range(N):
        spd = rng.uniform(2, 20)
        right = rng.random() < 0.5
        ang = rng.uniform(-1.2, 1.2)
        vx, vy = spd * math.cos(ang), spd * math.sin(ang)
        if abs(vx) < 1:
            continue
        if not right:
            vx = -vx
        x0 = rng.uniform(W / 2 - 120, W / 2 + 120)
        y0 = rng.uniform(bh / 2, H - bh / 2)
        facing = 0 if right else 1
        px = W - 20 if right else 20
        tx = (px - 5) - bw / 2 if right else (px + 5) + bw / 2

        def mkball():
            b = G.Ball(ts, (bw, bh), 1.2, 1.0, 0.0, 2)
            b.frect = G.fRect((x0 - bw / 2, y0 - bh / 2), (bw, bh))
            b.speed = (vx, vy)
            return b

        # 1) no paddle: where does the centre cross the contact line?
        b = mkball()
        prev = b.get_center()
        cross = None
        for fr in range(2000):
            f = int(math.hypot(*b.speed))
            for i in range(f):
                b.move([], ts, 1. / f)
                cxy = b.get_center()
                if (cxy[0] - tx) * (prev[0] - tx) <= 0 and cxy[0] != prev[0]:
                    k = (tx - prev[0]) / (cxy[0] - prev[0])
                    cross = prev[1] + k * (cxy[1] - prev[1])
                    break
                prev = cxy
            if cross is not None:
                break
        t = (tx - x0) / vx
        yp, avy = m._fold(y0 + vy * t, vy)
        if cross is None:
            continue
        e_arr.append(abs(yp - cross))
        # 2) with a paddle at a random offset: contact y and outgoing velocity
        off = rng.uniform(-40, 40)
        pad = G.Paddle((px, yp + off), (10, 70), 1, 45, facing, 0.0003)
        rec = []
        orig = pad.get_angle
        pad.get_angle = lambda y: (rec.append(y), orig(y))[1]
        b = mkball()
        cap = None
        for fr in range(2000):
            f = int(math.hypot(*b.speed))
            for i in range(f):
                b.move([pad], ts, 1. / f)
                if rec:
                    cap = b.speed
                    break
            if rec:
                break
        if not rec:
            continue
        e_con.append(abs(yp - rec[0]))
        rel = (rec[0] - (pad.frect.pos[1] + 35)) / 70
        rel = max(-0.5, min(0.5, rel))
        left = not right
        th = (-rel if left else rel) * m._MAXA
        ox, oy = m._bounce(vx, avy, math.cos(th), math.sin(th), left)
        e_vx.append(abs(ox - cap[0]))
        e_vy.append(abs(oy - cap[1]))
        byspd.setdefault(int(spd // 4) * 4, []).append(abs(yp - rec[0]))
    show = lambda n, v: print("  %-28s n=%-5d mean %.4f  p50 %.4f  p95 %.4f  p99 %.4f  max %.4f" % (
        n, len(v), statistics.mean(v), pct(v, .5), pct(v, .95), pct(v, .99), max(v)))
    print("Random states (speed 2-20, both directions, any number of wall bounces):")
    show("arrival y, no paddle (px)", e_arr)
    show("contact y, paddle (px)", e_con)
    show("outgoing vx (px/frame)", e_vx)
    show("outgoing vy (px/frame)", e_vy)
    for k in sorted(byspd):
        show("contact y, speed %d-%d" % (k, k + 4), byspd[k])
    # 3) in real games: tracked velocity and end-to-end intercept error
    track_err, pred_err = [], {}
    for opp, seed in (("v12", 1), ("s_aggr", 2), ("minimax", 3), ("chaser", 4)):
        me = build(bot)
        mod = me.module
        pend = []
        holder = {}

        def spy(p, o, b, t, me=me, mod=mod, pend=pend, holder=holder):
            r = me(p, o, b, t)
            ball = holder.get("ball")
            left = p.pos[0] < t[0] / 2
            st = mod._trk.get(left)
            if ball is not None and st is not None:
                track_err.append(math.hypot(st[2] - ball.speed[0], st[3] - ball.speed[1]))
                vx, vy = st[2], st[3]
                bx = b.pos[0] + b.size[0] / 2
                by = b.pos[1] + b.size[1] / 2
                tx = p.pos[0] - b.size[0] / 2 if not left else p.pos[0] + p.size[0] + b.size[0] / 2
                if vx != 0 and (vx > 0) == (not left):
                    tt = (tx - bx) / vx
                    pend.append((tt, mod._fold(by + vy * tt, vy)[0]))
                else:
                    pend.clear()
            return r

        def hook2(P, ball, ts, holder=holder, pend=pend):
            if holder.get("ball") is not ball:   # new serve: forget old predictions
                pend.clear()
            holder["ball"] = ball

        sides = [Side(), Side()]
        oppf = build(opp)
        # patch our paddle's get_angle to catch real contact points
        real_init = G.Paddle.__init__

        def init(self, *aa, **kk):
            real_init(self, *aa, **kk)
            if self.facing == 0:      # we play on the right
                orig2 = self.get_angle

                def ga(y, orig2=orig2):
                    for tt, yy in pend:
                        pred_err.setdefault(min(int(tt // 10) * 10, 100), []).append(abs(yy - y))
                    pend.clear()
                    return orig2(y)
                self.get_angle = ga
        G.Paddle.__init__ = init
        try:
            play(oppf, spy, 30, seed, sides=sides, hook=hook2)
        finally:
            G.Paddle.__init__ = real_init
    ex = sum(1 for e in track_err if e < 1e-6) / len(track_err)
    print("In real games (my bot on the right, 4 opponents):")
    print("  tracked velocity exact on %.2f%% of frames, mean error %.4f, max %.3f px/frame" % (
        100 * ex, statistics.mean(track_err), max(track_err)))
    for k in sorted(pred_err):
        v = pred_err[k]
        print("  intercept error, %3d-%3d frames before contact: n=%-5d mean %.3f  p99 %.3f  max %.3f px" % (
            k, k + 10, len(v), statistics.mean(v), pct(v, .99), max(v)))


# ---------------------------------------------------------------- timing

def cmd_timing(a):
    bot = a.bot or "pong_ai.py"
    allt, cold = [], []
    for i, (opp, tgt) in enumerate((("v12", 40), ("s_aggr", 40), ("minimax", 40), ("chaser", 100),
                                    ("pred", 60), ("mirror", 40))):
        for side in (0, 1):
            me = build(bot)
            S = [Side(), Side()]
            if side == 0:
                play(me, build(opp), tgt, 300 + i, sides=S)
            else:
                play(build(opp), me, tgt, 400 + i, sides=S)
            t = S[side].times
            cold.append(t[0])
            allt += t
    us = [x / 1000 for x in allt]
    n = len(us)
    print("%s: %d calls" % (bot, n))
    print("  median %.1f  mean %.1f  p95 %.1f  p99 %.1f  p99.9 %.1f  p99.99 %.1f  max %.1f us" % (
        pct(us, .5), statistics.mean(us), pct(us, .95), pct(us, .99), pct(us, .999), pct(us, .9999), max(us)))
    print("  calls over 300 us: %d   over 200 us: %d   over 150 us: %d" % (
        sum(x > 300 for x in us), sum(x > 200 for x in us), sum(x > 150 for x in us)))
    print("  cold-start first calls: max %.1f us" % (max(cold) / 1000))
    # official thread-based timeout wrapper: how often does it fire, vs a do-nothing bot?
    if a.wrapper:
        for name, fn in (("do-nothing bot", lambda *x: None), (bot, None)):
            me = build(bot) if fn is None else fn
            S = [Side(), Side()]
            fired = [0]
            calls = [0]

            def wrapped(*x, me=me):
                calls[0] += 1
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    r = G.timeout(me, x, {}, 0.0003)
                if "TIMEOUT" in buf.getvalue():
                    fired[0] += 1
                return r
            play(build("chaser"), wrapped, 30, 7, sides=S)
            print("  official timeout wrapper, %-15s %d calls, %d timeouts" % (name, calls[0], fired[0]))


# ---------------------------------------------------------------- pool

def _job(args):
    me, cfg, opp, seed, target, game = args
    S1, S2 = [Side(), Side()], [Side(), Side()]
    x = play(build(me, cfg), build(opp), target, seed, game, sides=S1)
    y = play(build(opp), build(me, cfg), target, seed + 5000, game, sides=S2)
    a, b = S1[0], S2[1]
    st = dict(margin=((x[0] - x[1]) + (y[1] - y[0])) / 2,
              lost=a.miss_avoidable + a.miss_forced + b.miss_avoidable + b.miss_forced,
              avoid=a.miss_avoidable + b.miss_avoidable,
              hits=a.hits + b.hits, winners=a.winners + b.winners,
              won=a.points + b.points, errors=a.errors + b.errors,
              rally=statistics.mean(S1[2]["rally"] + S2[2]["rally"]),
              maxspd=max(S1[2]["maxspd"], S2[2]["maxspd"]),
              tmax=max(max(a.times), max(b.times)) / 1000)
    return (opp, seed), st


def _key(me, cfg, target, game):
    h = hashlib.sha1(open(os.path.join(HERE, me) if not os.path.isabs(me) else me, "rb").read())
    parts = [cfg, target, game]
    if os.environ.get("PONG_FIXED"):
        parts.append("fixed")
    h.update(json.dumps(parts, sort_keys=True).encode())
    return h.hexdigest()[:16]


def run_pool(me, cfg, pool, seeds, target=100, game=None, procs=10, quiet=False):
    """Results {(opp, seed): stats}, cached on disk by file contents + settings."""
    from multiprocessing import Pool
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    path = os.path.join(HERE, "results", "%s.json" % _key(me, cfg, target, game))
    cache = json.load(open(path)) if os.path.exists(path) else {}
    todo = [(me, cfg, o, s, target, game) for o in pool for s in seeds if "%s|%d" % (o, s) not in cache]
    if todo:
        with Pool(procs) as p:
            for n, (k, st) in enumerate(p.imap_unordered(_job, todo)):
                cache["%s|%d" % k] = st
                if n % 10 == 9:           # save as we go, so an interrupted run can resume
                    json.dump(cache, open(path + ".tmp", "w"))
                    os.replace(path + ".tmp", path)
        json.dump(cache, open(path + ".tmp", "w"))
        os.replace(path + ".tmp", path)
    return {(o, s): cache["%s|%d" % (o, s)] for o in pool for s in seeds}


def report(res, base=None, title=""):
    opps = list(dict.fromkeys(k[0] for k in res))
    print(title)
    print("  %-13s %7s %7s" % ("opponent", "margin", "vs base" if base else ""))
    for o in opps:
        v = [res[k]["margin"] for k in res if k[0] == o]
        line = "  %-13s %7.1f" % (o, statistics.mean(v))
        if base:
            d = [res[k]["margin"] - base[k]["margin"] for k in res if k[0] == o]
            line += " %+7.1f" % statistics.mean(d)
        print(line)
    allv = [r["margin"] for r in res.values()]
    lost = sum(r["lost"] for r in res.values())
    avoid = sum(r["avoid"] for r in res.values())
    hits = sum(r["hits"] for r in res.values())
    win = sum(r["winners"] for r in res.values())
    print("  overall margin per 100-pt game: %.2f" % statistics.mean(allv))
    print("  points lost on reachable balls: %d of %d lost (%.1f%%)" % (avoid, lost, 100 * avoid / max(lost, 1)))
    print("  winners (unreachable shots): %.1f%% of my hits;  avg rally %.1f hits;  max speed %.1f;  max call %.0f us;  errors %d" % (
        100 * win / max(hits, 1), statistics.mean(r["rally"] for r in res.values()),
        max(r["maxspd"] for r in res.values()), max(r["tmax"] for r in res.values()),
        sum(r["errors"] for r in res.values())))
    if base:
        d = [res[k]["margin"] - base[k]["margin"] for k in res]
        md = statistics.mean(d)
        if len(d) < 2:
            print("  DIFF vs base: %+.2f per 100-pt game (a single game pair: no std err)" % md)
            return md, None
        se = statistics.stdev(d) / math.sqrt(len(d))
        print("  DIFF vs base: %+.2f per 100-pt game (std err %.2f, %.1f sigma)" % (md, se, md / se if se else 0))
        return md, se
    return statistics.mean(allv), None


def pool_names(s):
    return opponents.POOLS[s] if s in opponents.POOLS else s.split(",")


def cmd_pool(a):
    cfg = json.loads(a.cfg)
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    pool = pool_names(a.pool)
    game = json.loads(a.game) if a.game else None
    res = run_pool(a.bot, cfg, pool, seeds, a.target, game, a.procs)
    base = run_pool(a.base, {}, pool, seeds, a.target, game, a.procs) if a.base else None
    report(res, base, "%s %s vs pool '%s' (%d seeds x 2 sides, to %d)" % (a.bot, a.cfg if cfg else "", a.pool, len(seeds), a.target))


# ---------------------------------------------------------------- match / rr / robust

def cmd_match(a):
    tot = [0, 0]
    agg = [Side(), Side()]
    rallies = []
    for s in range(a.n):
        for flip in (0, 1):
            S = [Side(), Side()]
            if not flip:
                sc = play(build(a.A), build(a.B), a.target, 900 + s, sides=S)
                mine, theirs = S[0], S[1]
            else:
                sc = play(build(a.B), build(a.A), a.target, 1900 + s, sides=S)
                sc = sc[::-1]
                mine, theirs = S[1], S[0]
            tot[0] += sc[0]
            tot[1] += sc[1]
            rallies += S[2]["rally"]
            for i, x in enumerate((mine, theirs)):
                for f in ("errors", "timeouts", "points", "hits", "winners", "miss_avoidable", "miss_forced"):
                    setattr(agg[i], f, getattr(agg[i], f) + getattr(x, f))
                agg[i].times += x.times
    print("%s vs %s: points %d - %d (%.1f%% of points), avg rally %.1f hits" % (
        a.A, a.B, tot[0], tot[1], 100 * tot[0] / sum(tot), statistics.mean(rallies)))
    for n, x in zip((a.A, a.B), agg):
        print("  %-14s winners %4d/%-5d  lost on reachable %3d  lost on unreachable %3d  max call %.0f us  errors %d" % (
            n, x.winners, x.hits, x.miss_avoidable, x.miss_forced, max(x.times) / 1000, x.errors))


def _rr_job(args):
    A, B, seed, target = args
    x = play(build(A), build(B), target, seed)
    y = play(build(B), build(A), target, seed + 5000)
    return A, B, x[0] + y[1], x[1] + y[0]


def cmd_rr(a):
    from multiprocessing import Pool
    bots = a.bots
    jobs = [(A, B, 3000 + s, a.target) for i, A in enumerate(bots) for B in bots[i + 1:] for s in range(a.n)]
    pts = {}
    with Pool(a.procs) as p:
        for A, B, pa, pb in p.imap_unordered(_rr_job, jobs):
            pts[(A, B)] = [x + y for x, y in zip(pts.get((A, B), [0, 0]), (pa, pb))]
    # Bradley-Terry on points (MM iterations), shown on an Elo scale
    s = {b: 1.0 for b in bots}
    for _ in range(500):
        new = {}
        for b in bots:
            w = sum(v[0] if A == b else v[1] for (A, B), v in pts.items() if b in (A, B))
            den = sum((v[0] + v[1]) / (s[A] + s[B]) for (A, B), v in pts.items() if b in (A, B))
            new[b] = w / den if den else s[b]
        g = math.exp(statistics.mean(math.log(x) for x in new.values()))
        s = {b: v / g for b, v in new.items()}
    elo = {b: 1500 + 400 * math.log10(s[b]) for b in bots}
    share = {}
    for b in bots:
        w = sum(v[0] if A == b else v[1] for (A, B), v in pts.items() if b in (A, B))
        t = sum(v[0] + v[1] for (A, B), v in pts.items() if b in (A, B))
        share[b] = 100 * w / t
    print("Leaderboard (%d seeds x 2 sides per pair, games to %d):" % (a.n, a.target))
    print("  %-4s %-14s %6s %8s" % ("rank", "bot", "elo", "points%"))
    for i, b in enumerate(sorted(bots, key=lambda b: -elo[b])):
        print("  %-4d %-14s %6.0f %7.1f%%" % (i + 1, b, elo[b], share[b]))


VARIANTS = {
    "default": {},
    "paddle_speed_2": {"paddle_speed": 2},
    "small_paddle": {"paddle_size": (10, 50)},
    "big_table": {"table_size": (600, 400)},
    "small_ball": {"ball_size": (10, 10)},
    "bounce_1.1": {"paddle_bounce": 1.1},
    "bounce_1.3": {"paddle_bounce": 1.3},
    "fast_serve": {"init_speed_mag": 4},
    "max_angle_60": {"max_angle": 60},
    "dust_0.05": {"dust_error": 0.05},
    "wall_bounce_0.9": {"wall_bounce": 0.9},
}


def _rob_job(args):
    bot, opp, var, seed, target = args
    g = VARIANTS[var]
    S1, S2 = [Side(), Side()], [Side(), Side()]
    x = play(build(bot), build(opp), target, seed, g, sides=S1)
    y = play(build(opp), build(bot), target, seed + 5000, g, sides=S2)
    return bot, opp, var, seed, (x[0] - x[1] + y[1] - y[0]) / 2, S1[0].errors + S2[1].errors, \
        max(max(S1[0].times), max(S2[1].times)) / 1000


def cmd_robust(a):
    from multiprocessing import Pool
    bots = a.bots or ["pong_ai.py"]
    opps = a.opps.split(",")
    jobs = [(b, o, v, 700 + s, a.target) for b in bots for o in opps for v in VARIANTS for s in range(a.n)]
    out = {}
    with Pool(a.procs) as p:
        for b, o, v, sd, m, e, t in p.imap_unordered(_rob_job, jobs):
            r = out.setdefault((b, o, v), [{}, 0, 0])
            r[0][sd] = m
            r[1] += e
            r[2] = max(r[2], t)
    for b in bots:
        print("%s: margin per %d-pt game (both sides, %d seeds)" % (b, a.target, a.n))
        print("  %-15s" % "variant" + "".join("%12s" % o for o in opps) + "        mean   errors  max call")
        for v in VARIANTS:
            row = [out[(b, o, v)] for o in opps]
            allm = [m for r in row for m in r[0].values()]
            print("  %-15s" % v + "".join("%12.1f" % statistics.mean(r[0].values()) for r in row) +
                  "%12.1f%9d %7.0f us" % (statistics.mean(allm), sum(r[1] for r in row), max(r[2] for r in row)))
    if len(bots) > 1:
        # paired: same opponent, variant and seed
        ref = bots[0]
        print("difference vs %s (same opponents and seeds; mean +- std err)" % ref)
        print("  %-15s" % "variant" + "".join("%24s" % b[-22:] for b in bots[1:]))
        for v in VARIANTS:
            line = "  %-15s" % v
            for b in bots[1:]:
                d = [out[(b, o, v)][0][sd] - out[(ref, o, v)][0][sd] for o in opps for sd in out[(ref, o, v)][0]]
                se = statistics.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else 0
                line += "%24s" % ("%+.1f +- %.1f" % (statistics.mean(d), se))
            print(line)


# ---------------------------------------------------------------- numpy

def cmd_numpy(a):
    """Cost of scoring N candidate shots: pure Python loop vs NumPy (if installed)."""
    from math import cos, sin, sqrt, floor
    LO, HI = 6.5, 273.5
    SPAN = HI - LO
    vx, vy, y, oc, gap = 5.3, 2.1, 140.0, 100.0, 375.0
    Ns = [1, 4, 8, 16, 32, 64, 128, 256, 512]

    def py(rels):
        best = -1e9
        for r, c, s in rels:
            a_ = -(c * vx - s * vy)
            b_ = s * vx + c * vy
            x = c * a_ + s * b_
            yy = c * b_ - s * a_
            x *= 1.2
            yy *= 1.2
            ot = gap / abs(x)
            u = y + yy * ot - LO
            k = floor(u / SPAN)
            u -= k * SPAN
            land = HI - u if k % 2 else LO + u
            m = abs(land - oc) - 42.5 - ot
            if m > best:
                best = m
        return best

    try:
        import numpy as np
    except ImportError:
        np = None
    print("%6s %14s %14s" % ("N", "pure Python us", "NumPy us" if np else "NumPy"))
    for N in Ns:
        rels = [(r, cos(r * 0.785), sin(r * 0.785)) for r in (i / max(N - 1, 1) - 0.5 for i in range(N))]
        reps = max(20, 20000 // N)
        t0 = time.perf_counter()
        for _ in range(reps):
            py(rels)
        tp = (time.perf_counter() - t0) / reps * 1e6
        if np:
            C = np.array([c for _, c, _ in rels])
            Sn = np.array([s for _, _, s in rels])

            def nv():
                a_ = -(C * vx - Sn * vy)
                b_ = Sn * vx + C * vy
                x = (C * a_ + Sn * b_) * 1.2
                yy = (C * b_ - Sn * a_) * 1.2
                ot = gap / np.abs(x)
                u = y + yy * ot - LO
                k = np.floor(u / SPAN)
                u = u - k * SPAN
                land = np.where(k % 2 == 1, HI - u, LO + u)
                return float((np.abs(land - oc) - 42.5 - ot).max())
            t0 = time.perf_counter()
            for _ in range(reps):
                nv()
            tn = "%14.1f" % ((time.perf_counter() - t0) / reps * 1e6)
        else:
            tn = "%14s" % "not installed"
        print("%6d %14.1f %s" % (N, tp, tn))


# ---------------------------------------------------------------- main

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fixed", action="store_true",
                    help="disable every bot's self-timing (always the full shot count), so results don't depend on CPU load")
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("validate")
    x = sp.add_parser("physics"); x.add_argument("bot", nargs="?"); x.add_argument("--n", type=int, default=3000)
    x = sp.add_parser("timing"); x.add_argument("bot", nargs="?"); x.add_argument("--wrapper", action="store_true")
    x = sp.add_parser("match"); x.add_argument("A"); x.add_argument("B")
    x.add_argument("n", nargs="?", type=int, default=4); x.add_argument("target", nargs="?", type=int, default=100)
    x = sp.add_parser("pool"); x.add_argument("bot")
    x.add_argument("--pool", default="strong"); x.add_argument("--seeds", type=int, default=24)
    x.add_argument("--seed0", type=int, default=1500); x.add_argument("--target", type=int, default=100)
    x.add_argument("--cfg", default="{}"); x.add_argument("--base"); x.add_argument("--procs", type=int, default=10)
    x.add_argument("--game", default="")
    x = sp.add_parser("rr"); x.add_argument("bots", nargs="+"); x.add_argument("--n", type=int, default=4)
    x.add_argument("--target", type=int, default=100); x.add_argument("--procs", type=int, default=10)
    x = sp.add_parser("robust"); x.add_argument("bots", nargs="*"); x.add_argument("--opps", default="chaser,pred,perfect,mirror")
    x.add_argument("--n", type=int, default=3); x.add_argument("--target", type=int, default=50)
    x.add_argument("--procs", type=int, default=10)
    sp.add_parser("numpy")
    a = ap.parse_args()
    if a.fixed:
        os.environ["PONG_FIXED"] = "1"   # read by opponents.load_file, inherited by worker processes
    globals()["cmd_" + a.cmd](a)
