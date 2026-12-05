"""Opponent pool for testing pong_ai.py.

Every bot uses the same interface as chaser_ai.pong_ai. make(name) returns a
NEW independent instance with its own memory, so mirror matches (a bot vs a
copy of itself) and parallel jobs never share state.

Pools:
  weak     simple / exploitable bots (incl. the official chaser)
  strong   earlier versions of my bot and tuned variants (used for tuning)
  heldout  independently written bots, never used for tuning (overfit check)
"""
import os, math, random, itertools, importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
_count = itertools.count()


def load_file(path):
    """Load a .py file as a brand-new module (fresh globals = fresh bot state)."""
    spec = importlib.util.spec_from_file_location("_bot%d" % next(_count), path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    if os.environ.get("PONG_FIXED") and hasattr(m, "_BUDGET"):
        m._BUDGET = 1e9      # fixed mode: no time cut-off, always the full shot count per frame
    if os.environ.get("PONG_STRICT") and hasattr(m, "_move"):
        m.pong_ai = m._move   # strict mode: exceptions surface as errors instead of the fallback
    return m


# ---------------------------------------------------------------- physics
# Written straight from PongAIvsAI.py (independent of pong_ai.py's code).

def fold(y, vy, lo, hi):
    """Unfold wall reflections between the planes lo/hi. Returns (y, vy at arrival)."""
    span = hi - lo
    u = (y - lo) % (2 * span)
    if u > span:
        return hi - (u - span), -vy
    return lo + u, vy


def engine_bounce(vx, vy, rel, facing, max_angle=45.0, mult=1.2):
    """Paddle bounce exactly as Ball.move does it."""
    rel = max(-0.5, min(0.5, rel))
    th = (1 - 2 * facing) * rel * max_angle * math.pi / 180
    c, s = math.cos(th), math.sin(th)
    a = -(c * vx - s * vy)
    b = s * vx + c * vy
    w0 = math.cos(-th) * a - math.sin(-th) * b
    w1 = math.cos(-th) * b + math.sin(-th) * a
    if w0 * (2 * facing - 1) < 1:
        r = max(w0 * w0 + w1 * w1 - 1, 0.0)
        w1 = math.copysign(math.sqrt(r), w1) if w1 else 0.0
        w0 = 2 * facing - 1
    return w0 * mult, w1 * mult


class _Track:
    """Velocity you can trust: only when two frames in a row moved the same."""

    def __init__(self):
        self.last = None
        self.d = None

    def update(self, bx, by):
        if self.last is None:
            self.last = (bx, by)
            return None
        dx, dy = bx - self.last[0], by - self.last[1]
        self.last = (bx, by)
        if abs(dx) > 30:                       # new serve
            self.d = None
            return None
        ok = self.d is not None and abs(dx - self.d[0]) < 1e-9 and abs(dy - self.d[1]) < 1e-9
        self.d = (dx, dy)
        return (dx, dy) if ok else None


class ExactBot:
    """Exact prediction + an aiming policy (choose) + a recovery policy."""

    def __init__(self, seed=0):
        self.t = _Track()
        self.goal = None
        self.key = None
        self.rel = 0.0
        self.rec = None
        self.rng = random.Random(seed)

    # ---- policies (override) ----
    def choose(self, g):
        return 0.0

    def recover(self, g):
        return g["H"] / 2 if self.rec is None else self.rec

    # ---- shared helpers ----
    def outgoing(self, g, rel):
        """Where a hit at offset rel lands on the other side, and when."""
        ox, oy = engine_bounce(g["vx"], g["avy"], rel, g["facing"])
        ot = g["gap"] / abs(ox)
        land, lvy = fold(g["y"] + oy * ot, oy, g["lo"], g["hi"])
        return ox, oy, ot, land, lvy

    def __call__(self, p, o, b, ts):
        W, H = ts
        pw, ph = p.size
        bw, bh = b.size
        left = p.pos[0] < W / 2
        bx = b.pos[0] + bw / 2
        by = b.pos[1] + bh / 2
        pc = p.pos[1] + ph / 2
        oc = o.pos[1] + o.size[1] / 2
        lo, hi = bh / 2 - 1, H - bh / 2 + 1
        tx = p.pos[0] + pw + bw / 2 if left else p.pos[0] - bw / 2
        otx = o.pos[0] + o.size[0] + bw / 2 if not left else o.pos[0] - bw / 2
        v = self.t.update(bx, by)
        if v is not None and v[0] != 0:
            vx, vy = v
            if (vx < 0) == left:               # coming to me
                t = (tx - bx) / vx
                y, avy = fold(by + vy * t, vy, lo, hi)
                g = dict(W=W, H=H, ph=ph, pc=pc, oc=oc, y=y, vx=vx, avy=avy, t=t,
                         facing=1 if left else 0, gap=abs(otx - tx), lo=lo, hi=hi,
                         catch=ph / 2 + bh / 2, left=left)
                key = (round(vx, 6), round(avy, 6))
                if key != self.key:
                    self.key = key
                    self.rel = self.choose(g)
                goal = y - self.rel * ph
                if abs(goal - pc) > t + 0.5:   # can't get there: just block it
                    goal = max(y - g["catch"] + 3, min(y + g["catch"] - 3, pc))
                self.goal = goal
            else:
                self.key = None
                g = dict(W=W, H=H, ph=ph, pc=pc, oc=oc, left=left)
                self.goal = self.recover(g)
        goal = H / 2 if self.goal is None else self.goal
        goal = max(ph / 2, min(H - ph / 2, goal))
        if goal < pc - 0.5:
            return "up"
        if goal > pc + 0.5:
            return "down"
        return None


class PerfectDefender(ExactBot):
    """Exact intercepts, always hits dead centre, waits in the middle."""


class AngleBot(ExactBot):
    """Always uses a paddle edge (max angle), the side that lands farther from the opponent."""

    def choose(self, g):
        return max((0.5, -0.5), key=lambda r: abs(self.outgoing(g, r)[3] - g["oc"]))


class Conservative(ExactBot):
    """Small offsets only (safe), aimed away from the opponent."""

    def choose(self, g):
        return max((0.2, -0.2, 0.0), key=lambda r: abs(self.outgoing(g, r)[3] - g["oc"]))


class RandomShot(ExactBot):
    """Exact intercepts, random contact offset every rally (unpredictable)."""

    def choose(self, g):
        return self.rng.uniform(-0.5, 0.5)


RELS = [i / 20 - 0.5 for i in range(21)]


class Greedy(ExactBot):
    """Opponent-aware: picks the shot the opponent is farthest from reaching (no safety)."""

    def choose(self, g):
        best, br = -1e9, 0.0
        for r in RELS:
            ox, oy, ot, land, lvy = self.outgoing(g, r)
            m = abs(land - g["oc"]) - g["catch"] - ot
            if m > best:
                best, br = m, r
        return br


class MinimaxLite(ExactBot):
    """2-ply search written from scratch: my shot -> every opponent reply -> my lateness.
    Waits at the minimax cover point instead of the centre."""

    def choose(self, g):
        best, br, brec = -1e18, 0.0, None
        for r in RELS:
            ox, oy, ot, land, lvy = self.outgoing(g, r)
            margin = abs(land - g["oc"]) - g["catch"] - ot
            c = g["y"] - r * g["ph"]
            reps = []
            for q in (i / 8 - 0.5 for i in range(9)):
                oc_need = land - q * g["ph"]
                if abs(oc_need - g["oc"]) > ot or not (g["ph"] / 2 <= oc_need <= g["H"] - g["ph"] / 2):
                    continue
                rx, ry = engine_bounce(ox, lvy, q, 1 - g["facing"])
                t2 = g["gap"] / abs(rx)
                y2 = fold(land + ry * t2, ry, g["lo"], g["hi"])[0]
                reps.append((y2, t2))
            if margin > 0:
                sc = 1000 + min(margin, 60)
                rec = None
            elif reps:
                a = max(y2 - t2 for y2, t2 in reps)
                b = min(y2 + t2 for y2, t2 in reps)
                rec = max(c - ot, min(c + ot, (a + b) / 2))
                worst = max(abs(y2 - rec) - g["catch"] - t2 for y2, t2 in reps)
                sc = margin - 2.0 * max(0.0, worst + 10)
            else:
                sc, rec = margin, None
            if sc > best:
                best, br, brec = sc, r, rec
        self.rec = brec
        return br


class RandomBot:
    """Random moves (keeps a direction for a few frames)."""

    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        self.mv = None
        self.n = 0

    def __call__(self, p, o, b, ts):
        if self.n <= 0:
            self.mv = self.rng.choice(("up", "down", None))
            self.n = self.rng.randint(5, 40)
        self.n -= 1
        return self.mv


# ---------------------------------------------------------------- registry

def _ver(name):
    return lambda: load_file(os.path.join(HERE, "versions", name + ".py")).pong_ai


def _simple(fn):
    return lambda: getattr(load_file(os.path.join(HERE, "simple_bots.py")), fn)


BOTS = {
    # weak
    "chaser": lambda: load_file(os.path.join(HERE, "chaser_ai.py")).pong_ai,
    "random": lambda: RandomBot(1),
    "pred": _simple("predictor"),
    "late": _simple("late_predictor"),
    "corner": _simple("corner_predictor"),
    "fixed": _simple("fixed_offset"),
    "deadzone": _simple("deadzone_chaser"),
    "h_lag": _ver("h_lag"),
    "h_center": _ver("h_center"),
    # strong (earlier versions + tuned variants; used for tuning)
    "v3": _ver("v3_ai"), "v5": _ver("v5_ai"), "v6slow": _ver("v6slow_ai"),
    "v7": _ver("v7_ai"), "v8": _ver("v8_ai"), "v9": _ver("v9_ai"),
    "v10": _ver("v10_ai"), "v12": _ver("v10t_ai"),
    "s_aggr": _ver("s_aggr"), "s_safe": _ver("s_safe"), "s_flat": _ver("s_flat"),
    "mirror": lambda: load_file(os.path.join(HERE, "baseline_v14.py")).pong_ai,
    # held-out (independent code, never tuned against)
    "perfect": lambda: PerfectDefender(),
    "angle": lambda: AngleBot(),
    "conservative": lambda: Conservative(),
    "randshot": lambda: RandomShot(3),
    "greedy": lambda: Greedy(),
    "minimax": lambda: MinimaxLite(),
}

POOLS = {
    "weak": ["chaser", "random", "pred", "late", "corner", "fixed", "deadzone", "h_lag", "h_center"],
    "strong": ["v3", "v5", "v6slow", "v7", "v8", "v9", "v10", "v12", "s_aggr", "s_safe", "s_flat", "mirror"],
    "heldout": ["perfect", "angle", "conservative", "randshot", "greedy", "minimax", "pred"],
}


def make(name):
    """New independent instance of a pool bot, or of any .py file path."""
    if name.endswith(".py"):
        return load_file(name if os.path.isabs(name) else os.path.join(HERE, name)).pong_ai
    return BOTS[name]()
