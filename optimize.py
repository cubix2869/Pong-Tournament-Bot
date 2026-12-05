"""Offline evolutionary tuning of pong_ai.py's constants.

(mu + lambda) evolution: keep the best few settings, mutate them, and re-score
everyone on FRESH seeds each generation so lucky scores don't survive. Tuning
uses the training pool only; the winner is then checked against the held-out
pool (bots it never trained on) with a paired test before you should trust it.

  python3 optimize.py                       # tune pong_ai.py, 6 generations
  python3 optimize.py --bot cand/x.py --gens 8 --pop 16
  python3 optimize.py --space '{"_VXW": [0, 6], "_SAFE": [1, 6]}'
  python3 optimize.py --fixed ...          # recommended: no self-timing, results don't depend on CPU load

The best constants are printed and saved to results/optimize_*.json. Copy them
into pong_ai.py by hand (the submission stays a plain single file).
"""
import os, sys, json, time, random, argparse, statistics, math
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchmark as B

SPACE = {               # name: [low, high]
    "_EDGE": [0.47, 0.53],
    "_SAFE": [1.0, 8.0],
    "_PAD": [5.0, 30.0],
    "_TRAVEL": [0.0, 0.06],
    "_VXW": [-3.0, 8.0],
    "_CAP": [20.0, 100.0],
}


def job(args):
    idx, bot, cfg, opp, seed, target = args
    a = B.play(B.build(bot, cfg), B.build(opp), target, seed)
    b = B.play(B.build(opp), B.build(bot, cfg), target, seed + 1000)
    return idx, ((a[0] - a[1]) + (b[1] - b[0])) / 2 * 100 / target


def mutate(p, rng, scale, space):
    q = dict(p)
    for k, (lo, hi) in space.items():
        if rng.random() < 0.6:
            q[k] = min(hi, max(lo, q[k] + rng.gauss(0, scale * (hi - lo))))
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bot", default="pong_ai.py")
    ap.add_argument("--gens", type=int, default=6)
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--target", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=3, help="seeds per opponent per generation")
    ap.add_argument("--train", default="strong")
    ap.add_argument("--test", default="heldout")
    ap.add_argument("--test-seeds", type=int, default=12)
    ap.add_argument("--space", default="")
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--rng", type=int, default=7)
    ap.add_argument("--fixed", action="store_true",
                    help="turn off every bot's self-timing (deterministic games, see benchmark.py)")
    a = ap.parse_args()
    if a.fixed:
        os.environ["PONG_FIXED"] = "1"     # inherited by the worker processes
    space = json.loads(a.space) if a.space else SPACE
    train = B.pool_names(a.train)
    rng = random.Random(a.rng)
    m = B.build(a.bot).module
    start = {k: getattr(m, k) for k in space}
    pop = [start] + [mutate(start, rng, 0.25, space) for _ in range(a.pop - 1)]
    elite = [start]
    hist = []
    with Pool(a.procs) as pool:
        for g in range(a.gens):
            t0 = time.time()
            jobs = [(i, a.bot, c, o, 7000 + g * 100 + s, a.target)
                    for i, c in enumerate(pop) for o in train for s in range(a.seeds)]
            tot = [0.0] * len(pop)
            for i, v in pool.imap_unordered(job, jobs):
                tot[i] += v
            sc = [t / (len(train) * a.seeds) for t in tot]
            ranked = sorted(range(len(pop)), key=lambda i: -sc[i])
            elite = [pop[i] for i in ranked[:a.keep]]
            base = sc[pop.index(start)] if start in pop else None
            hist.append({"gen": g, "best": sc[ranked[0]], "start": base, "params": elite[0]})
            print("gen %d (%.0fs)  best %.2f  start %s  per 100 pts" % (
                g, time.time() - t0, sc[ranked[0]], "%.2f" % base if base is not None else "-"), flush=True)
            print("   best:", json.dumps({k: round(v, 4) for k, v in elite[0].items()}), flush=True)
            scale = 0.2 * (1 - g / a.gens) + 0.05
            pop = elite + [start] + [mutate(rng.choice(elite), rng, scale, space)
                                     for _ in range(a.pop - a.keep - 1)]
    best = elite[0]
    print("\nheld-out check (%s, %d seeds x 2 sides, to 100):" % (a.test, a.test_seeds))
    seeds = list(range(9100, 9100 + a.test_seeds))
    test = B.pool_names(a.test)
    r1 = B.run_pool(a.bot, best, test, seeds, 100, None, a.procs)
    r0 = B.run_pool(a.bot, {}, test, seeds, 100, None, a.procs)
    md, se = B.report(r1, r0, "best vs start on held-out pool")
    verdict = "better" if se and md > 2 * se else ("worse" if se and md < -2 * se else "no clear difference")
    print("verdict:", verdict)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out = os.path.join(HERE, "results", "optimize_%d.json" % int(time.time()))
    json.dump({"start": start, "best": best, "history": hist, "heldout_diff": md,
               "heldout_se": se, "verdict": verdict}, open(out, "w"), indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
