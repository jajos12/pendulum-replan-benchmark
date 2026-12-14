"""Finite-horizon pendulum planning benchmark. Python 3.10+, standard library."""
import argparse
import csv
import itertools
import json
import math
import random
import statistics as stats
from pathlib import Path

ACTIONS = (-2., -1., 0., 1., 2.)
TAILS = tuple(itertools.product(ACTIONS, repeat=2))
NOMINAL = ("viscous", "dry")
METHODS = ("fixed", "hedge_replan", "anticipate_replan")
EPS = 1e-10


def step(state, torque, regime):
    theta, velocity = state
    if regime == "viscous":
        drag = .45 * velocity
    elif regime == "dry":
        drag = .80 * math.tanh(velocity / .2)
    elif regime == "mixed":
        drag = .27 * velocity + .50 * math.tanh(velocity / .35)
    else:
        raise ValueError(regime)
    v = max(-8., min(8., velocity + .12 *
                     (3. * math.sin(theta) + 1.5 * torque - drag)))
    return ((theta + .12 * v + math.pi) % (2 * math.pi) - math.pi, v)


def running(state, action):
    a, v = state
    return .12 * (a*a + .10*v*v + .015*action*action)


def terminal(state):
    a, v = state
    return a*a + .15*v*v


def tail_cost(state, tail, regime):
    cost = 0.
    for action in tail:
        cost += running(state, action)
        state = step(state, action, regime)
    return cost + terminal(state)


def observe(state, bin_width):
    # Same post-action velocity measurement for both replanning methods.
    return math.floor(state[1] / bin_width + .5)


def choose_tail(tables, model_ids):
    return min(range(len(TAILS)),
               key=lambda j: (max(tables[m][j] for m in model_ids), j))


def plan(state, bin_width):
    candidates = []
    for action in ACTIONS:
        xs = [step(state, action, m) for m in NOMINAL]
        tables = [[tail_cost(x, tail, m) for tail in TAILS]
                  for x, m in zip(xs, NOMINAL)]
        by_obs = {}
        for i, x in enumerate(xs):
            by_obs.setdefault(observe(x, bin_width), []).append(i)
        fallback = choose_tail(tables, (0, 1))
        tails = {obs: choose_tail(tables, ids) for obs, ids in by_obs.items()}
        fixed_cost = running(state, action) + max(t[fallback] for t in tables)
        adaptive_cost = running(state, action) + max(
            tables[i][tails[observe(x, bin_width)]] for i, x in enumerate(xs))
        candidates.append((action, fallback, tails, fixed_cost, adaptive_cost))
    fixed = min(candidates, key=lambda c: (c[3], c[0]))
    adaptive = min(candidates, key=lambda c: (c[4], c[0]))
    return fixed, adaptive


def score(state, candidate, regime, width, replan):
    action, fallback, tails, *_ = candidate
    x = step(state, action, regime)
    obs = observe(x, width)
    j = tails.get(obs, fallback) if replan else fallback
    return (running(state, action) + tail_cost(x, TAILS[j], regime),
            replan and obs not in tails)


def oracle(state, regime):
    return min(running(state, a) + tail_cost(step(state, a, regime), t, regime)
               for a in ACTIONS for t in TAILS)


def run(seeds, n, widths):
    for seed in seeds:
        rng = random.Random(seed)
        for index in range(n):
            x = (rng.uniform(-math.pi, math.pi), rng.uniform(-4., 4.))
            truths = (*NOMINAL, "mixed")
            best = {truth: oracle(x, truth) for truth in truths}
            for width in widths:
                f, p = plan(x, width)
                for regime in truths:
                    for name, candidate, replan in zip(
                        METHODS, (f, f, p), (False, True, True)):
                        cost, fallback = score(x, candidate, regime, width, replan)
                        regret = cost - best[regime]
                        if regret < -EPS:
                            raise RuntimeError("Regret below enumerated oracle")
                        yield dict(seed=seed, state=index, theta=x[0], velocity=x[1],
                                   width=width, true_regime=regime, method=name,
                                   cost=cost, regret=max(0., regret),
                                   first_torque=candidate[0], unseen_bin=int(fallback))


def summarize(rows):
    groups = {}
    for r in rows:
        k = (r["seed"], r["state"], r["width"], r["true_regime"])
        groups.setdefault(k, {})[r["method"]] = r
    buckets = {}
    for (s, i, w, truth), rs in groups.items():
        condition = "heldout_mixed" if truth == "mixed" else "in_support"
        bucket = buckets.setdefault((w, condition), {})
        # Pair conditions within a start; the two nominal regimes are NOT iid draws.
        bucket.setdefault((s, i), []).append(rs)
    output = []
    for (width, condition), starts in sorted(buckets.items()):
        # In-support estimand: realized worst regime per method per start.
        worst = [{m: max(r[m]["cost"] for r in scenarios) for m in METHODS}
                 for scenarios in starts.values()]
        ds = [r["hedge_replan"] - r["anticipate_replan"] for r in worst]
        by_seed = {}
        for (s, _), d in zip(starts, ds):
            by_seed.setdefault(s, []).append(d)
        flattened = [r for group in starts.values() for r in group]
        output.append(dict(width=width, condition=condition, starts=len(worst),
            mean_cost={m: stats.fmean(x[m] for x in worst) for m in METHODS},
            primary_delta=stats.fmean(ds),
            paired_wins=sum(d > EPS for d in ds),
            paired_losses=sum(d < -EPS for d in ds),
            paired_ties=sum(abs(d) <= EPS for d in ds),
            wins_vs_fixed=sum(r["fixed"] - r["anticipate_replan"] > EPS for r in worst),
            seed_mean_deltas={str(s): stats.fmean(v) for s,v in by_seed.items()},
            scenario_mean_regret={m: stats.fmean(r[m]["regret"] for r in flattened)
                                  for m in METHODS},
            unseen_bin_fraction={m: stats.fmean(r[m]["unseen_bin"] for r in flattened)
                                 for m in METHODS[1:]}))
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=("dev", "eval"), default="eval")
    ap.add_argument("--starts-per-seed", type=int, default=None)
    ap.add_argument("--output", type=Path, default=Path("results"))
    args = ap.parse_args()
    seeds = (7,) if args.split == "dev" else (101, 211, 307, 401)
    n = (24 if args.split == "dev" else 256) if args.starts_per_seed is None else args.starts_per_seed
    if n <= 0:
        ap.error("--starts-per-seed must be positive")
    widths = (.05, .25, 1.)
    rows = list(run(seeds, n, widths))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result = dict(split=args.split, seeds=seeds, starts_per_seed=n,
                  horizon=3, actions=ACTIONS, summaries=summarize(rows))
    out = json.dumps(result, indent=2) + "\n"
    (args.output / "summary.json").write_text(out)
    print(out, end="")


if __name__ == "__main__":
    main()
