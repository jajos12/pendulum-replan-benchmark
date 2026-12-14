"""Exact discrete-observation planning; see SCALE_PROTOCOL.md."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

A = np.array([-2., 0., 2.])
REGIMES = ("viscous", "dry", "mixed", "strong_mixed")
HORIZONS = (3, 5, 7)
WIDTHS = (.10, .40)
NOISES = (0., .30)
SEEDS = (101, 211, 307, 401, 503, 601, 701, 809)
PRIMARY = (5, .40, .30)
EPS = 1e-10


def transition(theta, v, torque):
    d = np.stack((.45*v[0], .80*np.tanh(v[1]/.2),
                  .27*v[2]+.50*np.tanh(v[2]/.35),
                  .60*v[3]+1.25*np.tanh(v[3]/.35)))
    v = np.clip(v + .12*(3*np.sin(theta) + 1.5*torque - d), -8, 8)
    return (theta + .12*v + np.pi) % (2*np.pi) - np.pi, v


def tables(start):
    q = np.full((4, 1), start[0])
    v = np.full((4, 1), start[1])
    cost = np.zeros((4, 1))
    one_step = None
    for h in range(1, max(HORIZONS)+1):
        q0, v0 = np.repeat(q, 3, axis=1), np.repeat(v, 3, axis=1)
        a = np.tile(A, q.shape[1])
        cost = np.repeat(cost, 3, axis=1) + .12*(q0*q0+.10*v0*v0+.015*a*a)
        q, v = transition(q0, v0, a)
        if h == 1:
            one_step = v.copy()
        if h in HORIZONS:
            yield h, (cost + q*q + .15*v*v).reshape(4, 3, -1), one_step


def noise_weights(level):
    return ((0, 1.),) if not level else ((-1, level/2), (0, 1-level), (1, level/2))


def choose(cost, bins, level):
    """Returns fixed and anticipatory first-action indices and costs (4 truths x 3 policies)."""
    nw = noise_weights(level)
    nom = cost[:2]
    j0, k0 = np.unravel_index(np.argmin(nom.mean(axis=0)), nom.shape[1:])
    options = []
    for j in range(len(A)):
        prior = int(np.argmin(nom[:, j].mean(axis=0)))
        likelihood = {}
        for m in (0, 1):
            for d, p in nw:
                likelihood.setdefault(int(bins[m, j]+d), np.zeros(2))[m] += p
        tails = {k: int(np.argmin(w[0]*nom[0, j] + w[1]*nom[1, j]))
                 for k, w in likelihood.items()}
        result = np.zeros(4)
        missed = np.zeros(4)
        for m in range(4):
            for d, p in nw:
                k = int(bins[m,j]+d)
                result[m] += p*cost[m,j,tails.get(k, prior)]
                missed[m] += p*(k not in tails)
        options.append((result, missed))
    j2 = min(range(len(A)), key=lambda j: (float(options[j][0][:2].mean()), j))
    values = np.stack((cost[:,j0,k0], options[j0][0], options[j2][0]), axis=1)
    unseen = np.stack((options[j0][1], options[j2][1]), axis=1)
    if (values[:2, 2] - values[:2, 1]).mean() > EPS:
        raise AssertionError("Anticipatory policy worsened nominal expectation")
    return int(j0), j2, values, unseen


def interval(values, n, replicates=1000):
    rng = np.random.default_rng(20261214)
    arrays = np.asarray(values).reshape(-1, n)
    sums = np.zeros(replicates)
    for block in arrays:
        sums += block[rng.integers(0,n,(replicates,n))].mean(axis=1)
    return np.quantile(sums / len(arrays), [.025, .975]).tolist()


def run(seeds, n, out):
    out.mkdir(parents=True, exist_ok=True)
    groups = {}
    keys = None
    with (out/"primary_pairs.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["seed","index","theta","velocity","regime","fixed",
                         "ordinary","anticipatory","oracle","ordinary_unseen",
                         "anticipatory_unseen","ordinary_first","anticipatory_first"])
        for seed in seeds:
            rng = np.random.default_rng(seed)
            starts = rng.uniform([-math.pi,-4],[math.pi,4],(n,2))
            for i, start in enumerate(starts):
                for h, cost, v in tables(start):
                    oracle = cost.min(axis=(1,2))
                    for width in WIDTHS:
                        bins = np.floor(v/width+.5).astype(int)
                        for level in NOISES:
                            cfg = (h,width,level)
                            j0,j2,vs,us = choose(cost,bins,level)
                            if cfg == PRIMARY:
                                for m in range(4):
                                    writer.writerow([seed,i,*start,REGIMES[m],*vs[m],oracle[m],
                                                     *us[m],A[j0],A[j2]])
                            for label, subset in (("nominal",slice(0,2)),
                                                  ("mixed",slice(2,3)),
                                                  ("strong_mixed",slice(3,4))):
                                x = vs[subset].mean(axis=0)
                                r = x-oracle[subset].mean()
                                u = us[subset].mean(axis=0)
                                groups.setdefault((*cfg,label),[]).append([*x,*r,*u,j0!=j2])
    result = []
    for (h,w,p,label), values in sorted(groups.items()):
        x = np.array(values)
        d = x[:,1]-x[:,2]
        if len(x) != len(seeds)*n or not np.all(np.isfinite(x)) or (x[:,3:6] < -EPS).any():
            raise AssertionError("invalid outcome or denominator")
        result.append(dict(horizon=h,width=w,noise=p,truth=label,starts=len(d),
                           fixed=float(x[:,0].mean()),ordinary=float(x[:,1].mean()),
                           anticipatory=float(x[:,2].mean()),delta=float(d.mean()),
                           ci95=interval(d,n) if (h,w,p)==PRIMARY else None,
                           wins=int((d>EPS).sum()),losses=int((d<-EPS).sum()),
                           ties=int((abs(d)<=EPS).sum()),material_wins=int((d>.001).sum()),
                           material_losses=int((d<-.001).sum()),
                           wins_vs_fixed=int((x[:,0]-x[:,2]>EPS).sum()),
                           oracle_regret=x[:,3:6].mean(axis=0).tolist(),
                           unseen=x[:,6:8].mean(axis=0).tolist(),
                           action_flips=int(x[:,8].sum())))
    summary = dict(seeds=seeds,starts_per_seed=n,
                   paired_truth_settings=len(seeds)*n*len(HORIZONS)*len(WIDTHS)*len(NOISES)*4,
                   primary=PRIMARY,cells=result)
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    with (out/"cells.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--output",type=Path,default=Path("scaled-rerun"))
    args=parser.parse_args()
    result=run((7,) if args.smoke else SEEDS, 8 if args.smoke else 512, args.output)
    print(json.dumps({k:v for k,v in result.items() if k!="cells"}))
    for row in result["cells"]:
        if tuple(row[k] for k in ("horizon","width","noise")) == PRIMARY:
            print(json.dumps(row))


if __name__ == "__main__":
    main()
