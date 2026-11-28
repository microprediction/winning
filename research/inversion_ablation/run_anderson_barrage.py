"""Barrage for Anderson acceleration of the diagonal inversion, on the
fields and targets of run_sign_rule_barrage.py (same seeds).

  anderson   the shipped diagonal step with multiplier 1 (start,
             preconditioner, residual-proportional clip and recentring
             unchanged), extrapolated from the last MEMORY steps: with
             f_k the step proposed at iterate x_k, the next iterate is
             x_k + f_k - (dX + dF) g, where dX and dF hold the
             differences of the stored iterates and steps and g is the
             least-squares solution of dF g = f_k. MEMORY is 5, or
             n - 1 if that is smaller (the centred abilities have n - 1
             free coordinates). An extrapolated step larger than 2 in
             any coordinate, the bound of the shipped clip, is scaled
             back to 2.

Stages (argument 1):
  small   the fields of run_sign_rule_barrage.py small, first SEEDS
          replicates. Only anderson is run; the shipped and sign-rule
          sweep counts are read from sign_rule_small.csv.
  large   n = 50 to 10,000 (100,000 for the independent class; rank-two
          factor to 1,000), three replicates. shipped, sign and
          anderson are all run.

    RAYON_NUM_THREADS=1 nice -n 15 python run_anderson_barrage.py small [SEEDS] [WORKERS]

RAYON_NUM_THREADS bounds the compiled kernel, which otherwise uses
every core in each worker.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv
import multiprocessing as mp
import sys
import time
import warnings

import numpy as np

STAGE = sys.argv[1] if len(sys.argv) > 1 else "small"
SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else (3 if STAGE == "large" else 10)
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 4
_argv = sys.argv
sys.argv = ["x", STAGE, str(SEEDS), "1"]
import run_sign_rule_barrage as B          # noqa: E402
sys.argv = _argv
from winning.factor.races import race_probabilities          # noqa: E402
from winning.factor.structures import (dispatch_probabilities,   # noqa: E402
                                       structure_variances)

TOL, CAP, MEMORY = 1e-8, 300, 5
CLASSES, SCALES = B.CLASSES, B.SCALES
if STAGE == "large":
    B.SIZES = (50, 100, 200, 1000, 10000, 100000)
RULES = ("shipped", "sign", "anderson") if STAGE == "large" else ("anderson",)


def anderson(target, kw, cap=CAP):
    n = len(target)
    structured = "structure" in kw
    logt = np.log(target)
    mu = -(logt - logt.mean()) / 2.0
    if structured:
        totvar = structure_variances(kw["structure"])
    xs, fs, err = [], [], np.inf
    mem = min(MEMORY, max(1, n - 1))
    for it in range(cap):
        if structured:
            phat = dispatch_probabilities(mu, kw["structure"])
        else:
            phat, sl = race_probabilities(mu, return_slopes=True, **kw)
        resid = np.log(np.maximum(phat, 1e-300)) - logt
        err = float(np.abs(resid).max())
        if err < TOL:
            return mu, it + 1, err
        if structured:
            phat, sl = race_probabilities(mu, D=totvar, return_slopes=True)
        dlogp = np.minimum(sl / np.maximum(phat, 1e-300), -1e-6)
        lim = np.minimum(2.0, 10.0 * np.abs(resid))
        f = -np.clip(resid / dlogp, -lim, lim)
        xs.append(mu.copy())
        fs.append(f)
        xs, fs = xs[-(mem + 1):], fs[-(mem + 1):]
        step = f
        if len(fs) > 1:
            dF = np.stack([fs[i + 1] - fs[i] for i in range(len(fs) - 1)], axis=1)
            dX = np.stack([xs[i + 1] - xs[i] for i in range(len(xs) - 1)], axis=1)
            g = np.linalg.lstsq(dF, f, rcond=1e-10)[0]
            step = f - (dX + dF) @ g
            big = float(np.abs(step).max())
            if big > 2.0:                       # the clip's own bound
                step = step * (2.0 / big)
        mu = mu + step
        mu -= mu.mean()
    return mu, cap + 1, err


def skip(g, n, j):
    if STAGE != "large":
        return False
    if n == 100000 and g != 0:
        return True
    return g == 2 and n > 1000


def work(task):
    g, n, j, k, r = task
    warnings.simplefilter("ignore")
    out = []
    mu, free, kw = B.field(g, n, j, k, r)
    p = B.price(mu, kw)
    for kind in B.TARGETS:
        target = p if kind == "round trip" else free[kind]
        target = target / target.sum()
        row = dict(cls=CLASSES[g], n=n, scale=SCALES[j], spread=B.SPREADS[k],
                   rep=r, target=kind, min_target=float(target.min()))
        if not np.all(target > 0):
            continue
        for rule in RULES:
            t0 = time.time()
            if rule == "anderson":
                m, its, err = anderson(target, kw)
            else:
                m, its, err = B.solve(target, kw, rule)
            row[f"{rule}_sweeps"] = its
            row[f"{rule}_resid"] = err
            row[f"{rule}_seconds"] = round(time.time() - t0, 3)
            row[f"{rule}_mu_err"] = (float(np.abs(m - mu).max())
                                     if kind == "round trip" else "")
        out.append(row)
    return out


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    prior = {}
    if STAGE == "small":
        for x in csv.DictReader(open(os.path.join(here, "sign_rule_small.csv"))):
            if not x["error"]:
                prior[(x["cls"], int(x["n"]), float(x["scale"]), float(x["spread"]),
                       int(x["rep"]), x["target"])] = (int(x["shipped_sweeps"]),
                                                       int(x["sign_sweeps"]))
    fields = ["cls", "n", "scale", "spread", "rep", "target", "min_target"] + [
        f"{r}_{c}" for r in ("shipped", "sign", "anderson")
        for c in ("sweeps", "resid", "seconds", "mu_err")]
    f = open(os.path.join(here, f"anderson_{STAGE}.csv"), "w", newline="")
    w = csv.DictWriter(f, fieldnames=fields, restval="")
    w.writeheader()
    print(f"stage {STAGE}: {SEEDS} replicates, spreads {B.SPREADS}, targets "
          f"{B.TARGETS}, memory {MEMORY}, {CAP} sweeps allowed, {WORKERS} workers")
    print("cells: runs above the shipped cap / above 300 sweeps / median sweeps / largest")
    print(f"{'class':14s} {'n':>6s} {'scale':>5s} {'runs':>5s} | "
          f"{'shipped':>16s} | {'sign':>16s} | {'anderson':>16s} | "
          f"worst resid  worst |mu err|  seconds")
    bad, tot = [], dict(runs=0, shipped=0, sign=0, anderson=0)
    with mp.Pool(WORKERS) as pool:
        for g, name in enumerate(CLASSES):
            cap0 = 60 if g < 3 else 120
            for n in B.SIZES:
                for j, scale in enumerate(SCALES):
                    if (name == "independent" and j > 0) or skip(g, n, j):
                        continue
                    t0 = time.time()
                    tasks = [(g, n, j, k, r) for k in range(len(B.SPREADS))
                             for r in range(SEEDS)]
                    rows = [x for res in pool.imap(work, tasks) for x in res]
                    for x in rows:
                        key = (x["cls"], x["n"], x["scale"], x["spread"], x["rep"],
                               x["target"])
                        if key in prior:
                            x["shipped_sweeps"], x["sign_sweeps"] = prior[key]
                        w.writerow(x)
                    f.flush()
                    if not rows:
                        continue
                    cells = []
                    for rule in ("shipped", "sign", "anderson"):
                        v = np.array([x[f"{rule}_sweeps"] for x in rows
                                      if x.get(f"{rule}_sweeps", "") != ""])
                        if not len(v):
                            cells.append("-")
                            continue
                        tot[rule] += int(np.sum(v > cap0))
                        cells.append(f"{int(np.sum(v > cap0)):3d}/{int(np.sum(v > CAP)):3d}/"
                                     f"{int(np.median(v)):3d}/{v.max():3d}")
                    tot["runs"] += len(rows)
                    mer = [x["anderson_mu_err"] for x in rows
                           if x["anderson_mu_err"] != "" and x["anderson_sweeps"] <= CAP]
                    for x in rows:
                        if x["anderson_sweeps"] > cap0:
                            bad.append(f"  {x['cls']} n={x['n']} scale={x['scale']} "
                                       f"spread={x['spread']} rep={x['rep']} {x['target']}: "
                                       f"anderson {x['anderson_sweeps']} sweeps (resid "
                                       f"{x['anderson_resid']:.1e}), min target "
                                       f"{x['min_target']:.1e}")
                    print(f"{name:14s} {n:6d} "
                          f"{('-' if name == 'independent' else f'{scale:g}'):>5s} "
                          f"{len(rows):5d} | " + " | ".join(f"{c:>16s}" for c in cells)
                          + f" | {max(x['anderson_resid'] for x in rows):.1e}      "
                          f"{(max(mer) if mer else float('nan')):.1e}   "
                          f"{time.time() - t0:7.0f}", flush=True)
    print(f"\nanderson above the shipped cap: {len(bad)}")
    for line in bad:
        print(line)
    print(f"\ntotals: {tot['runs']} runs; above the shipped cap: shipped "
          f"{tot['shipped']}, sign {tot['sign']}, anderson {tot['anderson']}")
