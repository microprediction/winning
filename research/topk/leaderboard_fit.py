"""Skills from a points leaderboard (PLAN.md A2, R8).

A benchmark runs T tasks. Each task evaluates a subset of the models
over S seeds and awards points by rank within the task, c = (10, 5, 2)
for first, second and third. The leaderboard publishes each model's
average points per task. Model scores on a task are

    X_i = theta_i + b_i z + sqrt(d) eps_i,

theta the skill, z a task factor whose loading b_i is shared by the
models of one family (models of a family rise and fall together).
The expected points of model i are pi_i(m) = sum_k w_k q^(k)_i(m) with
w_k = c_k - c_{k+1}, the gradient of the convex Phi_c (R8), so the
estimating equations pi(theta) = t are the stationarity conditions of

    min_theta  S sum_tasks [Phi(theta_task) - t_task' theta_task]
               + |theta|^2 / (2 prior_var),

a convex program. Newton steps with an exact line search on the
monotone directional slope; the line search needs prizes only.

Compared on the same simulated seeds:
  points      the full schedule (10, 5, 2) with the factor model
  win only    only the win frequencies, c = (1,), factor model
  no factor   the full schedule with b = 0 (families ignored)

Run from the repo root:
    PYTHONPATH=. python research/topk/leaderboard_fit.py
"""
import json
import os
import subprocess
import time

import numpy as np
from winning.factor.topk import top_k_jacobians, top_k_probabilities

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261107
POINTS = (10.0, 5.0, 2.0)


def weights(c):
    c = list(c) + [0.0]
    return {k + 1: c[k] - c[k + 1] for k in range(len(c) - 1)
            if c[k] != c[k + 1]}


def prizes(m, B, d, w):
    return sum(wk * top_k_probabilities(-m, k, V=B, D=d)
               for k, wk in w.items())


def prize_hessian(m, B, d, w):
    return sum(wk * -top_k_jacobians(-m, k, D=d, V=B)[0]
               for k, wk in w.items())


def fit(tasks, t, n, w, S, prior_var, theta0, tol=1e-8, max_iter=60):
    theta = theta0.copy()

    def grad(th):
        g = th / prior_var
        for (idx, B, d), tr in zip(tasks, t):
            g[idx] += S * (prizes(th[idx], B, d, w) - tr)
        return g

    def hess(th):
        H = np.eye(n) / prior_var
        for idx, B, d in tasks:
            H[np.ix_(idx, idx)] += S * prize_hessian(th[idx], B, d, w)
        return H

    for it in range(max_iter):
        g = grad(theta)
        if np.abs(g).max() < tol * S:
            break
        step = np.linalg.solve(hess(theta), g)
        step /= max(1.0, np.abs(step).max())
        slope = lambda a: -grad(theta - a * step) @ step
        lo, hi = 0.0, 1.0
        while slope(hi) < 0 and hi < 4:
            lo, hi = hi, 2 * hi
        if slope(hi) >= 0:
            for _ in range(20):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if slope(mid) < 0 else (lo, mid)
            a = (lo + hi) / 2
        else:
            a = hi
        theta = theta - a * step
    return theta, it


def simulate_ranks(rng, theta, tasks, S):
    """Rank (0 = first) of each model in each of S seeds, per task."""
    ranks = []
    for idx, B, d in tasks:
        X = (theta[idx][None, :]
             + rng.standard_normal((S, B.shape[1])) @ B.T
             + np.sqrt(d)[None, :] * rng.standard_normal((S, len(idx))))
        ranks.append(np.argsort(np.argsort(-X, axis=1), axis=1))
    return ranks


def average_points(ranks, c):
    c = np.concatenate([c, np.zeros(max(r.shape[1] for r in ranks))])
    return [c[r].mean(0) for r in ranks]


def rmse(th, theta):
    e = (th - th.mean()) - (theta - theta.mean())
    return float(np.sqrt(np.mean(e ** 2)))


def main():
    rng = np.random.default_rng(SEED)
    n_fam, per_fam = 5, 6
    n = n_fam * per_fam
    n_task, field, S, reps = 60, 10, 20, 5
    prior_var = 1.0
    family = np.repeat(np.arange(n_fam), per_fam)
    load = rng.normal(0, 0.8, n_fam)[family]          # shared within family
    theta = rng.normal(0, 0.6, n)
    tasks = []
    for _ in range(n_task):
        idx = np.sort(rng.choice(n, field, replace=False))
        tasks.append((idx, load[idx][:, None], np.full(field, 1.0)))
    bare = [(idx, np.zeros((len(idx), 1)), d) for idx, _, d in tasks]

    methods = {
        "points":    (POINTS, tasks),
        "win only":  ((1.0,), tasks),
        "no factor": (POINTS, bare),
    }
    out = {m: dict(rmse=[], iters=[], seconds=[]) for m in methods}

    # consistency: exact expected points as targets recover theta
    t_exact = [prizes(theta[idx], B, d, weights(POINTS))
               for idx, B, d in tasks]
    t0 = time.time()
    th, its = fit(tasks, t_exact, n, weights(POINTS), S, 1e8,
                  rng.normal(0, 2, n))
    out["exact targets"] = dict(rmse=rmse(th, theta), iters=int(its),
                                seconds=time.time() - t0)
    print(f"exact targets: theta RMSE {rmse(th, theta):.2e}, iters {its}, "
          f"{time.time() - t0:.0f}s", flush=True)

    for rep in range(reps):
        # one set of seeds per replication, shared by all methods
        ranks = simulate_ranks(np.random.default_rng(SEED + 1 + rep),
                               theta, tasks, S)
        for name, (c, tk) in methods.items():
            t = average_points(ranks, np.array(c))
            t0 = time.time()
            th, its = fit(tk, t, n, weights(c), S, prior_var, np.zeros(n))
            out[name]["rmse"].append(rmse(th, theta))
            out[name]["iters"].append(int(its))
            out[name]["seconds"].append(time.time() - t0)
        print(f"rep {rep}: " + ", ".join(
            f"{k} {out[k]['rmse'][-1]:.3f}" for k in methods), flush=True)

    for name in methods:
        r = np.array(out[name]["rmse"])
        out[name]["mean"] = float(r.mean())
        out[name]["se"] = float(r.std(ddof=1) / np.sqrt(len(r)))
        print(f"{name:10s} theta RMSE {r.mean():.3f} +/- {out[name]['se']:.3f}"
              f"  iters {np.median(out[name]['iters']):.0f}"
              f"  {np.mean(out[name]['seconds']):.1f}s/fit")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                            text=True, cwd=HERE).stdout.strip()
    with open(os.path.join(HERE, "leaderboard_results.json"), "w") as f:
        json.dump(dict(commit=commit, seed=SEED, points=POINTS, n_models=n,
                       n_families=n_fam, n_tasks=n_task, field=field,
                       seeds_per_task=S, prior_var=prior_var, theta_sd=0.6,
                       reps=reps, results=out), f, indent=2)


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"{time.time() - t0:.0f}s")
