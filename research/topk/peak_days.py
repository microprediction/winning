"""Coincident-peak demand charges (PLAN.md A3).

Stylized tariff: a large consumer pays a rate on its own load during
the k highest system-demand days of a season (UK Triads and ERCOT 4CP
bill this way, with their own rules; k = 4 here, no spacing rule).
Curtailing x kW on day t saves rate * x * P(day t is a charging day)
in expectation, so the curtailment decision needs the top-k membership
q_t of each remaining day, a linear functional of the top-k node.

System daily peak demand is a Gaussian chain: a seasonal mean profile
plus AR(1) deviations. Mid-season, the days seen so far enter as the
number of observed days above each threshold (chain_topk offset) and
the remaining days are the chain conditioned on the last observation.

Reported: q at season start and mid-season against Monte Carlo; the
curtailment rule q_t > kappa (kappa = cost * k / rate) against the
same rule with the marginal chance of beating the current k-th highest
observed day in place of q_t.

Run from the repo root:
    PYTHONPATH=research/tridiagonal python research/topk/peak_days.py
"""
import json
import os
import subprocess
import time

import numpy as np
from scipy.special import ndtr

from chain_topk import chain_topk, observed_counts

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261108


def season(n=92, base=60.0, swing=8.0, sd=4.0, phi=0.7):
    t = np.arange(n)
    mu = base + swing * np.sin(np.pi * (t + 0.5) / n) ** 2
    return mu, sd, phi


def chain_params(mu, sd, phi, x_prev=None, mu_prev=None):
    """Chain coefficients for X_{t+1} = a_t + b_t X_t + c_t eps."""
    c = sd * np.sqrt(1 - phi ** 2)
    a = mu[1:] - phi * mu[:-1]
    if x_prev is None:
        m1, s1 = mu[0], sd
    else:
        m1, s1 = mu[0] + phi * (x_prev - mu_prev), c
    return m1, s1, a, np.full(len(a), phi), np.full(len(a), c)


def simulate(rng, mu, sd, phi, n_paths, x_prev=None, mu_prev=None):
    n = len(mu)
    c = sd * np.sqrt(1 - phi ** 2)
    e = np.empty((n_paths, n))
    if x_prev is None:
        e[:, 0] = sd * rng.standard_normal(n_paths)
    else:
        e[:, 0] = phi * (x_prev - mu_prev) + c * rng.standard_normal(n_paths)
    for t in range(1, n):
        e[:, t] = phi * e[:, t - 1] + c * rng.standard_normal(n_paths)
    return mu[None, :] + e


def mc_membership(paths, k, observed=None):
    if observed is not None:
        full = np.concatenate(
            [np.broadcast_to(observed, (len(paths), len(observed))), paths], 1)
    else:
        full = paths
    top = np.argsort(-full, axis=1)[:, :k]
    n_obs = 0 if observed is None else len(observed)
    hits = np.zeros((len(paths), full.shape[1]))
    np.put_along_axis(hits, top, 1.0, axis=1)
    h = hits[:, n_obs:]
    return h.mean(0), h.std(0) / np.sqrt(len(paths))


def main():
    rng = np.random.default_rng(SEED)
    k, L, n_mc, kappa = 4, 600, 400_000, 0.05
    mu, sd, phi = season()
    n = len(mu)
    lo, hi = mu.min() - 8 * sd, mu.max() + 8 * sd
    out = dict(k=k, L=L, n_mc=n_mc, kappa=kappa, n_days=n, sd=sd, phi=phi)

    # season start
    t0 = time.time()
    q0 = chain_topk(*chain_params(mu, sd, phi), k, L=L, lo=lo, hi=hi)
    sec0 = time.time() - t0
    mc0, se0 = mc_membership(simulate(rng, mu, sd, phi, n_mc), k)
    z0 = np.abs(q0 - mc0) / np.maximum(se0, 1e-12)
    out["start"] = dict(seconds=sec0, sum_q=float(q0.sum()),
                        max_err=float(np.abs(q0 - mc0).max()),
                        max_z=float(z0.max()), q=q0.tolist())
    print(f"start: sum q {q0.sum():.4f} (k={k}), max|q-mc| "
          f"{np.abs(q0 - mc0).max():.2e}, max z {z0.max():.2f}, {sec0:.1f}s",
          flush=True)

    # mid-season: first half observed
    h = n // 2
    seen = simulate(rng, mu[:h], sd, phi, 1)[0]
    rest = mu[h:]
    start = observed_counts(seen, k, L, lo, hi)
    t0 = time.time()
    q1 = chain_topk(*chain_params(rest, sd, phi, seen[-1], mu[h - 1]), k,
                    L=L, lo=lo, hi=hi, start=start)
    sec1 = time.time() - t0
    paths = simulate(rng, rest, sd, phi, n_mc, seen[-1], mu[h - 1])
    mc1, se1 = mc_membership(paths, k, observed=seen)
    z1 = np.abs(q1 - mc1) / np.maximum(se1, 1e-12)
    print(f"mid:   sum q {q1.sum():.4f} (mc {mc1.sum():.4f}), max|q-mc| "
          f"{np.abs(q1 - mc1).max():.2e}, max z {z1.max():.2f}, {sec1:.1f}s",
          flush=True)

    # Curtail on day t when the expected saving rate * q_t / k beats the
    # cost, i.e. when q_t > kappa. The heuristic substitutes the marginal
    # chance of beating the current k-th highest observed day.
    kth = np.sort(seen)[-k]
    j = np.arange(1, len(rest) + 1)
    m_rest = rest + phi ** j * (seen[-1] - mu[h - 1])
    v_rest = sd ** 2 * (1 - phi ** (2 * j))
    exceed = 1 - ndtr((kth - m_rest) / np.sqrt(v_rest))
    captured = {}
    for name, score in {"top-k membership": q1,
                        "beats current k-th": exceed}.items():
        days = np.flatnonzero(score > kappa)
        captured[name] = dict(
            n_days=int(len(days)), days=(days + h).tolist(),
            implied_charging_days=float(score.sum()),
            net_value=float((q1[days] - kappa).sum() / k),
            net_value_mc=float((mc1[days] - kappa).sum() / k))
        print(f"  {name:20s} curtails {len(days):2d} days, implied charging "
              f"days {score.sum():.2f}, net value {captured[name]['net_value']:+.4f}"
              f" (mc {captured[name]['net_value_mc']:+.4f}) x rate x kW",
              flush=True)
    out["mid"] = dict(observed_days=h, kth_observed=float(kth),
                      seconds=sec1, sum_q=float(q1.sum()),
                      sum_mc=float(mc1.sum()),
                      max_err=float(np.abs(q1 - mc1).max()),
                      max_z=float(z1.max()), q=q1.tolist(),
                      curtailment=captured)
    out["commit"] = subprocess.run(["git", "rev-parse", "HEAD"],
                                   capture_output=True, text=True,
                                   cwd=HERE).stdout.strip()
    out["seed"] = SEED
    with open(os.path.join(HERE, "peak_days_results.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"{time.time() - t0:.0f}s")
