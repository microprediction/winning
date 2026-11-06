"""Invariant and accuracy checks for the top-k node (PLAN.md, C1-C17).

Run from the repo root:
    PYTHONPATH=. python research/topk/checks.py
Writes research/topk/results.json with every measured quantity, a pass
flag per check, the git commit and the seeds. Fixed integer seeds only.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tridiagonal"))

import reference as ref                                    # noqa: E402
from chain_argmax import ar1_argmax                        # noqa: E402
from chain_topk import chain_topk, chain_kth_cdf           # noqa: E402
from winning.factor.topk import (top_k_probabilities,      # noqa: E402
                                 top_k_jacobians)
from winning.factor import race_probabilities              # noqa: E402

SEED = 20261106
RES = {}


def record(name, ok, **vals):
    RES[name] = dict(ok=bool(ok), **{k: (float(v) if np.ndim(v) == 0 else
                                         np.asarray(v).tolist())
                                     for k, v in vals.items()})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  " +
          "  ".join(f"{k}={v:.3g}" for k, v in vals.items()
                    if np.ndim(v) == 0), flush=True)


# max convention wrappers around the min-wins package
def pk_q(m, k, B=None, d=None):
    n = len(m)
    if k == n:
        return np.ones(n)
    return top_k_probabilities(-np.asarray(m), k, V=B, D=d)


def pk_J(m, k, B=None, d=None):
    n = len(m)
    if k == n:
        return np.zeros((n, n))
    return -top_k_jacobians(-np.asarray(m), k, D=d, V=B)[0]


def mc_field(m, B, d, R, rng):
    n = len(m)
    X = m + rng.standard_normal((R, n)) * np.sqrt(d)
    if B is not None and B.shape[1]:
        X += rng.standard_normal((R, B.shape[1])) @ B.T
    return X


def mc_topk(X, k):
    idx = np.argpartition(-X, k - 1, axis=1)[:, :k]
    return np.bincount(idx.ravel(), minlength=X.shape[1]) / len(X)


def field(rng, n, r):
    m = rng.normal(0, 0.7, n)
    B = rng.normal(0, 0.6, (n, r)) if r else None
    d = rng.uniform(0.3, 1.0, n)
    return m, B, d


def factor_checks():
    rng = np.random.default_rng(SEED)
    for r in (0, 1, 2):
        n, k = 8, 3
        m, B, d = field(rng, n, r)
        q = pk_q(m, k, B, d)
        record(f"C1 factor sum q = k (r={r})", abs(q.sum() - k) < 1e-6,
               defect=abs(q.sum() - k))
        X = mc_field(m, B, d, 2_000_000, rng)
        mc = mc_topk(X, k)
        se = np.sqrt(mc * (1 - mc) / len(X)).max()
        err = np.abs(q - mc).max()
        record(f"C9 factor vs MC (r={r})", err < 4 * se, max_err=err, se=se)
        qr = ref.membership(m, B, d, k)
        record(f"C15 package vs independent reference (r={r})",
               np.abs(q - qr).max() < 1e-4, max_diff=np.abs(q - qr).max())
    # C2 k = 1 is the win race
    m, B, d = field(rng, 8, 1)
    p_win = race_probabilities(-m, V=B, D=d)
    record("C2 factor k=1 equals win probabilities",
           np.abs(pk_q(m, 1, B, d) - p_win).max() < 1e-8,
           max_diff=np.abs(pk_q(m, 1, B, d) - p_win).max())
    # C3 k = n-1 is 1 - P(i is the minimum)
    p_min = race_probabilities(np.asarray(m), V=B, D=d)
    record("C3 factor k=n-1 equals 1 - P(minimum)",
           np.abs(pk_q(m, 7, B, d) - (1 - p_min)).max() < 1e-7,
           max_diff=np.abs(pk_q(m, 7, B, d) - (1 - p_min)).max())
    # C4 monotone in k, doubly stochastic rank matrix
    Q = np.array([pk_q(m, k, B, d) for k in range(1, 9)])
    Rk = np.diff(np.vstack([np.zeros(8), Q]), axis=0).T       # [i, rank]
    record("C4 rank marginals nonnegative, doubly stochastic",
           Rk.min() > -1e-9 and np.abs(Rk.sum(0) - 1).max() < 1e-6
           and np.abs(Rk.sum(1) - 1).max() < 1e-6,
           min_entry=Rk.min(), row_defect=np.abs(Rk.sum(1) - 1).max(),
           col_defect=np.abs(Rk.sum(0) - 1).max())
    # C5 exchangeable
    qe = pk_q(np.zeros(6), 2, np.full((6, 1), 0.5), np.full(6, 0.7))
    record("C5 exchangeable q = k/n", np.abs(qe - 2 / 6).max() < 1e-8,
           max_diff=np.abs(qe - 2 / 6).max())
    # C6 translation and joint scaling
    q0 = pk_q(m, 3, B, d)
    qt = pk_q(m + 1.7, 3, B, d)
    qs = pk_q(2.5 * m, 3, 2.5 * B, 6.25 * d)
    record("C6 translation / scaling invariance",
           max(np.abs(q0 - qt).max(), np.abs(q0 - qs).max()) < 1e-6,
           translate=np.abs(q0 - qt).max(), scale=np.abs(q0 - qs).max())
    # C7 centering of loadings (exact identity, numerical check)
    Bc = B - B.mean(0)
    record("C7 centering B -> PB", np.abs(q0 - pk_q(m, 3, Bc, d)).max() < 1e-5,
           max_diff=np.abs(q0 - pk_q(m, 3, Bc, d)).max())
    # C8 n = 2 closed form
    m2, d2 = np.array([0.4, -0.1]), np.array([0.5, 0.9])
    from scipy.special import ndtr
    p1 = ndtr((m2[0] - m2[1]) / np.sqrt(d2.sum()))
    record("C8 n=2 closed form", abs(pk_q(m2, 1, None, d2)[0] - p1) < 1e-9,
           diff=abs(pk_q(m2, 1, None, d2)[0] - p1))
    # C10 Jacobian
    for k in (1, 3):
        J = pk_J(m, k, B, d)
        ev = np.linalg.eigvalsh((J + J.T) / 2)
        h = 1e-5
        fd = np.array([(pk_q(m + h * e, k, B, d) - pk_q(m - h * e, k, B, d))
                       / (2 * h) for e in np.eye(8)]).T
        record(f"C10 Jacobian Laplacian, PSD, FD (k={k})",
               np.abs(J - J.T).max() < 1e-10 and np.abs(J.sum(1)).max() < 1e-10
               and ev.min() > -1e-10 and np.abs(fd - J).max() < 1e-6,
               asym=np.abs(J - J.T).max(), rowsum=np.abs(J.sum(1)).max(),
               min_eig=ev.min(), fd_err=np.abs(fd - J).max())
    # C10b Hessian of E[sum of top k] (MC, common random numbers)
    k = 3
    Z = rng.standard_normal((1_000_000, 8)) * np.sqrt(d)
    Zf = rng.standard_normal((1_000_000, 1)) @ B.T
    S = lambda mm: np.sort(mm + Z + Zf, axis=1)[:, -k:].sum(1).mean()
    h = 2e-2
    g = np.array([(S(m + h * e) - S(m - h * e)) / (2 * h) for e in np.eye(8)])
    record("C10b q = grad E[sum of top k] (MC, CRN)",
           np.abs(g - pk_q(m, k, B, d)).max() < 2e-3,
           max_diff=np.abs(g - pk_q(m, k, B, d)).max())


def likelihood_checks():
    rng = np.random.default_rng(SEED + 1)
    n, k = 6, 3
    m, B, d = field(rng, n, 1)
    sets = ref.all_sets(n, k)
    P = np.array([ref.set_likelihood(m, B, d, A) for A in sets])
    record("C12 set likelihoods sum to 1", abs(P.sum() - 1) < 1e-4,
           defect=abs(P.sum() - 1))
    q = pk_q(m, k, B, d)
    qa = np.array([sum(P[s] for s, A in enumerate(sets) if i in A)
                   for i in range(n)])
    record("C12 set likelihoods marginalize to q", np.abs(qa - q).max() < 1e-4,
           max_diff=np.abs(qa - q).max())
    X = mc_field(m, B, d, 2_000_000, rng)
    top = np.sort(np.argpartition(-X, k - 1, axis=1)[:, :k], axis=1)
    codes = top @ (n ** np.arange(k))
    want = np.array([np.dot(A, n ** np.arange(k)) for A in sets])
    freq = np.array([(codes == c).mean() for c in want])
    se = np.sqrt(freq * (1 - freq) / len(X)).max()
    record("C12 set likelihoods vs MC", np.abs(freq - P).max() < 4 * se,
           max_err=np.abs(freq - P).max(), se=se)
    A = sets[int(np.argmax(P))]
    import itertools
    perms = list(itertools.permutations(A))
    Po = np.array([ref.ordered_likelihood(m, B, d, o) for o in perms])
    PA = ref.set_likelihood(m, B, d, A)
    record("C13 orderings of A sum to P(S=A)", abs(Po.sum() - PA) < 1e-4,
           diff=abs(Po.sum() - PA))
    o = perms[int(np.argmax(Po))]
    Xo = X[:, list(o)]
    rest = np.delete(X, list(o), axis=1).max(1)
    fo = ((Xo[:, 0] > Xo[:, 1]) & (Xo[:, 1] > Xo[:, 2])
          & (Xo[:, 2] > rest)).mean()
    se = np.sqrt(fo * (1 - fo) / len(X))
    record("C13 ordered likelihood vs MC", abs(fo - Po.max()) < 4 * se,
           err=abs(fo - Po.max()), se=se)


def chain_checks():
    rng = np.random.default_rng(SEED + 2)
    n, L = 16, 300
    for phi in (0.0, 0.5, 0.9):
        sd = np.sqrt(1 - phi ** 2)
        args = (0.0, 1.0, np.zeros(n - 1), np.full(n - 1, phi),
                np.full(n - 1, sd))
        q1 = chain_topk(*args, 1, L=L, lo=-8, hi=8)
        record(f"C2 chain k=1 equals chain argmax (phi={phi})",
               np.abs(q1 - ar1_argmax(phi, n, L)).max() < 1e-12,
               max_diff=np.abs(q1 - ar1_argmax(phi, n, L)).max())
        q3 = chain_topk(*args, 3, L=L, lo=-8, hi=8)
        record(f"C1 chain sum q = k (phi={phi})", abs(q3.sum() - 3) < 1e-2,
               defect=abs(q3.sum() - 3))
        R = 1_000_000
        X = np.empty((R, n))
        X[:, 0] = rng.standard_normal(R)
        for t in range(1, n):
            X[:, t] = phi * X[:, t - 1] + sd * rng.standard_normal(R)
        mc = mc_topk(X, 3)
        se = np.sqrt(mc * (1 - mc) / R).max()
        record(f"C9 chain vs MC (phi={phi})", np.abs(q3 - mc).max() < 4 * se + 2e-3,
               max_err=np.abs(q3 - mc).max(), se=se)
        if phi == 0.0:
            record("C5 chain i.i.d. q = k/n", np.abs(q3 - 3 / n).max() < 2e-3,
                   max_diff=np.abs(q3 - 3 / n).max())
        u = np.array([-0.5, 0.5, 1.5])
        cdf = chain_kth_cdf(*args, 3, u, L=L, lo=-8, hi=8)
        kth = np.sort(X, axis=1)[:, -3]
        emp = np.array([(kth <= x).mean() for x in u])
        record(f"C11 chain 3rd-largest cdf vs MC (phi={phi})",
               np.abs(cdf - emp).max() < 3e-3 and np.all(np.diff(cdf) > 0),
               max_err=np.abs(cdf - emp).max())
    # C14 convergence in L
    errs = []
    for L in (150, 300, 600):
        q = chain_topk(0.0, 1.0, np.zeros(n - 1), np.full(n - 1, 0.9),
                       np.full(n - 1, np.sqrt(0.19)), 3, L=L, lo=-8, hi=8)
        errs.append(abs(q.sum() - 3))
    rate = np.log2(errs[0] / errs[1]), np.log2(errs[1] / errs[2])
    record("C14 chain lattice convergence (mass defect)", min(rate) > 1.5,
           defect_150=errs[0], defect_300=errs[1], defect_600=errs[2],
           order_1=rate[0], order_2=rate[1])


def prize_checks():
    rng = np.random.default_rng(SEED + 3)
    n = 6
    m, B, d = field(rng, n, 1)
    c = np.array([120.0, 20.0, 5.0, 0, 0, 0])            # win/place/show
    w = {k: c[k - 1] - (c[k] if k < n else 0.0) for k in range(1, n + 1)}
    prizes = lambda x: sum(w[k] * pk_q(x, k, B, d) for k in w if w[k])
    hess = lambda x: sum(w[k] * pk_J(x, k, B, d) for k in w if w[k])
    Z = rng.standard_normal((1_000_000, n)) * np.sqrt(d)
    Zf = rng.standard_normal((1_000_000, 1)) @ B.T
    Phi = lambda x: (-np.sort(-(x + Z + Zf), axis=1) @ c).mean()
    h = 2e-2
    g = np.array([(Phi(m + h * e) - Phi(m - h * e)) / (2 * h) for e in np.eye(n)])
    pr = prizes(m)
    record("C17 expected prizes = grad Phi_c (MC, CRN)",
           np.abs(g - pr).max() < 0.05 * c[0] / 100 + 0.05,
           max_diff=np.abs(g - pr).max(), total=pr.sum())
    H = hess(m)
    eps = 1e-5
    fd = np.array([(prizes(m + eps * e) - prizes(m - eps * e)) / (2 * eps)
                   for e in np.eye(n)]).T
    ev = np.linalg.eigvalsh((H + H.T) / 2)
    record("C17 Hessian = sum (c_k - c_k+1) J^(k), PSD",
           np.abs(fd - H).max() < 1e-5 and ev.min() > -1e-9 and ev[1] > 0,
           fd_err=np.abs(fd - H).max(), min_eig=ev.min(), second_eig=ev[1])
    # monotone gradient along random segments
    worst = np.inf
    for _ in range(20):
        a, b = rng.normal(0, 1, n), rng.normal(0, 1, n)
        worst = min(worst, (prizes(a) - prizes(b)) @ (a - b))
    record("C17 gradient monotone on random pairs", worst >= -1e-9,
           min_inner=worst)
    # an increasing schedule is not convex: find a negative curvature
    c_bad = np.array([0, 0, 0, 0, 20.0, 120.0])
    wb = {k: c_bad[k - 1] - (c_bad[k] if k < n else 0.0) for k in range(1, n + 1)}
    Hb = sum(wb[k] * pk_J(m, k, B, d) for k in wb if wb[k])
    record("C17 increasing schedule has negative curvature",
           np.linalg.eigvalsh((Hb + Hb.T) / 2).min() < -1e-6,
           min_eig=np.linalg.eigvalsh((Hb + Hb.T) / 2).min())
    # calibration from 20 starts
    t = pr
    P = np.eye(n) - 1 / n
    worst, its = 0.0, []
    for s in range(20):
        x = rng.normal(0, 3, n)
        x -= x.mean()
        for it in range(200):
            gr = prizes(x) - t
            if np.abs(gr).max() < 1e-8:
                break
            mu = 1e-3 * np.abs(gr).max()
            dd = np.linalg.solve(P @ hess(x) @ P + mu * P + np.ones((n, n)) / n,
                                 P @ gr)
            dd /= max(1.0, np.abs(dd).max())
            slope = lambda a: -(prizes(x - a * dd) - t) @ dd
            lo, hi = 0.0, 1.0
            while slope(hi) < 0 and hi < 4:
                lo, hi = hi, 2 * hi
            if slope(hi) >= 0:
                for _ in range(30):
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if slope(mid) < 0 else (lo, mid)
                a = (lo + hi) / 2
            else:
                a = hi
            x = x - a * dd
        its.append(it)
        worst = max(worst, np.abs((x - x.mean()) - (m - m.mean())).max())
    record("C17 calibration recovers m from 20 starts", worst < 1e-6,
           worst_err=worst, max_iters=max(its), median_iters=np.median(its))


if __name__ == "__main__":
    t0 = time.time()
    factor_checks()
    likelihood_checks()
    chain_checks()
    prize_checks()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                            text=True, cwd=HERE).stdout.strip()
    out = dict(commit=commit, seed=SEED, numpy=np.__version__,
               seconds=time.time() - t0, checks=RES,
               all_pass=all(v["ok"] for v in RES.values()))
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"{sum(v['ok'] for v in RES.values())}/{len(RES)} pass, "
          f"{time.time() - t0:.0f}s, wrote results.json")
