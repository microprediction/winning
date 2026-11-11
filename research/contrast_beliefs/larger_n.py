"""T1: how many probit factors does the exact posterior need as the field grows?

Static abilities, n riders, 40 weeks; each rider starts w.p. 1/2, starters
split into balanced races of at most KMAX. Exact posterior by Gibbs
(gibbs.py), split by chains into a fit half and a held-out half. For r = 0..RMAX
the family is fitted greedily (best r-1 fit plus a new factor, best of several
starts) by KL, then refitted by KL + log-odds of prices. Reported per r:
held-out KL gain over the moment-matched Gaussian, proposal ESS, and log-odds
price errors against the held-out exact prices (full field plus random
sub-races), with the train/test price discrepancy as the Monte Carlo floor.
"""
import sys, json, time, numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import log_ndtr, logit
from gibbs import sample, split_rhat
from fit_nd import (npar, unpack, pack, fit, objective, proposal, q_weights, ess, moment_theta, logq)

KMAX, RMAX, WEEKS = 8, 5, 40
zq, wq = hermegauss(32); wq = wq / wq.sum()

def basis(n):
    return np.linalg.qr(np.vstack([np.ones(n), np.eye(n)[:-1]]).T)[0][:, 1:]

def schedule(n, sigma0, weeks, seed, kmax=KMAX):
    """For n = 4, kmax >= 3 this reproduces ep_grid.schedule draw for draw."""
    rng = np.random.default_rng(seed)
    s_true = rng.normal(0, sigma0, n); orders = []
    for wk in range(weeks):
        runners = [i for i in range(n) if rng.random() < 0.5]
        rng.shuffle(runners)
        if n == 4 and kmax >= 3:
            races = [runners] if len(runners) <= 3 else [runners[:2], runners[2:]]
        else:
            nr = int(np.ceil(len(runners) / kmax)) if runners else 0
            races = [list(c) for c in np.array_split(runners, nr)] if nr else []
        for race in races:
            if len(race) < 2: continue
            x = s_true[race] + rng.normal(size=len(race))
            orders.append([int(race[i]) for i in np.argsort(-x)])
    return orders, s_true

def price_sets(n, seed, extra=20):
    rng = np.random.default_rng(10_000 + seed)
    sets = [list(range(n))]
    for _ in range(extra):
        k = int(rng.integers(2, min(KMAX, n) + 1))
        sets.append(sorted(rng.choice(n, k, replace=False).tolist()))
    return sets

def prices(S, sets):
    """Columns P(i wins sub-race) for each set and member, rows of S abilities."""
    cols = []
    for sub in sets:
        Ss = S[:, sub]
        for a in range(len(sub)):
            acc = np.zeros(len(S))
            for z, w in zip(zq, wq):
                acc += w * np.exp(sum(log_ndtr(Ss[:, a] + z - Ss[:, j]) for j in range(len(sub)) if j != a))
            cols.append(acc)
    return np.column_stack(cols)

def lo_err(P, target):
    Pc = np.clip(P, 1e-12, 1 - 1e-12); T = np.clip(target, 1e-12, 1 - 1e-12)
    e = np.abs(logit(Pc) - logit(T)); return float(e.max()), float(np.median(e))

def candidates(th, d, r, Us, Q, n, rng, n_pair=8, n_rand=4):
    m, L, A, b = unpack(th, d, r - 1)
    C = np.cov(Us.T); out = []
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    dirs = [Q.T @ (np.eye(n)[i] - np.eye(n)[j]) for i, j in (pairs[t] for t in rng.choice(len(pairs), n_pair, replace=False))]
    dirs += [rng.normal(size=d) for _ in range(n_rand)]
    for v in dirs:
        v = v / np.sqrt(v @ C @ v)
        for kappa in (1.0, 3.0):
            a = kappa * v
            out.append(pack(m, L, np.vstack([A, a]), np.append(b, -a @ m)))
    return out

def run(n, sigma0, seed):
    t0 = time.time()
    Q = basis(n); d = n - 1
    orders, _ = schedule(n, sigma0, WEEKS, seed)
    S, S3 = sample(n, orders, sigma0, np.random.default_rng(seed), chains=4000, burn=3000)
    rhat = split_rhat(S3, Q)
    half = S3.shape[1] // 2
    Str = S3[:, :half].reshape(-1, n); Ste = S3[:, half:].reshape(-1, n)
    Utr, Ute = Str @ Q, Ste @ Q
    sets = price_sets(n, seed)
    Ftr, Fte = prices(Str, sets), prices(Ste, sets)
    Ptr, Pte = Ftr.mean(0), Fte.mean(0)
    V, lg = proposal(np.vstack([Utr, Ute]))
    Fv = prices(V @ Q.T, sets)
    floor = lo_err(Ptr, Pte)
    def jtest(th, r):
        return objective(th, d, r, Ute, V, lg)[0]
    out = dict(n=n, sigma0=sigma0, seed=seed, races=len(orders), sizes=[len(o) for o in orders],
               rhat=rhat, n_prices=len(Pte), floor_lo=floor, fits=[])
    rng = np.random.default_rng(seed + 77)
    th = moment_theta(Utr, d, 0); j0 = jtest(th, 0)
    for r in range(RMAX + 1):
        if r > 0:
            best = None
            for c in candidates(th, d, r, Utr, Q, n, rng):
                tc, fc = fit(c, d, r, Utr, V, lg, maxiter=200)
                if best is None or fc < best[1]: best = (tc, fc)
            th, _ = fit(best[0], d, r, Utr, V, lg, maxiter=2000)
        w = q_weights(th, d, r, V, lg)
        thl, _ = fit(th, d, r, Utr, V, lg, Ftr, Fv, 1.0, maxiter=2000)
        wl = q_weights(thl, d, r, V, lg)
        row = dict(r=r, kl_gain=float(j0 - jtest(th, r)), ess=ess(w),
                   lo_kl=lo_err(w @ Fv, Pte), lo_kl_gain=float(j0 - jtest(thl, r)),
                   lo_lo=lo_err(wl @ Fv, Pte), ess_lo=ess(wl))
        out["fits"].append(row)
        print(json.dumps(dict(n=n, sigma0=sigma0, seed=seed, **row)), file=sys.stderr, flush=True)
    out["seconds"] = time.time() - t0
    return out

if __name__ == "__main__":
    n, sigma0, seed = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    print(json.dumps(run(n, sigma0, seed)))
