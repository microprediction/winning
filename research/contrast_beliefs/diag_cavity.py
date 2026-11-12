"""Is the T2 failure at n=12, prior sd 3 an improper cavity?

Runs t2_ep's sweep logic (importance sampling, no fallback) and, for every
race, records the smallest eigenvalue of the cavity's Gaussian precision
(belief precision minus the site's, sites being ratios of beliefs) beside
the race's ESS. Raw rows to results/t2_diag/cavity_<n>_<seed>_<r>.jsonl.
Run: python diag_cavity.py 12 3 1 1 [sweeps]
"""
import sys, os, json, numpy as np
import t2_ep as T
from fit_nd import pack, unpack, logq
from larger_n import basis, schedule, WEEKS
from order_lik import order_lik

n, s0, seed, r = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
sweeps = int(sys.argv[5]) if len(sys.argv) > 5 else 2
d = n - 1; Q = basis(n); orders, _ = schedule(n, s0, WEEKS, seed)
rng = np.random.default_rng(seed * 100 + r)
th = pack(np.zeros(d), np.eye(d) / s0, 0.05 * rng.normal(size=(r, d)), np.zeros(r))
prec = lambda t: (lambda L: L @ L.T)(unpack(t, d, r)[1])
sites = [[] for _ in orders]
os.makedirs("results/t2_diag", exist_ok=True)
out = open(f"results/t2_diag/cavity_{n}_{seed}_{r}.jsonl", "a")
for sw in range(1, sweeps + 1):
    dmp = 1.0 if sw == 1 else T.DAMP
    for i, o in enumerate(orders):
        Ls = sum((prec(a) - prec(b) for a, b in sites[i]), np.zeros((d, d)))
        lam_cav = float(np.linalg.eigvalsh(prec(th) - Ls).min())
        log_site = lambda V: sum(logq(a, d, r, V) - logq(b, d, r, V) for a, b in sites[i]) if sites[i] else 0.0
        for kappa in (1.5, 3.0):
            V, lg = T.gauss_points(th, d, r, rng, kappa)
            lt = logq(th, d, r, V) - log_site(V) + np.log(np.maximum(order_lik(V @ Q.T, o), 1e-300))
            lw = lt - lg; wt = np.exp(lw - lw.max()); wt /= wt.sum()
            if T.ess(wt) > 300: break
        e = T.ess(wt)
        row = dict(sweep=sw, race=i, k=len(o), cav_min_eig=lam_cav, belief_min_eig=float(np.linalg.eigvalsh(prec(th)).min()), ess=e)
        out.write(json.dumps(row) + "\n"); out.flush()
        th_new = T.wfit(th, d, r, V, lg, wt)
        th_g = th + dmp * (th_new - th); sites[i].append((th_g.copy(), th.copy())); th = th_g
