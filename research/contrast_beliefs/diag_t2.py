"""T2 diagnostics for the sd = 3 shortfall: score every sweep and vary the importance
sampling (ESS threshold, proposal widths, points) and damping, KL sweeps only.
Args: n sigma0 seed r sweeps ess_min kappas(comma) damp M tag
"""
import sys, json, time, numpy as np
import t2_ep as T
from t2_ep import wfit, reference
from fit_nd import pack, unpack, logq, objective, proposal, q_weights, ess, moment_theta
from larger_n import basis, schedule, price_sets, prices, lo_err, WEEKS
from order_lik import order_lik

def run(n, sigma0, seed, r, sweeps, ess_min, kappas, damp, M, tag):
    T.M = M
    t0 = time.time(); rng = np.random.default_rng(seed * 100 + r)
    Q = basis(n); d = n - 1
    orders, _ = schedule(n, sigma0, WEEKS, seed); sets = price_sets(n, seed)
    ref = reference(n, sigma0, seed)
    Vt, lgt = proposal(np.vstack([ref["Utr"], ref["Ute"]]))
    Fvt = prices(Vt @ Q.T, sets)
    j0 = objective(moment_theta(ref["Utr"], d, 0), d, 0, ref["Ute"], Vt, lgt)[0]
    th = pack(np.zeros(d), np.eye(d) / sigma0, 0.05 * rng.normal(size=(r, d)), np.zeros(r))
    sites = [[] for _ in orders]
    def log_site(i, V):
        return sum(logq(a, d, r, V) - logq(b, d, r, V) for a, b in sites[i]) if sites[i] else 0.0
    for sw in range(1, sweeps + 1):
        dmp = 1.0 if sw == 1 else damp; es = []
        for i, o in enumerate(orders):
            for kappa in kappas:
                V, lg = T.gauss_points(th, d, r, rng, kappa)
                lt = logq(th, d, r, V) - log_site(i, V) + np.log(np.maximum(order_lik(V @ Q.T, o), 1e-300))
                lw = lt - lg; wt = np.exp(lw - lw.max()); wt /= wt.sum()
                if ess(wt) > ess_min: break
            es.append(ess(wt))
            th_new = wfit(th, d, r, V, lg, wt)
            th_g = th + dmp * (th_new - th)
            sites[i].append((th_g.copy(), th.copy())); th = th_g
        w = q_weights(th, d, r, Vt, lgt)
        print(json.dumps(dict(tag=tag, n=n, sigma0=sigma0, seed=seed, r=r, sweep=sw,
              kl_gain=float(j0 - objective(th, d, r, Ute := ref["Ute"], Vt, lgt)[0]),
              lo=lo_err(w @ Fvt, ref["Pte"]), min_ess=float(min(es)), med_ess=float(np.median(es)),
              sec=round(time.time() - t0))), flush=True)

if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]), float(a[1]), int(a[2]), int(a[3]), int(a[4]), float(a[5]),
        tuple(float(x) for x in a[6].split(",")), float(a[7]), int(a[8]), a[9])
