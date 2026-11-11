"""EP whose site update projects by KL + log-odds price matching.

As ep_grid.py, but each site update fits cavity x race likelihood with
logodds_fit.fit_logodds (KL plus LAM x squared log-odds errors of all 28
sub-race win prices of the tilted density) instead of KL alone.
"""
import sys, json, numpy as np
from scipy.special import logit
from cycling_grid import Q, make_grid, order_lik, gauss_on, kl
from skew_filter import project, theta_gauss, logq_parts
from ep_grid import schedule, norm, DAMP
from logodds_fit import price_matrix, fit_logodds

def run(sigma0, weeks, seed, r, lam_w=1.0, sweeps=6, G=96, stride=1, kl_sweeps=0):
    ax, h, U = make_grid(4.6 * sigma0, G); S = U @ Q.T; WPall = price_matrix(S)
    # fits on every stride-th grid point per axis (scoring stays on the full grid)
    idx = np.arange(G)[::stride]; sub = np.ix_(idx, idx, idx)
    flat = np.arange(G ** 3).reshape(G, G, G)[sub].ravel(); Us, hs, Ws = U[flat], h * stride, WPall[flat]
    orders = schedule(sigma0, weeks, seed)
    logL = [np.log(np.maximum(order_lik(S, o), 1e-300)) for o in orders]
    lprior = np.log(gauss_on(U, np.zeros(3), sigma0 ** 2 * np.eye(3), h))
    p = norm(lprior + sum(logL), h); pe = (p * h ** 3) @ WPall
    th = theta_gauss(np.zeros(3), sigma0 ** 2 * np.eye(3), r, np.random.default_rng(1000 + seed))
    lsite = [np.zeros_like(lprior) for _ in orders]; lq = lprior.copy()
    th_site = [None] * len(orders)                       # local fit per site, to track movement
    out = dict(seed=seed, r=r, lam=lam_w, stride=stride, kl_sweeps=kl_sweeps, races=len(orders), sweeps=[])
    for sw in range(1, sweeps + 1):
        d = 1.0 if sw == 1 else DAMP
        moves = []
        for i in range(len(orders)):
            lcav = lq - lsite[i]; tilt = norm((lcav + logL[i])[flat], hs)
            th, _ = project(tilt, Us, hs, r, th)                     # KL start, then price matching
            if sw > kl_sweeps:
                th, _ = fit_logodds(tilt, Us, hs, r, th, Ws, lam_w)
            if th_site[i] is not None: moves.append(float(np.abs(th - th_site[i]).max()))
            th_site[i] = th.copy()
            new = (1 - d) * lsite[i] + d * (logq_parts(th, r, U)[4] - lcav)
            lq = lcav + new; lsite[i] = new
        q = norm(lq, h); pq = (q * h ** 3) @ WPall
        row = dict(sweep=sw, kl=kl(p, q, h), rel=float(np.abs(pq / pe - 1).max()),
                   move_max=max(moves) if moves else None, move_med=float(np.median(moves)) if moves else None,
                   lo=float(np.abs(logit(pq) - logit(pe)).max()))
        out["sweeps"].append(row)
        print(json.dumps(dict(seed=seed, r=r, **row)), file=sys.stderr, flush=True)
    return out

if __name__ == "__main__":
    sigma0, weeks, seed, r = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    stride = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    kl_sweeps = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    sweeps = int(sys.argv[7]) if len(sys.argv) > 7 else 6
    print(json.dumps(dict(sigma0=sigma0, weeks=weeks, **run(sigma0, weeks, seed, r, stride=stride,
                                                            kl_sweeps=kl_sweeps, sweeps=sweeps))))
