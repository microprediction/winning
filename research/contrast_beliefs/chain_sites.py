"""Chain-site (EP with one 1-D Gaussian site per adjacent-place contrast)
against the exact truncated-normal posterior. Gaussian base, max wins.

z = [s; eps_1; ...; eps_R], x_r = s + eps_r. Race r with order o gives
constraints x_{o_i} - x_{o_{i+1}} > 0 (descending)."""
import sys, time, numpy as np
from scipy.stats import norm
sys.path.insert(0, "research/contrast_beliefs")
from tmvn import tmvn_moments

def build(m, sd, orders, beta2=1.0):
    n, R = len(m), len(orders)
    mu0 = np.concatenate([m, np.zeros(n * R)])
    S0 = np.diag(np.concatenate([sd ** 2, np.full(n * R, beta2)]))
    rows = []
    for r, o in enumerate(orders):
        for i in range(len(o) - 1):
            c = np.zeros(n * (R + 1))
            for idx, sgn in ((o[i], 1), (o[i + 1], -1)):
                c[idx] += sgn; c[n * (r + 1) + idx] += sgn
            rows.append(c)
    return mu0, S0, np.array(rows)

def exact(mu0, S0, C, n):
    muy, Sy = C @ mu0, C @ S0 @ C.T
    Ey, Cy, _ = tmvn_moments(muy, Sy)
    K = S0 @ C.T @ np.linalg.inv(Sy)
    mu = mu0 + K @ (Ey - muy); S = S0 - K @ Sy @ K.T + K @ Cy @ K.T
    return mu[:n], S[:n, :n]

def ep(mu0, S0, C, n, sweeps=50, tol=1e-10):
    L0 = np.linalg.inv(S0); h0 = L0 @ mu0
    J = len(C); tau = np.zeros(J); nu = np.zeros(J)
    hist = []
    for sweep in range(sweeps):
        old = tau.copy()
        for j in range(J):
            L = L0 + C.T @ (tau[:, None] * C); S = np.linalg.inv(L); mu = S @ (h0 + C.T @ nu)
            c = C[j]; v = c @ S @ c; u = c @ mu
            vc = 1.0 / (1.0 / v - tau[j]); uc = vc * (u / v - nu[j])
            a = uc / np.sqrt(vc); lam = np.exp(norm.logpdf(a) - norm.logcdf(a))
            mt = uc + np.sqrt(vc) * lam; vt = vc * (1 - lam * (lam + a))
            tau[j] = 1.0 / vt - 1.0 / vc; nu[j] = mt / vt - uc / vc
        L = L0 + C.T @ (tau[:, None] * C); S = np.linalg.inv(L); mu = S @ (h0 + C.T @ nu)
        hist.append((mu[:n].copy(), S[:n, :n].copy(), L))
        if np.abs(tau - old).max() < tol: break
    return hist

def errs(mu, S, me, Se):
    sd = np.sqrt(np.diag(Se))
    off = ~np.eye(len(me), dtype=bool)
    corr_err = np.abs(S / np.outer(np.sqrt(np.diag(S)), np.sqrt(np.diag(S))) - Se / np.outer(sd, sd))[off].max()
    return (np.abs(np.diag(S) - np.diag(Se)) / np.diag(Se)).max(), (np.abs(mu - me) / sd).max(), corr_err

if __name__ == "__main__":
    rng = np.random.default_rng(11)
    print("%-26s %-9s %-24s %-24s %-24s %s" % ("case", "", "EP chain (var,mean,corr)", "ADF 1 sweep", "diag of exact", "sweeps"))
    rows = []
    for R, ks in ((1, (4, 6, 8)), (2, (4,)), (3, (3,))):
        for k in ks:
            for sd_ in (1.0, 3.0, 10.0):
                for rep in range(3):
                    m = rng.normal(0, sd_, k); sd = sd_ * rng.uniform(0.5, 1.0, k)
                    orders = []
                    for _ in range(R):
                        x = m + sd * rng.normal(size=k) + rng.normal(size=k)
                        orders.append(list(map(int, np.argsort(-x))))
                    mu0, S0, C = build(m, sd, orders)
                    t = time.perf_counter(); me, Se = exact(mu0, S0, C, k); te = time.perf_counter() - t
                    t = time.perf_counter(); h = ep(mu0, S0, C, k); tp = time.perf_counter() - t
                    e_ep = errs(h[-1][0], h[-1][1], me, Se); e_adf = errs(h[0][0], h[0][1], me, Se)
                    e_dg = errs(me, np.diag(np.diag(Se)), me, Se)
                    rows.append((R, k, sd_, e_ep, e_adf, e_dg))
                    print("R=%d k=%d sd=%-4g rep%d  %-9s %-24s %-24s %-24s %d  (exact %.1fs, EP %.2fs)" % (
                        R, k, sd_, rep, "", "%.4f %.4f %.4f" % e_ep, "%.4f %.4f %.4f" % e_adf,
                        "%.4f %.4f %.4f" % e_dg, len(h), te, tp), flush=True)
    # structure: one race, chain sites -> precision over x is tridiagonal in finishing order
    k = 6; m = rng.normal(0, 3, k); sd = np.full(k, 3.0); o = list(rng.permutation(k))
    mu0, S0, C = build(m, sd, [o]); L = ep(mu0, S0, C, k)[-1][2]
    Lx = np.linalg.inv(np.linalg.inv(L)[k:, k:])          # precision of x = s + eps (= eps block here, x = s+eps)
    T = np.eye(2 * k)[:k] + np.eye(2 * k)[k:]               # x = [I I] z
    Px = np.linalg.inv(T @ np.linalg.inv(L) @ T.T)[np.ix_(o, o)]
    band = np.abs(np.triu(Px, 2)).max() / np.abs(Px).max()
    print("precision of performances x in finishing order, max |entry| beyond the first off-diagonal (relative): %.2e" % band)
