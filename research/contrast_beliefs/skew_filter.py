"""Gaussian x r probit factors as a closed belief family, on the cycling grid.

Belief q(u) proportional to N(u; m, P^-1) * prod_j Phi(a_j'u + b_j) in the
3-D contrast space (r = 0 is the Gaussian filter, r = 1 the skew-normal).
After drift and each race the grid density is projected back into the family
by KL(p || q) minimisation (assumed-density filtering), so every step is the
best member of the family, as the moment-matched Gaussian is for r = 0.
Drift is applied on the grid then re-projected, which is exact for r <= 1 in
principle (skew-normal is closed under Gaussian convolution) but approximate
for r >= 2.
"""
import sys, json, numpy as np
from scipy.special import log_ndtr
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter
from cycling_grid import n, Q, make_grid, order_lik, win_probs, gauss_on, moments, kl

TRI = np.tril_indices(3)

def unpack(th, r):
    m = th[:3]; L = np.zeros((3, 3)); L[TRI] = th[3:9]
    L[np.diag_indices(3)] = np.exp(np.diag(L))
    A = th[9:9 + 3 * r].reshape(r, 3); b = th[9 + 3 * r:9 + 4 * r]
    return m, L, A, b

def logq_parts(th, r, U):
    m, L, A, b = unpack(th, r)
    d = U - m; Ld = d @ L
    z = U @ A.T + b; lz = log_ndtr(z)
    lam = np.exp(-0.5 * z ** 2 - 0.5 * np.log(2 * np.pi) - lz)
    return m, L, d, Ld, -0.5 * np.sum(Ld ** 2, 1) + lz.sum(1), lam

def density(th, r, U, h):
    lq = logq_parts(th, r, U)[4]; q = np.exp(lq - lq.max())
    return q / (q.sum() * h ** 3)

def project(p, U, h, r, th0):
    """argmin_theta KL(p || q_theta) on the grid; returns theta, q."""
    pw = p * h ** 3
    def f(th):
        m, L, d, Ld, lq, lam = logq_parts(th, r, U)
        mx = lq.max(); qw = np.exp(lq - mx); Z = qw.sum(); qw /= Z
        J = -pw @ lq + mx + np.log(Z * h ** 3)
        g = np.zeros_like(th)
        w = qw - pw                                   # grad = E_q - E_p of d logq / d theta
        g[:3] = (w @ Ld) @ L.T
        GL = -(d * w[:, None]).T @ Ld                 # d/dL of -1/2|L'd|^2 is -d d'L
        GL[np.diag_indices(3)] *= np.diag(L)
        g[3:9] = GL[TRI]
        if r:
            g[9:9 + 3 * r] = ((lam * w[:, None]).T @ U).ravel()
            g[9 + 3 * r:] = w @ lam
        return J, g
    res = minimize(f, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=500, gtol=1e-9, ftol=1e-13))
    return res.x, density(res.x, r, U, h)

def theta_gauss(mu, Sig, r, rng):
    L = np.linalg.cholesky(np.linalg.inv(Sig)); D = L.copy(); D[np.diag_indices(3)] = np.log(np.diag(L))
    return np.concatenate([mu, D[TRI], 0.05 * rng.normal(size=3 * r), np.zeros(r)])

def run(sigma0, drift, weeks, seed, rs=(0, 1, 2), G=96):
    rng = np.random.default_rng(seed)
    half = 4.6 * sigma0 + 3 * drift * np.sqrt(weeks)
    ax, h, U = make_grid(half, G); S = U @ Q.T
    p = gauss_on(U, np.zeros(3), sigma0 ** 2 * np.eye(3), h)
    init = np.random.default_rng(1000 + seed)
    th = {r: theta_gauss(np.zeros(3), sigma0 ** 2 * np.eye(3), r, init) for r in rs}
    q = {r: p.copy() for r in rs}
    ll = {r: 0.0 for r in rs}; ll_exact = 0.0
    s_true = rng.normal(0, sigma0, n)
    log = []; nraces = 0; WP = win_probs(S)

    def blur(x):
        x = gaussian_filter(x.reshape(G, G, G), drift / h, mode="constant", truncate=5).ravel()
        return x / (x.sum() * h ** 3)

    for wk in range(1, weeks + 1):
        if wk > 1 and drift > 0:
            s_true += rng.normal(0, drift, n)
            p = blur(p)
            q = {r: blur(q[r]) for r in rs}
        runners = [i for i in range(n) if rng.random() < 0.5]
        rng.shuffle(runners)
        races = [runners] if len(runners) <= 3 else [runners[:2], runners[2:]]
        for race in races:
            if len(race) < 2: continue
            x = s_true[race] + rng.normal(size=len(race))
            order = [race[i] for i in np.argsort(-x)]
            L = order_lik(S, order)
            pe = float(np.sum(p * L) * h ** 3); ll_exact += np.log(pe); p = p * L / pe
            for r in rs:
                pr = float(np.sum(q[r] * L) * h ** 3); ll[r] += np.log(pr)
                th[r], q[r] = project(q[r] * L / pr, U, h, r, th[r])
            nraces += 1
        if wk in (1, 2, 3, 5, 10, 20, 40, 80) or wk == weeks:
            wp_e = (p * h ** 3) @ WP
            row = dict(week=wk, races=nraces)
            for r in rs:
                # irreducible: best family member for the exact posterior
                _, qbest = project(p, U, h, r, th[r])
                wp = (q[r] * h ** 3) @ WP
                row[f"r{r}"] = dict(kl_filter=kl(p, q[r], h), kl_best=kl(p, qbest, h),
                                    win_abs=float(np.abs(wp_e - wp).max()),
                                    win_rel=float((np.abs(wp_e - wp) / wp_e).max()),
                                    dll=float(ll_exact - ll[r]))
            log.append(row)
            print(json.dumps(dict(seed=seed, **row)), file=sys.stderr, flush=True)
    return log

if __name__ == "__main__":
    sigma0, drift, weeks = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    seeds = [int(s) for s in sys.argv[4].split(",")]
    out = {s: run(sigma0, drift, weeks, s) for s in seeds}
    print(json.dumps(dict(sigma0=sigma0, drift=drift, weeks=weeks, runs=out)))
