"""Does the projection objective, not the family, cause the price errors?

For the exact static posterior (ep_grid.py schedules, 40 weeks), fit
Gaussian x r probit factors two ways: KL(p || q) alone, and KL plus
LAM x sum of squared log-odds errors of the win probabilities in every
sub-race (all 4, all triples, all pairs; 28 prices). Report KL and the
worst relative and log-odds price errors of each fit.
"""
import sys, json, itertools, numpy as np
from scipy.special import log_ndtr, logit
from scipy.optimize import minimize
from cycling_grid import n, Q, make_grid, order_lik, gauss_on, kl, zq, wq
from skew_filter import project, theta_gauss, logq_parts, unpack, TRI, density
from ep_grid import schedule, norm

def price_matrix(S):
    """Columns: P(i wins | s) for each sub-race of size >= 2 and each member i."""
    cols = []
    for k in (4, 3, 2):
        for sub in itertools.combinations(range(n), k):
            P = np.zeros((len(S), k))
            for z, w in zip(zq, wq):
                for a, i in enumerate(sub):
                    P[:, a] += w * np.exp(sum(log_ndtr(S[:, i] + z - S[:, j]) for j in sub if j != i))
            cols.append(P)
    return np.hstack(cols)

def point_grads(th, r, U):
    m, L, d, Ld, lq, lam = logq_parts(th, r, U)
    Gm = Ld @ L.T
    GL = -np.einsum("ni,nj->nij", d, Ld @ np.eye(3))
    GL = -d[:, :, None] * Ld[:, None, :]
    GL[:, [0, 1, 2], [0, 1, 2]] *= np.diag(L)
    parts = [Gm, GL[:, TRI[0], TRI[1]]]
    if r:
        parts += [(lam[:, :, None] * U[:, None, :]).reshape(len(U), -1), lam]
    return lq, np.hstack(parts)

def fit_logodds(p, U, h, r, th0, WPall, lam_w):
    pw = p * h ** 3; target = logit(np.clip(pw @ WPall, 1e-12, 1 - 1e-12))
    def f(th):
        lq, G = point_grads(th, r, U)
        mx = lq.max(); qw = np.exp(lq - mx); Z = qw.sum(); qw /= Z
        J = -pw @ lq + mx + np.log(Z * h ** 3)
        gbar = qw @ G
        g = gbar - pw @ G
        P = qw @ WPall; Pc = np.clip(P, 1e-12, 1 - 1e-12)
        e = logit(Pc) - target
        J += lam_w * np.sum(e ** 2)
        dP = (WPall * qw[:, None]).T @ G - np.outer(P, gbar)       # (prices x params)
        g += lam_w * 2 * (e / (Pc * (1 - Pc))) @ dP
        return J, g
    res = minimize(f, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=1000, gtol=1e-9, ftol=1e-14))
    return res.x, density(res.x, r, U, h)

def report(p, q, h, WPall):
    pe, pq = (p * h ** 3) @ WPall, (q * h ** 3) @ WPall
    return dict(kl=kl(p, q, h), rel=float(np.abs(pq / pe - 1).max()),
                lo=float(np.abs(logit(pq) - logit(pe)).max()))

if __name__ == "__main__":
    sigma0, seed, lam_w = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
    G = 96; ax, h, U = make_grid(4.6 * sigma0, G); S = U @ Q.T
    WPall = price_matrix(S)
    lp = np.log(gauss_on(U, np.zeros(3), sigma0 ** 2 * np.eye(3), h))
    p = norm(lp + sum(np.log(np.maximum(order_lik(S, o), 1e-300)) for o in schedule(sigma0, 40, seed)), h)
    out = dict(sigma0=sigma0, seed=seed, lam=lam_w)
    for r in (0, 1, 2):
        th0 = theta_gauss(np.zeros(3), sigma0 ** 2 * np.eye(3), r, np.random.default_rng(1000 + seed))
        thk, qk = project(p, U, h, r, th0)
        thl, ql = fit_logodds(p, U, h, r, thk, WPall, lam_w)
        out[f"r{r}"] = dict(kl_fit=report(p, qk, h, WPall), logodds_fit=report(p, ql, h, WPall))
        print(json.dumps({**out, "r": r}), file=sys.stderr, flush=True)
    print(json.dumps(out))
