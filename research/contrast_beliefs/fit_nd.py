"""Grid-free fitting of q(u) ∝ N(u; m, P^-1) prod_j Phi(a_j.u + b_j) in d dims (T0).

Expectations under p come from posterior samples (equal weights). The
normaliser and q-expectations come from self-normalised importance weights
on fixed proposal points V with log density lg (a broad Gaussian), so

    J = -mean_p log q~ + log sum_v exp(log q~(v) - lg(v)) - log M

equals KL(p || q) up to a constant. With prices F (functions of u, evaluated
at samples and at proposal points) an optional LAM * sum (logit error)^2
term matches q's prices to p's.
"""
import numpy as np
from scipy.special import log_ndtr, logit
from scipy.optimize import minimize
from scipy.stats import qmc, norm as _norm

def tri(d): return np.tril_indices(d)

def npar(d, r): return d + d * (d + 1) // 2 + r * (d + 1)

def unpack(th, d, r):
    T = tri(d); k = d * (d + 1) // 2
    m = th[:d]; L = np.zeros((d, d)); L[T] = th[d:d + k]
    L[np.diag_indices(d)] = np.exp(np.diag(L))
    A = th[d + k:d + k + r * d].reshape(r, d); b = th[d + k + r * d:]
    return m, L, A, b

def pack(m, L, A, b):
    d = len(m); D = L.copy(); D[np.diag_indices(d)] = np.log(np.diag(L))
    return np.concatenate([m, D[tri(d)], A.ravel(), b])

def logq_grad(th, d, r, U):
    """Unnormalised log q at rows of U and its gradient (rows x params)."""
    m, L, A, b = unpack(th, d, r)
    D = U - m; LD = D @ L
    z = U @ A.T + b; lz = log_ndtr(z)
    lam = np.exp(-0.5 * z ** 2 - 0.5 * np.log(2 * np.pi) - lz)
    lq = -0.5 * np.sum(LD ** 2, 1) + lz.sum(1)
    Gm = LD @ L.T
    GL = -D[:, :, None] * LD[:, None, :]
    di = np.arange(d); GL[:, di, di] *= np.diag(L)
    T = tri(d)
    parts = [Gm, GL[:, T[0], T[1]]]
    if r:
        parts += [(lam[:, :, None] * U[:, None, :]).reshape(len(U), -1), lam]
    return lq, np.hstack(parts)

def logq(th, d, r, U):
    m, L, A, b = unpack(th, d, r)
    LD = (U - m) @ L
    return -0.5 * np.sum(LD ** 2, 1) + log_ndtr(U @ A.T + b).sum(1)

def objective(th, d, r, Us, V, lg, Fs=None, Fv=None, lam_w=0.0, target=None):
    lqs, Gs = logq_grad(th, d, r, Us)
    lqv, Gv = logq_grad(th, d, r, V)
    lw = lqv - lg; mx = lw.max(); w = np.exp(lw - mx); Z = w.sum(); w /= Z
    J = -lqs.mean() + mx + np.log(Z / len(V))
    gbar = w @ Gv
    g = gbar - Gs.mean(0)
    if lam_w and Fv is not None:
        P = w @ Fv; Pc = np.clip(P, 1e-12, 1 - 1e-12)
        e = logit(Pc) - target
        J += lam_w * np.sum(e ** 2)
        dP = (Fv * w[:, None]).T @ Gv - np.outer(P, gbar)
        g += lam_w * 2 * (e / (Pc * (1 - Pc))) @ dP
    return J, g

def fit(th0, d, r, Us, V, lg, Fs=None, Fv=None, lam_w=0.0, maxiter=1000):
    target = None
    if lam_w:
        target = logit(np.clip(Fs.mean(0), 1e-12, 1 - 1e-12))
    res = minimize(objective, th0, args=(d, r, Us, V, lg, Fs, Fv, lam_w, target), jac=True,
                   method="L-BFGS-B", options=dict(maxiter=maxiter, gtol=1e-8, ftol=1e-12))
    return res.x, res.fun

def proposal(Us, M=2 ** 15, kappa=1.5, seed=0):
    """Fixed Sobol-normal points from N(mean_p, kappa^2 Cov_p) and their log density."""
    d = Us.shape[1]; mu = Us.mean(0); C = np.cov(Us.T) * kappa ** 2
    Lc = np.linalg.cholesky(C)
    Zs = _norm.ppf(np.clip(qmc.Sobol(d, scramble=True, seed=seed).random(M), 1e-12, 1 - 1e-12))
    V = mu + Zs @ Lc.T
    lg = -0.5 * np.sum(Zs ** 2, 1) - np.log(np.diag(Lc)).sum() - 0.5 * d * np.log(2 * np.pi)
    return V, lg

def q_weights(th, d, r, V, lg):
    lw = logq(th, d, r, V) - lg; w = np.exp(lw - lw.max()); return w / w.sum()

def ess(w): return float(1.0 / np.sum(w ** 2))

def moment_theta(Us, d, r):
    mu = Us.mean(0); P = np.linalg.inv(np.cov(Us.T))
    return pack(mu, np.linalg.cholesky(P), np.zeros((r, d)), np.zeros(r))
