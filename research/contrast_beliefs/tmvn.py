"""Posterior moments of s under a Gaussian race, by truncated-MVN moments
of the k-1 contrasts (Tallis; Manjunath & Wilhelmy 2012, lower bounds only)."""
import numpy as np
from scipy.stats import multivariate_normal as mvn, norm

KW = dict(abseps=1e-12, releps=1e-10, maxpts=2_000_000)

def surv(mu, C):
    """P(Z > 0) for Z ~ N(mu, C), any dim (0 -> 1)."""
    d = len(mu)
    if d == 0: return 1.0
    if d == 1: return float(norm.sf(0.0, loc=mu[0], scale=np.sqrt(C[0, 0])))
    return float(mvn.cdf(np.zeros(d), mean=-mu, cov=C, **KW))

def tmvn_moments(mu, Sig):
    """Mean and covariance of Y ~ N(mu, Sig) given Y > 0."""
    d = len(mu); a = -mu                     # Z = Y - mu > a
    alpha = surv(mu, Sig)
    F1 = np.zeros(d); F2 = np.zeros((d, d))
    for k in range(d):
        o = [j for j in range(d) if j != k]
        cm = Sig[o, k] / Sig[k, k] * a[k]; cC = Sig[np.ix_(o, o)] - np.outer(Sig[o, k], Sig[k, o]) / Sig[k, k]
        F1[k] = norm.pdf(a[k], scale=np.sqrt(Sig[k, k])) * surv(-(a[o] - cm), cC) / alpha
        for q in range(d):
            if q == k: continue
            kq = [k, q]; o2 = [j for j in range(d) if j not in kq]
            Skq = Sig[np.ix_(kq, kq)]
            dens = mvn(mean=np.zeros(2), cov=Skq).pdf(a[kq])
            if o2:
                Bm = Sig[np.ix_(o2, kq)] @ np.linalg.inv(Skq)
                cm2 = Bm @ a[kq]; cC2 = Sig[np.ix_(o2, o2)] - Bm @ Sig[np.ix_(kq, o2)]
                dens *= surv(-(a[o2] - cm2), cC2)
            F2[k, q] = dens / alpha
    EZ = Sig @ F1
    M2 = Sig.copy()
    for i in range(d):
        for j in range(d):
            t = sum(Sig[i, k] * Sig[j, k] * a[k] * F1[k] / Sig[k, k] for k in range(d))
            t += sum(Sig[i, k] * sum((Sig[j, q] - Sig[k, q] * Sig[j, k] / Sig[k, k]) * F2[k, q]
                                     for q in range(d) if q != k) for k in range(d))
            M2[i, j] += t
    return mu + EZ, M2 - np.outer(EZ, EZ), alpha

def race_posterior(m, S, V, event, kind, beta2=1.0):
    """max-wins; event: winner index or descending order."""
    k = len(m)
    Sx = S + V @ V.T + beta2 * np.eye(k)
    if kind == "winner":
        rows = [j for j in range(k) if j != event]
        C = np.zeros((k - 1, k)); C[:, event] = 1; C[np.arange(k - 1), rows] = -1
    else:
        C = np.zeros((k - 1, k))
        for i in range(k - 1): C[i, event[i]] = 1; C[i, event[i + 1]] = -1
    muy = C @ m; Sy = C @ Sx @ C.T
    Ey, Cy, alpha = tmvn_moments(muy, Sy)
    K = S @ C.T @ np.linalg.inv(Sy)
    return m + K @ (Ey - muy), S - K @ Sy @ K.T + K @ Cy @ K.T, alpha
