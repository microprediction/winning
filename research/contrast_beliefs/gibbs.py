"""Exact posterior samples of abilities given finishing orders (T0 reference).

Model: s_i ~ N(0, sigma0^2) iid, performance x = s_i + N(0, 1) per runner per
race, observed finishing orders. Data-augmentation Gibbs with C parallel
chains: x | s, order is a chain of truncated normals (update odd then even
finishing places, each between its neighbours), s | x is Gaussian and
independent across riders. A rider-shift move then moves s_i and all of
rider i's performances by a common delta (x - s unchanged), drawn from the
prior restricted to keep every order intact; this fixes the slow mixing of
plain data augmentation under vague priors.
"""
import numpy as np
from scipy.special import ndtr, ndtri

def _tn(mu, lo, hi, rng):
    """N(mu, 1) truncated to (lo, hi), elementwise, stable in both tails."""
    a, b = lo - mu, hi - mu
    flip = a > 0                                     # sample in the lower tail, where ndtr is accurate
    a2, b2 = np.where(flip, -b, a), np.where(flip, -a, b)
    pa, pb = ndtr(a2), ndtr(b2)
    u = pa + rng.random(mu.shape) * (pb - pa)
    z = ndtri(np.clip(u, 1e-300, 1 - 1e-16))
    z = np.clip(z, a2, b2)
    return mu + np.where(flip, -z, z)

def sample(n, orders, sigma0, rng, chains=2000, burn=1500, keep=25, thin=10):
    """Returns S (keep * chains, n) posterior draws and split R-hat on contrasts."""
    R = len(orders); K = max(len(o) for o in orders)
    idx = np.full((R, K), -1)
    for r, o in enumerate(orders): idx[r, :len(o)] = o
    k = np.array([len(o) for o in orders])
    valid = idx >= 0
    onehot = np.zeros((R, K, n))
    for r in range(R):
        for t in range(k[r]): onehot[r, t, idx[r, t]] = 1.0
    count = onehot.sum((0, 1))
    where = [[(r, t) for r in range(R) for t in range(k[r]) if idx[r, t] == i] for i in range(n)]
    prec = 1.0 / sigma0 ** 2 + count
    s = rng.normal(0, sigma0, (chains, n))           # overdispersed: prior draws
    # initial x consistent with each order: decreasing ladder
    X = np.where(valid, -np.arange(K)[None, :] * 1.0, 0.0)[None].repeat(chains, 0)
    ii = np.where(valid, idx, 0)
    out = []
    for it in range(burn + keep * thin):
        mu = s[:, ii]                                # chains x R x K
        for parity in (0, 1):
            t = np.arange(parity, K, 2)
            up = np.concatenate([np.full((chains, R, 1), np.inf), X[:, :, :-1]], 2)[:, :, t]
            dn = np.concatenate([X[:, :, 1:], np.full((chains, R, 1), -np.inf)], 2)[:, :, t]
            last = (t[None, :] >= (k[:, None] - 1))  # bottom finisher has no lower neighbour
            dn = np.where(last[None], -np.inf, dn)
            new = _tn(mu[:, :, t], dn, up, rng)
            X[:, :, t] = np.where(valid[None, :, t], new, X[:, :, t])
        tot = np.einsum("crk,rkn->cn", X, onehot)
        s = tot / prec + rng.normal(size=(chains, n)) / np.sqrt(prec)
        for i in range(n):                           # rider-shift move
            if not where[i]: continue
            rs = np.array([w[0] for w in where[i]]); ts = np.array([w[1] for w in where[i]])
            xi = X[:, rs, ts]
            upper = np.where(ts > 0, X[:, rs, np.maximum(ts - 1, 0)], np.inf)
            lower = np.where(ts < k[rs] - 1, X[:, rs, np.minimum(ts + 1, K - 1)], -np.inf)
            dlo, dhi = (lower - xi).max(1), (upper - xi).min(1)
            new = sigma0 * _tn(np.zeros(chains), (s[:, i] + dlo) / sigma0, (s[:, i] + dhi) / sigma0, rng)
            d = new - s[:, i]
            s[:, i] = new; X[:, rs, ts] = xi + d[:, None]
        if it >= burn and (it - burn) % thin == 0:
            out.append(s.copy())
    S = np.stack(out)                                # keep x chains x n
    return S.reshape(-1, n), S

def split_rhat(S, Q):
    """Max split R-hat over contrast coordinates; S is keep x chains x n."""
    U = S @ Q                                        # keep x chains x d
    h = U.shape[0] // 2
    parts = np.concatenate([U[:h], U[h:2 * h]], 1)   # h x 2C x d
    W = parts.var(0, ddof=1).mean(0)
    B = h * parts.mean(0).var(0, ddof=1)
    return float(np.sqrt(((h - 1) / h * W + B / h) / W).max())
