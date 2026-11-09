"""Exact grid filter vs best Gaussian filter for a cycling-style schedule.

n = 4 riders, abilities s (higher is better), performance x = s + N(0,1).
Contrast coordinates u = Q's (Q orthonormal basis of the sum-zero space);
the likelihood of any race depends on u only, and with an isotropic prior
and drift the common mode is independent and uninformed, so the filter
lives on a 3-D grid. Each week each rider starts w.p. 1/2; that week's
starters are split into disjoint races of <= 3 (one race per rider).
Abilities drift by N(0, d^2) per week.
"""
import sys, json, numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import ndtr, log_ndtr
from scipy.ndimage import gaussian_filter

n = 4
Q = np.linalg.qr(np.vstack([np.ones(n), np.eye(n)[:-1]]).T)[0][:, 1:]   # n x 3, sum-zero basis
zq, wq = hermegauss(48); wq = wq / wq.sum()

def make_grid(half, G):
    ax = np.linspace(-half, half, G); h = ax[1] - ax[0]
    U = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    return ax, h, U

def order_lik(S, order):
    """P(x_o1 > x_o2 > ... | s) for k <= 3, rows of S are ability vectors."""
    k = len(order)
    if k == 2:
        a, b = order; return ndtr((S[:, a] - S[:, b]) / np.sqrt(2))
    a, b, c = order
    out = np.zeros(len(S))
    for z, w in zip(zq, wq):                        # x_b = s_b + z
        out += w * ndtr(S[:, a] - S[:, b] - z) * ndtr(S[:, b] + z - S[:, c])
    return out

def win_probs(S):
    """P(i wins a race of all n) for each row of S."""
    P = np.zeros((len(S), n))
    for z, w in zip(zq, wq):
        for i in range(n):
            lp = sum(log_ndtr(S[:, i] + z - S[:, j]) for j in range(n) if j != i)
            P[:, i] += w * np.exp(lp)
    return P

def gauss_on(U, mu, Sig, h):
    d = U - mu; Li = np.linalg.inv(Sig)
    lg = -0.5 * np.einsum("ij,jk,ik->i", d, Li, d)
    g = np.exp(lg - lg.max()); return g / (g.sum() * h ** 3)

def moments(p, U, h):
    w = p * h ** 3; mu = w @ U; d = U - mu
    return mu, (d * w[:, None]).T @ d

def kl(p, q, h):
    m = p > 0
    return float(np.sum(p[m] * (np.log(p[m]) - np.log(np.maximum(q[m], 1e-300)))) * h ** 3)

def kl_tilt(p, U, h, w):
    """KL(p || q_w), q_w = exact marginal of t = w'u times the
    moment-fitted Gaussian conditional of the orthogonal part given t."""
    w = w / np.linalg.norm(w)
    P = np.linalg.svd(np.eye(3) - np.outer(w, w))[0][:, :2]
    t = U @ w; v = U @ P; pw = p * h ** 3
    bw = 2.5 * h
    edges = np.arange(t.min() - bw / 2, t.max() + bw, bw); bins = len(edges) - 1
    bi = np.clip(np.digitize(t, edges) - 1, 0, bins - 1)
    pt = np.bincount(bi, weights=pw, minlength=bins) / bw
    centres = 0.5 * (edges[:-1] + edges[1:])
    pt_at = np.interp(t, centres, pt)
    X = np.column_stack([np.ones_like(t), t])
    B = np.linalg.solve((X * pw[:, None]).T @ X, (X * pw[:, None]).T @ v)
    r = v - X @ B; R = (r * pw[:, None]).T @ r
    lq = (np.log(np.maximum(pt_at, 1e-300)) - 0.5 * np.einsum("ij,jk,ik->i", r, np.linalg.inv(R), r)
          - 0.5 * np.log(np.linalg.det(2 * np.pi * R)))
    m = p > 0
    return float(np.sum(pw[m] * (np.log(p[m]) - lq[m])))

def skew_rank1(p, U, h):
    """Mardia b1 of the whitened density and the share of it held by the
    best rank-1 symmetric fit lambda v(x)v(x)v of the third cumulant."""
    mu, Sg = moments(p, U, h); Lw = np.linalg.inv(np.linalg.cholesky(Sg))
    Z = (U - mu) @ Lw.T; pw = p * h ** 3
    T = np.einsum("q,qi,qj,qk->ijk", pw, Z, Z, Z)
    b1 = float(np.sum(T ** 2)); best = 0.0
    rng = np.random.default_rng(0)
    for v in list(np.eye(3)) + list(rng.normal(size=(20, 3))):
        v = v / np.linalg.norm(v)
        for _ in range(200):
            g = np.einsum("ijk,j,k->i", T, v, v); nv = np.linalg.norm(g)
            if nv < 1e-15: break
            v = g / nv
        best = max(best, float(np.einsum("ijk,i,j,k->", T, v, v, v)) ** 2)
    return b1, best / b1 if b1 > 0 else 1.0

def run(sigma0, drift, weeks, seed, G=96):
    rng = np.random.default_rng(seed)
    half = 4.6 * sigma0 + 3 * drift * np.sqrt(weeks)
    ax, h, U = make_grid(half, G); S = U @ Q.T                  # grid abilities (common mode 0)
    sig_ax = None
    p = gauss_on(U, np.zeros(3), sigma0 ** 2 * np.eye(3), h)   # exact belief
    mu, Sig = np.zeros(3), sigma0 ** 2 * np.eye(3)                # Gaussian filter
    s_true = rng.normal(0, sigma0, n)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    log = []; ll_exact = ll_gauss = 0.0; nraces = 0
    for wk in range(1, weeks + 1):
        if wk > 1 and drift > 0:
            s_true += rng.normal(0, drift, n)
            p = gaussian_filter(p.reshape(G, G, G), drift / h, mode="constant", truncate=5).ravel()
            p /= p.sum() * h ** 3
            Sig = Sig + drift ** 2 * np.eye(3)
        runners = [i for i in range(n) if rng.random() < 0.5]
        rng.shuffle(runners)
        races = [runners] if len(runners) <= 3 else [runners[:2], runners[2:]]
        for race in races:
            if len(race) < 2: continue
            x = s_true[race] + rng.normal(size=len(race))
            order = [race[i] for i in np.argsort(-x)]
            L = order_lik(S, order)
            g = gauss_on(U, mu, Sig, h)
            pe, pg = float(np.sum(p * L) * h ** 3), float(np.sum(g * L) * h ** 3)
            ll_exact += np.log(pe); ll_gauss += np.log(pg); nraces += 1
            p = p * L / pe
            mu, Sig = moments(g * L / pg, U, h)
        if wk in (1, 2, 3, 5, 10, 20, 40, 80) or wk == weeks:
            me, Se = moments(p, U, h)
            k_shape = kl(p, gauss_on(U, me, Se, h), h)
            k_filter = kl(p, gauss_on(U, mu, Sig, h), h)
            b1, r1 = skew_rank1(p, U, h)
            wp_e = (p * h ** 3) @ win_probs(S)
            g = gauss_on(U, mu, Sig, h); wp_g = (g * h ** 3) @ win_probs(S)
            log.append(dict(week=wk, races=nraces, kl_shape=k_shape, mardia_b1=b1, rank1_share=r1, kl_gauss_filter=k_filter,
                            post_sd=float(np.sqrt(np.trace(Se) / 3)),
                            win_abs=float(np.abs(wp_e - wp_g).max()),
                            win_rel=float((np.abs(wp_e - wp_g) / wp_e).max()),
                            dll=float(ll_exact - ll_gauss)))
    return log

if __name__ == "__main__":
    sigma0, drift, weeks = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    seeds = [int(s) for s in sys.argv[4].split(",")]
    out = {s: run(sigma0, drift, weeks, s) for s in seeds}
    print(json.dumps(dict(sigma0=sigma0, drift=drift, weeks=weeks, runs=out)))
