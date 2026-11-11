"""Seed 3 stalls for every r. Is the family's KL optimum on the exact
posterior far better than the warm-started fit finds? Fit the exact static
posterior from many starts: the Gaussian start used so far, factors on each
pair of rider contrasts Q'(e_i - e_j) (a natural choice: each race's factors
live on such contrasts) at a few scales, and random directions.
"""
import sys, json, itertools, numpy as np
from cycling_grid import n, Q, make_grid, order_lik, gauss_on, kl
from skew_filter import project, theta_gauss, density
from ep_grid import schedule, norm

def starts(th_g, r, sigma0, rng, n_rand=8):
    dirs = [Q.T @ (np.eye(n)[i] - np.eye(n)[j]) for i in range(n) for j in range(n) if i != j]
    out = [("gauss", th_g)]
    combos = list(itertools.combinations(range(len(dirs)), r))
    if len(combos) > 30:
        combos = [combos[i] for i in rng.choice(len(combos), 30, replace=False)]
    for combo in combos:
        for kappa in (0.5, 2.0):
            th = th_g.copy()
            for j, c in enumerate(combo):
                th[9 + 3 * j:12 + 3 * j] = kappa * dirs[c] / sigma0
            out.append((f"pair{combo}k{kappa}", th))
    for t in range(n_rand):
        th = th_g.copy(); th[9:9 + 3 * r] = rng.normal(size=3 * r) * 2 / sigma0
        out.append((f"rand{t}", th))
    return out

if __name__ == "__main__":
    sigma0, seed, r, stride = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), 2
    G = 96; ax, h, U = make_grid(4.6 * sigma0, G); S = U @ Q.T
    idx = np.arange(G)[::stride]
    flat = np.arange(G ** 3).reshape(G, G, G)[np.ix_(idx, idx, idx)].ravel()
    Us, hs = U[flat], h * stride
    lp = np.log(gauss_on(U, np.zeros(3), sigma0 ** 2 * np.eye(3), h))
    p = norm(lp + sum(np.log(np.maximum(order_lik(S, o), 1e-300)) for o in schedule(sigma0, 40, seed)), h)
    ps = p[flat] / (p[flat].sum() * hs ** 3)
    th_g, _ = project(ps, Us, hs, 0, theta_gauss(np.zeros(3), sigma0 ** 2 * np.eye(3), 0, np.random.default_rng(0)))
    th_g = np.concatenate([th_g, np.zeros(4 * r)])
    res = []
    for name, th0 in starts(th_g, r, sigma0, np.random.default_rng(seed)):
        th, _ = project(ps, Us, hs, r, th0)
        res.append((kl(p, density(th, r, U, h), h), name))
    res.sort()
    print(json.dumps(dict(seed=seed, r=r, best=res[:5], gauss_start=[x for x in res if x[1] == "gauss"],
                          spread=[res[0][0], float(np.median([x[0] for x in res])), res[-1][0]])))
