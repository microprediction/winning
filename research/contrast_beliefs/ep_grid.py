"""EP with the probit-factor family on the cycling grid, static abilities.

The fixed-lag test showed the filter's gap without drift is error from the
earliest races frozen into the belief. EP revisits every race: q = prior x
prod_r t_r, with each site t_r = q_new / cavity held as a grid log-function;
q_new is the KL projection of cavity x exact race likelihood into
Gaussian x r probit factors. Sweep 1 with no damping is the filter
(skew_filter.py, drift 0); later sweeps are damped by DAMP in log-space.
Races, schedules and outcomes are those of skew_filter.py at drift 0.
"""
import sys, json, numpy as np
from cycling_grid import n, Q, make_grid, order_lik, win_probs, gauss_on, kl
from skew_filter import project, theta_gauss, logq_parts

DAMP = 0.5

def schedule(sigma0, weeks, seed):
    rng = np.random.default_rng(seed)               # same draw sequence as skew_filter.run at drift 0
    s_true = rng.normal(0, sigma0, n); orders = []
    for wk in range(1, weeks + 1):
        runners = [i for i in range(n) if rng.random() < 0.5]
        rng.shuffle(runners)
        races = [runners] if len(runners) <= 3 else [runners[:2], runners[2:]]
        for race in races:
            if len(race) < 2: continue
            x = s_true[race] + rng.normal(size=len(race))
            orders.append([race[i] for i in np.argsort(-x)])
    return orders

def norm(lx, h):
    x = np.exp(lx - lx.max()); return x / (x.sum() * h ** 3)

def run(sigma0, weeks, seed, r, sweeps=6, G=96):
    half = 4.6 * sigma0
    ax, h, U = make_grid(half, G); S = U @ Q.T; WP = win_probs(S)
    orders = schedule(sigma0, weeks, seed)
    logL = [np.log(np.maximum(order_lik(S, o), 1e-300)) for o in orders]
    lprior = np.log(gauss_on(U, np.zeros(3), sigma0 ** 2 * np.eye(3), h))
    p = norm(lprior + sum(logL), h)                  # exact posterior after all races
    wp_e = (p * h ** 3) @ WP
    th = theta_gauss(np.zeros(3), sigma0 ** 2 * np.eye(3), r, np.random.default_rng(1000 + seed))
    th_best, qbest = project(p, U, h, r, th)
    out = dict(seed=seed, r=r, races=len(orders), kl_best=kl(p, qbest, h), sweeps=[])
    lsite = [np.zeros_like(lprior) for _ in orders]
    lq = lprior.copy()
    for sw in range(1, sweeps + 1):
        d = 1.0 if sw == 1 else DAMP
        for i in range(len(orders)):
            lcav = lq - lsite[i]
            th, qn = project(norm(lcav + logL[i], h), U, h, r, th)
            lqn = logq_parts(th, r, U)[4]
            new = (1 - d) * lsite[i] + d * (lqn - lcav)
            lq = lcav + new; lsite[i] = new
        q = norm(lq, h)
        wp = (q * h ** 3) @ WP
        row = dict(sweep=sw, kl=kl(p, q, h), win_abs=float(np.abs(wp_e - wp).max()),
                   win_rel=float((np.abs(wp_e - wp) / wp_e).max()))
        out["sweeps"].append(row)
        print(json.dumps(dict(seed=seed, r=r, kl_best=out["kl_best"], **row)), file=sys.stderr, flush=True)
    return out

if __name__ == "__main__":
    sigma0, weeks, seed, r = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    print(json.dumps(dict(sigma0=sigma0, weeks=weeks, **run(sigma0, weeks, seed, r))))
