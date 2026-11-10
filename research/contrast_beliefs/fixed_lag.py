"""Fixed-lag re-projection for the probit-factor belief (skew_filter.py).

Is the r = 2 filter's gap to the exact posterior (week 40: 0.007-0.12 KL,
against 0.001-0.003 for the best family member) error carried forward from
early projections? Keep an anchor belief in the family plus the exact grid
likelihoods of the last W races (and the drift steps between them); after
each race project anchor x window, and when the window overflows fold its
oldest race into the anchor by one projection. W = 0 is skew_filter.py.
"""
import sys, json, numpy as np
from scipy.ndimage import gaussian_filter
from cycling_grid import n, Q, make_grid, order_lik, win_probs, gauss_on, kl
from skew_filter import project, theta_gauss

def run(sigma0, drift, weeks, seed, W, rs=(0, 1, 2), G=96):
    rng = np.random.default_rng(seed)                 # same schedule and outcomes as skew_filter.py
    half = 4.6 * sigma0 + 3 * drift * np.sqrt(weeks)
    ax, h, U = make_grid(half, G); S = U @ Q.T
    p = gauss_on(U, np.zeros(3), sigma0 ** 2 * np.eye(3), h)
    init = np.random.default_rng(1000 + seed)
    th = {r: theta_gauss(np.zeros(3), sigma0 ** 2 * np.eye(3), r, init) for r in rs}
    anchor = {r: (th[r].copy(), p.copy()) for r in rs}
    q = {r: p.copy() for r in rs}
    window = []                                       # list of races, each a list of events ("d",) or ("L", array)
    pending = []                                      # drift steps since the last race
    s_true = rng.normal(0, sigma0, n)
    log = []; nraces = 0; WP = win_probs(S)

    def blur(x):
        x = gaussian_filter(x.reshape(G, G, G), drift / h, mode="constant", truncate=5).ravel()
        return x / (x.sum() * h ** 3)

    def apply(x, events):
        for e in events:
            x = blur(x) if e[0] == "d" else x * e[1]
            x = x / (x.sum() * h ** 3)
        return x

    for wk in range(1, weeks + 1):
        if wk > 1 and drift > 0:
            s_true += rng.normal(0, drift, n)
            p = blur(p); pending.append(("d",))
        runners = [i for i in range(n) if rng.random() < 0.5]
        rng.shuffle(runners)
        races = [runners] if len(runners) <= 3 else [runners[:2], runners[2:]]
        for race in races:
            if len(race) < 2: continue
            x = s_true[race] + rng.normal(size=len(race))
            order = [race[i] for i in np.argsort(-x)]
            L = order_lik(S, order)
            p = p * L / (np.sum(p * L) * h ** 3)
            window.append(pending + [("L", L)]); pending = []
            for r in rs:
                if len(window) > W:                   # fold the oldest race into the anchor
                    t0, a0 = anchor[r]
                    anchor[r] = project(apply(a0, window[0]), U, h, r, t0)
                if W:
                    t0, a0 = anchor[r]
                    th[r], q[r] = project(apply(a0, [e for ev in window[-W:] for e in ev]), U, h, r, th[r])
                else:
                    th[r], q[r] = anchor[r]
            if len(window) > W: window.pop(0)
            nraces += 1
        if wk in (1, 2, 3, 5, 10, 20, 40, 80) or wk == weeks:
            # beliefs at checkpoint include drift since the last race
            wp_e = (p * h ** 3) @ WP
            row = dict(week=wk, races=nraces, W=W)
            for r in rs:
                qq = apply(q[r], pending)
                wp = (qq * h ** 3) @ WP
                row[f"r{r}"] = dict(kl_filter=kl(p, qq, h), win_abs=float(np.abs(wp_e - wp).max()),
                                    win_rel=float((np.abs(wp_e - wp) / wp_e).max()))
            log.append(row)
            print(json.dumps(dict(seed=seed, **row)), file=sys.stderr, flush=True)
    return log

if __name__ == "__main__":
    sigma0, drift, weeks, W = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[5])
    seeds = [int(s) for s in sys.argv[4].split(",")]
    out = {s: run(sigma0, drift, weeks, s, W) for s in seeds}
    print(json.dumps(dict(sigma0=sigma0, drift=drift, weeks=weeks, W=W, runs=out)))
