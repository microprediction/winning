import sys, time, numpy as np
sys.path.insert(0, "research/contrast_beliefs")
from tmvn import race_posterior
from winning.ratings.full import update_winner_full, update_order_full
fn = {"winner": update_winner_full, "order": update_order_full}
rng = np.random.default_rng(7)
for K in (4, 6, 8):
    for sd in (1.0, 3.0, 10.0):
        B = rng.normal(0, 0.5, (K, 2)) * sd
        S = B @ B.T + np.diag(sd ** 2 * rng.uniform(0.3, 1.0, K)); m = rng.normal(0, sd, K)
        V = (0.6 * (-1.0) ** np.arange(K))[:, None]; L = np.linalg.cholesky(S)
        x0 = m + rng.normal(size=K) @ L.T + rng.normal(size=1) @ V.T + rng.normal(size=K)
        evs = {"winner": int(np.argmax(x0)), "order": list(map(int, np.argsort(-x0)))}
        for kind in ("winner",) + (("order",) if K <= 6 else ()):
            ev = evs[kind]; kept = []; N = 0
            while N < 20_000_000 and sum(len(a) for a in kept) < 400_000:
                s = m + rng.normal(size=(500_000, K)) @ L.T
                x = s + rng.normal(size=(500_000, 1)) @ V.T + rng.normal(size=(500_000, K))
                keep = x.argmax(1) == ev if kind == "winner" else (np.argsort(-x, 1) == np.asarray(ev)).all(1)
                kept.append(s[keep]); N += 500_000
            sk = np.concatenate(kept); n = len(sk); mc_v = sk.var(0, ddof=1)
            t = time.perf_counter(); mt, St, _ = race_posterior(m, S, V, ev, kind); te = time.perf_counter() - t
            t = time.perf_counter(); _, Sa, _ = fn[kind](m, S, ev, V=V); ta = time.perf_counter() - t
            print("K=%d sd=%-4g %-6s n=%7d se=%.4f | exact var %.4f mean/sd %.4f %.2fs | algo var %.4f %.2fs"
                  % (K, sd, kind, n, np.sqrt(2 / n), (np.abs(np.diag(St) - mc_v) / mc_v).max(),
                     (np.abs(mt - sk.mean(0)) / np.sqrt(mc_v)).max(), te, (np.abs(np.diag(Sa) - mc_v) / mc_v).max(), ta), flush=True)
