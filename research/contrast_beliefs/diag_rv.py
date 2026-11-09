import sys, numpy as np
from winning.ratings.verify.core import Context
from winning.ratings import nway, full
from winning.ratings.full import update_winner_full, update_order_full

ctx = Context("referee.full_covariance", "full")
rng0 = ctx.rng("belief"); K = 4
cells = {}
for sd in (1.0, 3.0, 10.0):
    B = rng0.normal(0, 0.5, (K, 2)) * sd
    S = B @ B.T + np.diag(sd ** 2 * rng0.uniform(0.3, 1.0, K))
    m = rng0.normal(0, sd, K)
    cells[sd] = (m, S)
sd = 3.0; m, S = cells[sd]
V = (0.6 * (-1.0) ** np.arange(K))[:, None]
L = np.linalg.cholesky(S)
r = ctx.rng(f"{sd}:event")
x0 = m + r.normal(size=K) @ L.T + r.normal(size=1) @ V.T + r.normal(size=K)
ev = {"winner": int(np.argmax(x0)), "order": list(map(int, np.argsort(-x0)))}
# big reference
rng = np.random.default_rng(12345); NN = int(sys.argv[1]) if len(sys.argv) > 1 else 16_000_000
acc = {"winner": [], "order": []}
done = 0
while done < NN:
    Mc = 500_000
    s = m + rng.normal(size=(Mc, K)) @ L.T
    x = s + rng.normal(size=(Mc, 1)) @ V.T + rng.normal(size=(Mc, K))
    acc["winner"].append(s[x.argmax(1) == ev["winner"]])
    acc["order"].append(s[(np.argsort(-x, 1) == np.asarray(ev["order"])).all(1)])
    done += Mc
ref = {k: np.cov(np.concatenate(v).T, ddof=1) for k, v in acc.items()}
nacc = {k: sum(len(a) for a in v) for k, v in acc.items()}
print("accepted", nacc, "se_v", {k: np.sqrt(2 / n) for k, n in nacc.items()})
fn = {"winner": update_winner_full, "order": update_order_full}
def err(kind, **kw):
    _, SS, _ = fn[kind](m, S, ev[kind], V=V, **kw)
    return float((np.abs(np.diag(SS) - np.diag(ref[kind])) / np.diag(ref[kind])).max())
canon = nway._canonical_loadings
for kind in ("winner", "order"):
    print(kind, "canonical", {nl: round(err(kind, nodes_log2=nl), 4) for nl in (10, 11, 12, 13)})
    # random orientations of the same factor law, as before #130
    es = []
    for seed in range(12):
        Q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(4, 4)))
        nway._canonical_loadings = lambda Va, Q=Q: (lambda C: C @ Q[:C.shape[1], :C.shape[1]] if C.shape[1] == 4 else C @ np.linalg.qr(Q[:C.shape[1], :C.shape[1]])[0])(canon(Va))
        es.append(err(kind, nodes_log2=10))
    nway._canonical_loadings = canon
    print(kind, "random rotations @2^10: median %.4f max %.4f" % (np.median(es), max(es)), np.round(es, 4))
import time
for nl in (11, 12):
    for kind in ("winner", "order"):
        es = []
        for seed in range(12):
            Q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(4, 4)))
            nway._canonical_loadings = lambda Va, Q=Q: (lambda C: C @ Q if C.shape[1] == 4 else C)(canon(Va))
            es.append(err(kind, nodes_log2=nl))
        nway._canonical_loadings = canon
        print(nl, kind, "rotations: median %.4f max %.4f" % (np.median(es), max(es)))
for nl in (10, 11, 12):
    for kind in ("winner", "order"):
        t = time.perf_counter()
        for _ in range(3): fn[kind](m, S, ev[kind], V=V, nodes_log2=nl)
        print("time", nl, kind, round((time.perf_counter() - t) / 3, 3))
