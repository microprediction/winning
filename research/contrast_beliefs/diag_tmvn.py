import sys, time
sys.path.insert(0, "research/contrast_beliefs")
exec(open("research/contrast_beliefs/diag_rv.py").read().split("canon = nway._canonical_loadings")[0])
from tmvn import race_posterior
from winning.ratings import full as F_
F_.NODES_AGREE_TOL = None   # main's behaviour
acc_s = {k: np.concatenate(v) for k, v in acc.items()}
for kind in ("winner", "order"):
    t = time.perf_counter(); mt, St, _ = race_posterior(m, S, V, ev[kind], kind); dt = time.perf_counter() - t
    mc_m, mc_v = acc_s[kind].mean(0), np.diag(ref[kind]); n = len(acc_s[kind])
    _, Sa, _ = fn[kind](m, S, ev[kind], V=V)
    print(kind, "n_acc", n, "| exact vs MC: var rel %.4f (se %.4f), mean/sd %.4f | algo vs MC var rel %.4f | exact %.3fs"
          % ((np.abs(np.diag(St) - mc_v) / mc_v).max(), np.sqrt(2 / n), (np.abs(mt - mc_m) / np.sqrt(mc_v)).max(),
             (np.abs(np.diag(Sa) - mc_v) / mc_v).max(), dt))
