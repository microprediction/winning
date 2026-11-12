"""T2: grid-free ADF and EP in the probit-factor family, against the exact posterior.

Same schedules and seeds as T1 (larger_n.py). Per race, the tilted density
cavity(u) x L_race(u) is represented by importance points from a Gaussian
proposal around the current belief; the projection minimises KL(tilted || q)
on those points (optionally plus log-odds of tilted's prices). Sites are kept
as the log-ratio of successive beliefs, log t_i = sum (log q_new - log q_old),
so cavities are evaluable pointwise; EP sweeps damp in parameter space.
Schedule of sweeps: 1 ADF (KL), KL_SWEEPS EP (KL), LO_SWEEPS EP (KL+log-odds).
Scored after ADF, after the KL sweeps and at the end: held-out KL gain over
the moment-matched Gaussian (compare with T1's best member) and log-odds
price errors against the exact held-out prices.
"""
import sys, os, json, time, numpy as np
from scipy.special import logit
from scipy.stats import qmc, norm as _norm
from gibbs import sample, split_rhat
from fit_nd import pack, unpack, logq, logq_grad, objective, proposal, q_weights, ess, moment_theta
from larger_n import basis, schedule, price_sets, prices, lo_err, WEEKS
from order_lik import order_lik
from scipy.optimize import minimize

KL_SWEEPS = int(os.environ.get("KL_SWEEPS", 3)); LO_SWEEPS = int(os.environ.get("LO_SWEEPS", 3))
DAMP = float(os.environ.get("DAMP", 0.5)); M = 2 ** 14
# MH=1: when a race's importance weights stay below ESS_MIN even at kappa 3,
# represent its tilted density by a short Metropolis run instead (the plan's
# low-ESS fallback). Off by default, so earlier runs reproduce bitwise.
MH = os.environ.get("MH", "0") == "1"; ESS_MIN = float(os.environ.get("ESS_MIN", 300))
CACHE = os.environ.get("REF_CACHE", "ref_cache")

def reference(n, sigma0, seed):
    path = os.path.join(CACHE, f"ref_n{n}_s{sigma0:g}_seed{seed}.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True); return {k: z[k] for k in z.files}
    Q = basis(n); orders, _ = schedule(n, sigma0, WEEKS, seed)
    S, S3 = sample(n, orders, sigma0, np.random.default_rng(seed), chains=4000, burn=3000)
    half = S3.shape[1] // 2
    Str = S3[:, :half].reshape(-1, n); Ste = S3[:, half:].reshape(-1, n)
    sets = price_sets(n, seed)
    ref = dict(Utr=Str @ Q, Ute=Ste @ Q, Ptr=prices(Str, sets).mean(0), Pte=prices(Ste, sets).mean(0),
               rhat=np.array(split_rhat(S3, Q)))
    os.makedirs(CACHE, exist_ok=True); np.savez(path, **ref)
    return ref

def wfit(th0, d, r, V, lg, wt, Fv=None, Pt=None, lam_w=0.0, maxiter=500, Vs=None):
    """argmin -sum wt log q~(T) + log sum exp(log q~(V) - lg) [+ log-odds term].

    T = V (importance weights wt on the proposal points) unless target samples
    Vs are given, in which case wt are their weights and V, lg only normalise q."""
    tgt = logit(np.clip(Pt, 1e-12, 1 - 1e-12)) if lam_w else None
    def f(th):
        lq, G = logq_grad(th, d, r, V)
        lqs, Gs = (lq, G) if Vs is None else logq_grad(th, d, r, Vs)
        lw = lq - lg; mx = lw.max(); w = np.exp(lw - mx); Z = w.sum(); w /= Z
        J = -wt @ lqs + mx + np.log(Z)
        gbar = w @ G; g = gbar - wt @ Gs
        if lam_w:
            P = w @ Fv; Pc = np.clip(P, 1e-12, 1 - 1e-12); e = logit(Pc) - tgt
            J += lam_w * np.sum(e ** 2)
            dP = (Fv * w[:, None]).T @ G - np.outer(P, gbar)
            g += lam_w * 2 * (e / (Pc * (1 - Pc))) @ dP
        return J, g
    res = minimize(f, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, gtol=1e-8, ftol=1e-12))
    return res.x

def gauss_points(th, d, r, rng, kappa):
    """Proposal: Sobol normals from N(mean_q, kappa^2 Cov_q), q-moments by a first pass."""
    m, L, A, b = unpack(th, d, r)
    C0 = np.linalg.inv(L @ L.T)
    C_prev = C0
    for _ in range(2):                                 # refine the proposal on q's own moments
        try:
            Lc = np.linalg.cholesky(C0 * kappa ** 2)
        except np.linalg.LinAlgError:                  # weights collapsed onto a few points:
            C0 = C_prev                                # keep the last positive-definite covariance
            Lc = np.linalg.cholesky(C0 * kappa ** 2)
        C_prev = C0
        Zs = _norm.ppf(np.clip(qmc.Sobol(d, scramble=True, seed=int(rng.integers(1 << 30))).random(M), 1e-12, 1 - 1e-12))
        V = m + Zs @ Lc.T
        lg = -0.5 * np.sum(Zs ** 2, 1) - np.log(np.diag(Lc)).sum()
        w = np.exp(logq(th, d, r, V) - lg); w /= w.sum()
        m = w @ V; C0 = ((V - m) * w[:, None]).T @ (V - m)
    return V, lg

def cover_points(Vs, V, rng, kappa=1.5):
    """Normalising points for a fit to target samples Vs: Sobol normals from
    a Gaussian with the pooled moments of Vs and the current proposal V,
    widened by kappa, so they cover both where q is and where it must move."""
    U = np.vstack([Vs, V[rng.choice(len(V), len(Vs), replace=False)]])
    mu = U.mean(0); C = np.cov(U.T) * kappa ** 2 + 1e-9 * np.eye(U.shape[1])
    Lc = np.linalg.cholesky(C); d = U.shape[1]
    Zs = _norm.ppf(np.clip(qmc.Sobol(d, scramble=True, seed=int(rng.integers(1 << 30))).random(M), 1e-12, 1 - 1e-12))
    return mu + Zs @ Lc.T, -0.5 * np.sum(Zs ** 2, 1) - np.log(np.diag(Lc)).sum()

def mh_tilted(lt_fn, V, wt, rng, chains=128, burn=300, keep=32, thin=4):
    """Metropolis on the tilted log density lt_fn, started from importance
    points drawn by weight; random-walk proposal shaped by the proposal
    points' covariance and scaled towards acceptance 0.25 during burn-in."""
    X = V[rng.choice(len(V), chains, p=wt)]
    C = np.cov(V.T)                    # the proposal's spread: the weighted one collapses here
    Lp = np.linalg.cholesky(C); step = 2.38 / np.sqrt(V.shape[1]) * 0.5
    lx = lt_fn(X); out = []; acc_all = []
    for it in range(burn + keep * thin):
        Y = X + step * rng.standard_normal(X.shape) @ Lp.T
        ly = lt_fn(Y); a = np.log(rng.random(chains)) < ly - lx
        X[a] = Y[a]; lx[a] = ly[a]
        if it < burn:
            step *= np.exp(0.05 * (a.mean() - 0.25))
        else:
            acc_all.append(a.mean())
            if (it - burn) % thin == thin - 1:
                out.append(X.copy())
    return np.vstack(out), float(np.mean(acc_all))

def run(n, sigma0, seed, r):
    t0 = time.time(); rng = np.random.default_rng(seed * 100 + r)
    Q = basis(n); d = n - 1
    orders, _ = schedule(n, sigma0, WEEKS, seed); sets = price_sets(n, seed)
    ref = reference(n, sigma0, seed)
    Vt, lgt = proposal(np.vstack([ref["Utr"], ref["Ute"]]))
    Fvt = prices(Vt @ Q.T, sets)
    j0 = objective(moment_theta(ref["Utr"], d, 0), d, 0, ref["Ute"], Vt, lgt)[0]
    def score(th, tag):
        w = q_weights(th, d, r, Vt, lgt)
        return dict(stage=tag, kl_gain=float(j0 - objective(th, d, r, ref["Ute"], Vt, lgt)[0]),
                    lo=lo_err(w @ Fvt, ref["Pte"]), ess=ess(w))
    th = pack(np.zeros(d), np.eye(d) / sigma0, 0.05 * rng.normal(size=(r, d)), np.zeros(r))
    sites = [[] for _ in orders]                       # list of (theta_new, theta_old) pairs
    def log_site(i, V):
        return sum(logq(a, d, r, V) - logq(b, d, r, V) for a, b in sites[i]) if sites[i] else 0.0
    out = dict(n=n, sigma0=sigma0, seed=seed, r=r, races=len(orders), rhat=float(ref["rhat"]), stages=[], min_ess=[])
    total = 1 + KL_SWEEPS + LO_SWEEPS
    n_mh, acc_mh = [], []
    for sw in range(1, total + 1):
        lam_w = 1.0 if sw > 1 + KL_SWEEPS else 0.0
        dmp = 1.0 if sw == 1 else DAMP
        ess_sw = []; n_mh.append(0)
        for i, o in enumerate(orders):
            for kappa in (1.5, 3.0):
                V, lg = gauss_points(th, d, r, rng, kappa)
                lt = logq(th, d, r, V) - log_site(i, V) + np.log(np.maximum(order_lik(V @ Q.T, o), 1e-300))
                lw = lt - lg; wt = np.exp(lw - lw.max()); wt /= wt.sum()
                if ess(wt) > 300: break
            ess_sw.append(ess(wt))
            Vs = None
            if MH and ess(wt) < ESS_MIN:
                def lt_fn(X, i=i, o=o):
                    return logq(th, d, r, X) - log_site(i, X) + np.log(np.maximum(order_lik(X @ Q.T, o), 1e-300))
                Vs, acc = mh_tilted(lt_fn, V, wt, rng)
                V, lg = cover_points(Vs, V, rng)       # normalise q where the target lies
                n_mh[-1] += 1; acc_mh.append(acc)
            Fv = prices(V @ Q.T, sets) if lam_w else None
            if Vs is None:
                Pt = wt @ Fv if lam_w else None
                th_new = wfit(th, d, r, V, lg, wt, Fv, Pt, lam_w)
            else:
                Pt = prices(Vs @ Q.T, sets).mean(0) if lam_w else None
                th_new = wfit(th, d, r, V, lg, np.full(len(Vs), 1.0 / len(Vs)), Fv, Pt, lam_w, Vs=Vs)
            th_g = th + dmp * (th_new - th)
            sites[i].append((th_g.copy(), th.copy())); th = th_g
        out["min_ess"].append(float(min(ess_sw)))
        if sw in (1, 1 + KL_SWEEPS, total):
            tag = {1: "adf", 1 + KL_SWEEPS: "ep_kl", total: "ep_lo"}[sw]
            row = score(th, tag); out["stages"].append(row)
            print(json.dumps(dict(n=n, sigma0=sigma0, seed=seed, r=r, sweep=sw, **row, min_ess=min(ess_sw),
                                  sec=round(time.time() - t0))), file=sys.stderr, flush=True)
    if MH:
        out["mh_races_per_sweep"] = n_mh; out["mh_acceptance_mean"] = float(np.mean(acc_mh)) if acc_mh else None
    out["seconds"] = time.time() - t0
    return out

if __name__ == "__main__":
    n, sigma0, seed, r = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    print(json.dumps(run(n, sigma0, seed, r)))
