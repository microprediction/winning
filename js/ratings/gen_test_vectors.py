"""Parity vectors for the browser ratings port (docs/js/winning/ratings.mjs).

Generated from the Python reference, seeded; checked by test_parity.mjs.
Covers the races-with-margins path (issue #1098): the order converters,
the exact ordered-statistics likelihood and update, the conjugate contrast
update on scores and on prices, and whole tracker histories with entities
joining partway through, zero margins (dead heats) and time gaps; and the
batch fits of factor_ratings (factor_ratings.mjs): design and factor forms,
partial and winner-only orders, event weights, standard errors.

    OMP_NUM_THREADS=2 python js/ratings/gen_test_vectors.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from winning.ratings import orders                                    # noqa: E402
from winning.ratings.nway import order_loglik, update_ranking_exact   # noqa: E402
from winning.ratings.market import update_market                      # noqa: E402
from winning.ratings.tracker import AbilityTracker, walk_forward      # noqa: E402
from winning.ratings import factor_ratings as fr                      # noqa: E402
from winning.ratings import tuning                                    # noqa: E402

rng = np.random.default_rng(20261129)
def floats(a):
    return [float(x) for x in np.asarray(a, dtype=float)]


def ints(a):
    return [int(x) for x in a]


out = {"generator": "js/ratings/gen_test_vectors.py", "seed": 20261129}

# -- order converters ------------------------------------------------------
conv = []
for k in (2, 3, 5, 9):
    perf = rng.normal(size=k)
    conv.append({"perf": floats(perf),
                 "order_from_performance": ints(orders.order_from_performance(perf)),
                 "order_from_times": ints(orders.order_from_times(perf)),
                 "order_from_positions": ints(orders.order_from_positions(perf)),
                 "positions_from_order": ints(orders.positions_from_order(
                     orders.order_from_performance(perf)))})
out["orders"] = conv

# -- exact order likelihood -------------------------------------------------
ll = []
for k in range(2, 11):
    for _ in range(3):
        m = rng.normal(scale=1.5, size=k)
        sd = rng.uniform(0.6, 2.2, size=k)
        order = rng.permutation(k)
        if k > 3 and rng.random() < 0.4:                 # a partial order
            order = order[: k - 1 - int(rng.integers(0, 2))]
        lp, g = order_loglik(m, sd, order)
        ll.append({"m": floats(m), "sd": floats(sd), "order": ints(order), "logp": float(lp), "grad": floats(g)})
# named cases: a 9-sd contrast in the pair closed form, a contradicted far-apart
# field that takes the log-domain pass (#655, #1079), and a long field
ll.append({"name": "pair 9 sd", "m": [0.0, 9.0 * np.sqrt(2)], "sd": [1.0, 1.0], "order": [0, 1]})
ll.append({"name": "far apart contradicted", "m": [-27.0, -21.9, 26.1, -34.8],
           "sd": [1.0, 1.0, 1.0, 1.0], "order": [3, 0, 1, 2]})
ll.append({"name": "far apart ordered", "m": [30.0, 10.0, -10.0, -30.0],
           "sd": [1.0, 1.0, 1.0, 1.0], "order": [3, 2, 1, 0]})
ll.append({"name": "twenty", "m": floats(rng.normal(size=20)), "sd": [1.3] * 20,
           "order": ints(rng.permutation(20))})
# winning's own regression cases: #1079 (an intermediate stage loses the
# shift invariance) and #655 (contradicted orders underflow the linear pass)
ll.append({"name": "#1079 a", "m": [23.141, 1.712, -32.369, -6.761],
           "sd": [1.384, 1.296, 0.787, 0.944], "order": [2, 3, 0, 1]})
ll.append({"name": "#1079 b", "m": [28.034, 8.505, 0.338, -7.7, -18.405],
           "sd": [0.58, 0.628, 0.889, 1.23, 1.086], "order": [4, 1, 0, 3, 2]})
for E in (45.0, 50.0):
    ll.append({"name": f"#655 E={E:g}", "m": floats(np.linspace(-E, E, 4)),
               "sd": floats(np.sqrt(np.full(4, 2.0))), "order": [0, 1, 2, 3], "points": 4001})
# a stage of the linear pass underflows to zero: the stage guard's case
ll.append({"name": "stage underflow", "m": [-114.624, 0.6317, 117.68],
           "sd": [1.3654, 0.9586, 1.8041], "order": [0, 1, 2]})
for c in ll[-9:]:
    lp, g = order_loglik(np.array(c["m"]), np.array(c["sd"]), c["order"], L=c.get("points", 2001))
    c["logp"], c["grad"] = float(lp), floats(g)
out["order_loglik"] = ll

# -- exact ranking update ---------------------------------------------------
ur = []
for k in range(2, 11):
    for _ in range(2):
        m = rng.normal(size=k)
        v = rng.uniform(0.2, 4.0, size=k)
        b2 = float(rng.choice([0.5, 1.0, 2.0]))
        order = rng.permutation(k)
        if k > 3 and rng.random() < 0.3:
            order = order[: k - 1]
        mp, vp = update_ranking_exact(m, v, order, beta2=b2)
        ur.append({"m": floats(m), "v": floats(v), "beta2": b2, "order": ints(order),
                   "m_post": floats(mp), "v_post": floats(vp)})
out["update_ranking_exact"] = ur

# -- conjugate contrast update on scores and on prices ----------------------
um = []
for k in range(2, 11):
    m = rng.normal(size=k)
    v = rng.uniform(0.2, 4.0, size=k)
    tau2 = float(rng.choice([0.25, 1.0]))
    scores = rng.normal(size=k)
    if k > 2:
        scores[1] = scores[0]                            # a dead heat: zero margin
    mp, vp, lz = update_market(m, v, scores, tau2=tau2, invert=lambda s: -np.asarray(s, float))
    um.append({"kind": "scores", "m": floats(m), "v": floats(v), "tau2": tau2, "obs": floats(scores),
               "m_post": floats(mp), "v_post": floats(vp), "logZ": float(lz)})
for k in (2, 3, 5, 8):
    m = rng.normal(size=k)
    v = rng.uniform(0.2, 4.0, size=k)
    p = rng.dirichlet(np.ones(k) * 2.0)
    mp, vp, lz = update_market(m, v, p, tau2=0.25, D=np.ones(k), base="normal")
    um.append({"kind": "prices", "m": floats(m), "v": floats(v), "tau2": 0.25, "obs": floats(p),
               "m_post": floats(mp), "v_post": floats(vp), "logZ": float(lz)})
out["update_market"] = um


# -- tracker histories ------------------------------------------------------
def history(n_entities, n_contests, kind, lengths_scale=0.4, k_lo=2, k_hi=10, classes=()):
    """Races among a growing pool: entity e is available from contest 2e/3, so
    entities keep joining partway through. Margins in lengths (rounded to the
    half-length, so dead heats occur) become scores = lengths * scale."""
    true = rng.normal(size=n_entities)
    contests, t = [], 0.0
    for c in range(n_contests):
        t += float(rng.choice([0.0, 1.0, 1.0, 3.0, 10.0]))
        pool = [e for e in range(n_entities) if e <= 2 + 1.5 * c]
        k = int(min(len(pool), rng.integers(k_lo, k_hi + 1)))
        field = rng.choice(pool, size=k, replace=False)
        perf = true[field] + rng.normal(size=k)
        order = np.argsort(-perf, kind="stable")
        rec = {"runners": [f"e{int(e)}" for e in field], "t": t}
        if classes:
            rec["beta2"] = classes[c % len(classes)]       # a judge class per event
        if kind == "order" or (kind == "mixed" and c % 2 == 0):
            rec["order"] = ints(order)
        else:
            lengths = np.round(2.0 * (perf.max() - perf) / lengths_scale) / 2.0
            rec["lengths"] = floats(lengths)
            rec["scores"] = floats(lengths * lengths_scale)     # min-wins, ability unit
        contests.append(rec)
    return contests


tr = []
for name, params, contests in (
        ("orders, defaults", {}, history(14, 25, "order")),
        ("margins as scores", {"beta2": 1.0, "drift": 0.05}, history(14, 25, "scores")),
        ("mixed, slow drift", {"drift": 0.01, "drift_exp": 0.3, "init_var": 2.0},
         history(20, 30, "mixed")),
        ("pairs only", {}, history(8, 30, "order", k_lo=2, k_hi=2)),
        # drift_exp = 0 with repeated times: no elapsed time must mean no drift
        ("drift_exp 0", {"drift": 0.3, "drift_exp": 0.0}, history(10, 25, "mixed")),
        # judge classes: per-event performance noise
        ("event noise", {}, history(14, 30, "mixed", classes=(1.0, 4.0, 0.5)))):
    trk = AbilityTracker(**params)
    steps = []
    for c in contests:
        ids = c["runners"]
        p = trk.predict(ids, c["t"], beta2=c.get("beta2"))
        trk.observe(ids, c["t"], scores=c.get("scores"), order=c.get("order"),
                    beta2=c.get("beta2"))
        steps.append({"predict": floats(p),
                      "after": {i: list(trk.rating(i)) for i in ids},
                      "evidence": float(trk.evidence)})
    ids = sorted({i for c in contests for i in c["runners"]})
    tops = []
    for k in sorted({1, 2, 3, len(ids) // 2, len(ids) - 1}):
        for performance in (False, True):
            tops.append({"k": k, "performance": performance,
                         "q": floats(trk.top_k(ids, k, performance=performance))})
    st = trk.top_stability(ids, 3)
    tr.append({"name": name, "params": params, "contests": contests, "steps": steps,
               "ids": ids, "top_k": tops,
               "stability": {"k": 3, "shown": st["shown"], "p_top": floats(st["p_top"]),
                             "stability": st["stability"]}})
out["tracker"] = tr

# a large field: P(top k) over every entity a tracker holds
big = AbilityTracker()
for c in history(240, 400, "mixed", k_lo=6, k_hi=10):
    big.observe(c["runners"], c["t"], scores=c.get("scores"), order=c.get("order"))
big_ids = sorted(big.state)
out["top_k_large"] = {"state": [[i, big.state[i].mean, big.state[i].var, big.state[i].last_time]
                                for i in big_ids],
                      "cases": [{"k": k, "q": floats(big.top_k(big_ids, k))} for k in (1, 10, 100)],
                      "stability": big.top_stability(big_ids, 10)["stability"]}

# -- the dense filter, conjugate paths (slice B1) -----------------------------
from winning.ratings.history import rate_history, update_margins_full   # noqa: E402

umf = []
for k in (2, 3, 5, 8):
    m = rng.normal(size=k)
    Lr = rng.normal(size=(k, k))
    S = Lr @ Lr.T / k + 0.3 * np.eye(k)
    margins = np.abs(rng.normal(size=k)) * 3.0
    margins[int(rng.integers(k))] = 0.0
    if k > 2:
        margins[(int(np.argmin(margins)) + 1) % k] = 0.0            # a dead heat with the winner
    for kw in ({"margins": margins, "lengths_scale": 0.3},
               {"scores": rng.normal(size=k), "lengths_scale": 1.0, "beta2": 2.0},
               {"margins": margins, "lengths_scale": 0.5, "transform": 2.0, "meas_var": 0.1}):
        mp, Sp, lz = update_margins_full(m, S, **kw)
        umf.append({"m": floats(m), "S": [floats(r) for r in S],
                    "opts": {k2: (floats(v) if isinstance(v, np.ndarray) else v) for k2, v in kw.items()},
                    "m_post": floats(mp), "S_post": [floats(r) for r in Sp], "logZ": float(lz)})
    # a callable transform: 2 L is the same observation as lengths_scale 2, and must cost the same; the winner's
    # coordinate is pinned, so its g' is not in the Jacobian (#95). The JS side passes the same function by name.
    mp, Sp, lz = update_margins_full(m, S, margins=margins, lengths_scale=0.5, transform=lambda L: 2.0 * np.asarray(L))
    umf.append({"m": floats(m), "S": [floats(r) for r in S], "opts": {"margins": floats(margins), "lengths_scale": 0.5,
                "transform_name": "double"}, "m_post": floats(mp), "S_post": [floats(r) for r in Sp], "logZ": float(lz)})
out["update_margins_full"] = umf


def dense_history(n_entities, n_races, kinds, k_lo=3, k_hi=6):
    true = rng.normal(size=n_entities)
    races, t = [], 0.0
    for c in range(n_races):
        t += float(rng.choice([0.0, 1.0, 5.0, 40.0]))
        pool = [e for e in range(n_entities) if e <= 3 + c]
        k = int(min(len(pool), rng.integers(k_lo, k_hi + 1)))
        field = rng.choice(pool, size=k, replace=False)
        perf = true[field] + rng.normal(size=k)
        race = {"runners": [f"d{int(e)}" for e in field], "t": t}
        kind = kinds[c % len(kinds)]
        if kind == "margins":
            race["margins"] = floats(np.round(2 * (perf.max() - perf)) / 2)
        else:
            race["scores"] = floats(perf)
        if "prices" in kinds and c % 3 == 0:
            race["p_market"] = floats(rng.dirichlet(np.ones(k) * 3.0))
        races.append(race)
    return races


dh = []
for name, params, races in (
        ("margins", {"lengths_scale": 0.4}, dense_history(9, 20, ["margins"])),
        ("scores, drift", {"lengths_scale": 1.0, "timescale": 30.0, "prior_var": 2.0}, dense_history(8, 20, ["scores"])),
        ("mixed with prices", {"lengths_scale": 0.4, "tau2": 0.5}, dense_history(8, 18, ["margins", "scores", "prices"])),
        ("asinh margins", {"lengths_scale": 0.4, "transform": 3.0, "meas_var": 0.05}, dense_history(7, 16, ["margins"]))):
    steps = []
    state = None
    for race in races:
        kw = dict(params)
        if state is None:
            ratings, lz, state = rate_history([race], return_state=True, **kw)
        else:
            ratings, lz, state = rate_history([race], state=state, return_state=True,
                                              **{k2: v for k2, v in kw.items()
                                                 if k2 not in ("prior_mean", "prior_var", "timescale")})
        steps.append({"ratings": {r: list(v) for r, v in ratings.items()}, "logZ": float(lz)})
    whole, lz_whole = rate_history(races, **params)
    dh.append({"name": name, "params": params, "races": races, "steps": steps,
               "whole": {r: list(v) for r, v in whole.items()}, "logZ": float(lz_whole)})
out["rate_history"] = dh

wf_contests = history(12, 30, "mixed", classes=(1.0, 3.0))
wf = walk_forward(wf_contests, warmup=10, market_arm=False)
out["walk_forward"] = {"contests": wf_contests, "warmup": 10,
                       "log_loss_model": float(wf["log_loss_model"]),
                       "n_scored": int(wf["n_scored"]), "evidence": float(wf["evidence"])}


# -- batch fits: factor_ratings (slice C) ----------------------------------
# The optimum is held to Python's own fit polished by Newton steps on its
# penalised Hessian, far below L-BFGS-B's stopping rule, so the reference is
# the unique MAP and not where one optimiser happened to stop.
def _nlp(st, theta, lam, w):
    lp, dmu = fr._loglik_terms(theta, st)
    total = 0.5 * float(theta @ (lam * theta)) - float(w @ lp)
    grad = lam * theta - np.asarray(st.ZT @ (dmu * w[st.row_event])).ravel()
    return total, grad


def _polish(st, theta, lam, w, steps=8):
    for _ in range(steps):
        _, g = _nlp(st, theta, lam, w)
        H = fr._penalised_hessian(theta, st, lam, w).toarray()
        theta = theta - np.linalg.solve(H, g)
    return theta, float(np.max(np.abs(_nlp(st, theta, lam, w)[1])))


def _dense(Z):
    return [floats(r) for r in np.asarray(Z, dtype=float)]


def _sparse(Z):
    """The sparse form, with the first stored entry split in two: a CSR sums
    duplicates, and so must the port."""
    Z = np.asarray(Z, dtype=float)
    r, c = np.nonzero(Z)
    ents = [[int(a), int(b), float(Z[a, b])] for a, b in zip(r, c)]
    a, b, v = ents[0]
    ents[0:1] = [[a, b, 0.25 * v], [a, b, v - 0.25 * v]]
    return {"shape": [int(Z.shape[0]), int(Z.shape[1])], "entries": ents}


def design_case(name, n, shapes, ridge, weights=None, sparse_every=0, pos=0.4):
    """Entities n, one-hot columns plus a presentation-position column; each
    shape (K, ranked) is one event. Performances from a hidden truth."""
    truth = rng.normal(size=n)
    nf = n + 1
    ev_py, ev_js = [], []
    for e, (K, ranked) in enumerate(shapes):
        s = rng.choice(n, K, replace=False)
        Z = np.zeros((K, nf))
        Z[np.arange(K), s] = 1.0
        Z[:, n] = rng.permutation(K) / max(K - 1, 1) - 0.5
        perf = truth[s] + pos * Z[:, n] + rng.normal(size=K)
        order = np.argsort(-perf)[:ranked]
        ev_py.append((Z, order))
        ev_js.append([_sparse(Z) if sparse_every and e % sparse_every == 0 else _dense(Z), ints(order)])
    lam = fr._as_ridge(ridge, nf)
    w = fr._as_event_weights(weights, len(shapes))
    st = fr._Stacked(fr._design_triplets(ev_py, nf), nf)
    fitted = fr.fit_design_ratings(ev_py, nf, ridge=ridge, weights=weights)
    theta, gmax = _polish(st, fitted, lam, w)
    probe = theta + 0.5 * rng.normal(size=nf)
    val, grad = _nlp(st, probe, lam, w)
    far = 30.0 * probe                                  # deep tails: floors, log-domain passes
    return {"name": name, "n_feat": nf, "events": ev_js,
            "ridge": ridge if np.isscalar(ridge) else floats(ridge),
            "weights": None if weights is None else floats(weights),
            "theta": floats(theta), "polished_max_grad": gmax,
            "fit_lbfgs": floats(fitted),
            "se": floats(fr.design_se(theta, ev_py, nf, ridge=ridge, weights=weights)),
            "se_for": [0, nf - 1],
            "se_some": floats(fr.design_se(theta, ev_py, nf, ridge=ridge, weights=weights, se_for=[0, nf - 1])),
            "probe": floats(probe), "objective": val, "grad": floats(grad),
            "loglik_probe": floats(fr.design_loglik(probe, ev_py)),
            "far": floats(far), "loglik_far": floats(fr.design_loglik(far, ev_py))}


batch = [
    design_case("position, full orders, class weights", 6, [(4, 4)] * 10,
                ridge=[1.0] * 6 + [0.1], weights=[1.0, 0.5] * 5),
    design_case("mixed shapes: pairs, top-2, winner-only, sparse", 7,
                [(2, 2), (2, 1), (4, 2), (4, 1), (5, 5), (4, 2), (5, 5), (2, 2), (4, 1), (3, 3),
                 (6, 3), (6, 3)],
                ridge=1.0, sparse_every=3),
    design_case("k 8 races, one shared ridge", 10, [(8, 8)] * 6, ridge=0.5),
]


def _nan_null(a):                    # JSON has no NaN: an undefined share or ratio is null
    return [None if np.isnan(x) else float(x) for x in np.asarray(a, dtype=float)]


def factor_case(name, n_ent, n_cov, E, K, ridge, per_entrant=False):
    B = rng.normal(size=(n_ent, n_cov))
    ev_py, ev_js = [], []
    for _ in range(E):
        s = rng.choice(n_ent, K, replace=False)
        if per_entrant:
            x = np.column_stack([np.ones(K), rng.integers(0, 2, size=(K, n_cov - 1))]).astype(float)
            mu = np.einsum("kc,kc->k", B[s], x)
            xj = [floats(r) for r in x]
        else:
            x = np.concatenate([[1.0], rng.integers(0, 2, size=n_cov - 1)]).astype(float)
            mu = B[s] @ x
            xj = floats(x)
        order = np.argsort(-(mu + rng.normal(size=K)))
        ev_py.append((s, order, x))
        ev_js.append([ints(s), ints(order), xj])
    p = n_ent * n_cov
    lam = fr._as_ridge(fr._factor_ridge(ridge, n_ent, n_cov), p)
    w = np.ones(E)
    st = fr._Stacked(fr._factor_triplets(ev_py, n_ent, n_cov), p)
    fitted = fr.fit_factor_ratings(ev_py, n_ent, n_cov, ridge=ridge)
    theta, gmax = _polish(st, fitted.reshape(-1), lam, w)
    Bh = theta.reshape(n_ent, n_cov)
    s0, _, x0 = ev_py[0]
    return {"name": name, "n_entities": n_ent, "n_cov": n_cov, "events": ev_js,
            "ridge": ridge if np.isscalar(ridge) else floats(ridge),
            "B": [floats(r) for r in Bh], "polished_max_grad": gmax,
            "se": [floats(r) for r in fr.factor_se(Bh, ev_py, ridge=ridge)],
            "loglik": floats(fr.factor_loglik(Bh, ev_py)),
            "abilities": floats(fr.factor_abilities(Bh, s0, x0)),
            "predict": floats(fr.predict_factor(Bh, s0, x0)),
            "contrast": {k: (_nan_null(np.ravel(v)) if k != "n_entities_seen" else int(v))
                         for k, v in fr.covariate_contrast_report(ev_py, n_ent, n_cov).items()}}


factor = [
    factor_case("level plus a flag, shared x", 5, 2, 12, 3, ridge=[1.0, 10.0]),
    factor_case("per-entrant x", 6, 3, 10, 4, ridge=2.0, per_entrant=True),
]
out["batch_design"] = batch


def near_certain():
    """Fields spread far apart in their finishing order, where the lattice
    sum of a near-certain order can exceed one by rounding and is clamped to
    log p = 0 (#267). Kept only if at least one event really is clamped, so
    the family always exercises the clamp."""
    blocks, orders_ = [], []
    for K in (3, 4, 5):
        for spread in (4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0):
            for shift in (0.0, 0.37):
                blocks.append(np.linspace(spread * (K - 1), 0.0, K) + shift)
                orders_.append(np.arange(K))
    nf = sum(len(b) for b in blocks)
    theta = np.concatenate(blocks)
    events, ev_js, c0 = [], [], 0
    raw = []
    for b, o in zip(blocks, orders_):
        K = len(b)
        Z = np.zeros((K, nf))
        Z[np.arange(K), c0 + np.arange(K)] = 1.0
        c0 += K
        events.append((Z, o))
        ev_js.append([_sparse(Z), ints(o)])
        raw.append(float(fr._lattice_terms(b[None, :], np.arange(K), "normal")[0][0]))
    clamped = int(sum(r > 0 for r in raw))
    assert clamped >= 1, "no near-certain event exceeds one on the lattice; widen the spreads"
    return {"n_feat": nf, "events": ev_js, "theta": floats(theta), "clamped": clamped,
            "loglik": floats(fr.design_loglik(theta, events))}


out["batch_near_certain"] = near_certain()
out["batch_factor"] = factor


# -- tuning.select and sweep_offset_ridge (slice D1b) -----------------------
def _report(rep):
    return {"best": rep.best if not isinstance(rep.best, tuple) else list(rep.best),
            "spread": float(rep.spread), "inert": bool(rep.inert), "at_edge": bool(rep.at_edge),
            "saturated": bool(rep.saturated), "trustworthy": bool(rep.trustworthy), "text": str(rep)}


select_cases = []
for name, scores, order in [
    ("tau", {0.02: 0.6273, 0.3: 0.6273, 1.0: 0.6273}, None),               # the docstring's INERT
    ("period", {200.0: 0.6203, 1500.0: 0.6200, 20000.0: 0.6199}, None),     # edge but SATURATED
    ("ridge", {1.0: 0.70, 3.0: 0.64, 10.0: 0.66}, None),                    # interior, ok
    ("ridge", {1.0: 0.70, 3.0: 0.66, 10.0: 0.60}, None),                    # AT GRID EDGE
    ("ridge", {10.0: 0.60, 1.0: 0.70, 3.0: 0.66}, [1.0, 3.0, 10.0]),        # order decides the ends
    ("ridge", {3.0: 0.5}, None),                                            # a single value
    ("ridge", {1.0: 0.64, 3.0: 0.64, 10.0: 0.70}, None),                    # a tie: the first minimum
]:
    best, rep = tuning.select(scores, name, order=order)
    select_cases.append({"name": name, "scores": [[k, v] for k, v in scores.items()],
                         "order": order, "report": _report(rep)})
# not additive, so each axis's profile (its best score at each value) differs from its worst
grid_scores = {(a, b): (a - 3.0) ** 2 / 10 + (b - 0.5) ** 2 + 0.05 * a * b + 0.1
               for a in (1.0, 3.0, 10.0) for b in (0.25, 0.5, 1.0)}
gbest, greps = tuning.select_grid(grid_scores, ["scale", "ratio"])
out["tuning"] = {"select": select_cases,
                 "grid": {"scores": [[list(k), v] for k, v in grid_scores.items()], "names": ["scale", "ratio"],
                          "best": list(gbest), "reports": {k: _report(v) for k, v in greps.items()}}}


def sweep_case(offset=0.4, want=None):
    """want: 'top' requires the choice at the top of the grid (no true
    offsets: the scalar limit), so the flags are exercised both ways."""
    n_ent, n_cov = 6, 2
    B = np.column_stack([rng.normal(size=n_ent), offset * rng.normal(size=n_ent)])

    def events(E):
        evs = []
        for _ in range(E):
            s_ = rng.choice(n_ent, 4, replace=False)
            x = np.array([1.0, float(rng.integers(0, 2))])
            evs.append((s_, np.argsort(-(B[s_] @ x + rng.normal(size=4))), x))
        return evs
    train, val = events(14), events(8)
    grid = [1.0, 3.0, 10.0, 30.0]
    py = fr.sweep_offset_ridge(train, val, n_ent, n_cov, offset_grid=grid)
    st = fr._Stacked(fr._factor_triplets(train, n_ent, n_cov), n_ent * n_cov)
    losses, Bs, gmax = [], [], 0.0
    for lam in grid:
        ridge = np.array([1.0, lam])
        full = fr._as_ridge(fr._factor_ridge(ridge, n_ent, n_cov), n_ent * n_cov)
        fit0 = fr.fit_factor_ratings(train, n_ent, n_cov, ridge=ridge).reshape(-1)
        th, g = _polish(st, fit0, full, np.ones(len(train)))
        gmax = max(gmax, g)
        Bh = th.reshape(n_ent, n_cov)
        losses.append(-float(np.mean(fr.factor_loglik(Bh, val))))
        Bs.append(Bh)
    best = int(np.argmin(losses))
    assert grid[best] == py["offset_ridge"], "the polished sweep and python's own pick different penalties"
    if want == "top":
        assert grid[best] == grid[-1], "the no-offset sweep did not reach the scalar limit"
    _, rep = tuning.select(dict(zip(grid, losses)), "offset_ridge", order=grid)
    js = lambda evs: [[ints(a), ints(b), floats(c)] for a, b, c in evs]
    return {"train": js(train), "val": js(val), "n_entities": n_ent, "n_cov": n_cov, "grid": grid,
            "val_loss": floats(losses), "val_loss_lbfgs": floats(py["val_loss"]), "polished_max_grad": gmax,
            "offset_ridge": grid[best], "B": [floats(r) for r in Bs[best]],
            "at_scalar_limit": grid[best] == grid[-1], "at_edge": grid[best] in (grid[0], grid[-1]),
            "report": _report(rep)}


out["sweep_offset_ridge"] = [sweep_case(), sweep_case(offset=0.0, want="top")]


def build():
    return out


if __name__ == "__main__":
    path = os.path.join(os.path.dirname(__file__), "test_vectors.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path, {k: len(v) if isinstance(v, list) else 1 for k, v in out.items()})
