"""Scalable message-passing dynamic ratings: per-entity marginal beliefs.

The finished form of the per-entity Bayesian filter (cf. the
``research.kalman_tracker`` scaffold), wired to winning's factor calibration
(``race_probabilities`` / ``abilities_from_race``) throughout: one model for
predict and for every observation, so the update is internally consistent.
State is one (mean, var) per entity with no joint covariance, so a contest
touches only its entrants: O(entrants), no eigendecomposition. The scalable
alternative to the dense ``rate_history`` / ``walk_forward``.

Temporal model (per entity; there is no natural ability level):
  - the mean is pegged to the last value; ability does not revert;
  - the variance grows between contests sub-diffusively,
        v <- v + drift * dt**alpha,   alpha < 1,
    so the std grows slower than sqrt(dt); no OU ceiling or stationary level.

Observations. Both sources are contrast evidence (no absolute level; only
within-contest contrasts are identified) and fold through the same conjugate
contrast-space update (``market.update_market``), differing only in what is
observed and its noise:
  - Market observer: prices are a noisy read of ability contrasts;
    y = abilities_from_race(prices), noise tau2.
  - Results observer: transformed finishing performances (min-wins) are a
    noisy read of ability contrasts; y = -(transformed scores), noise beta2.
    Any raw-result -> performance transform is the caller's, on the factor
    ability unit; winning stays domain-agnostic.
If only a finishing order is known (no magnitudes), the exact N-way Thurstone
factor (``nway``) is used for that observer instead.

Block correlation (same-group entrants). Pass ``groups`` with a contest and
set ``rho`` and every observer prices the blocked model, variance-
preserving: x_j = s_j + sqrt(rho beta2) z_g(j) + sqrt((1 - rho) beta2) eps_j,
so each marginal keeps variance beta2 and only the joint changes. Fit and
prediction use the same V. rho is selected by the filter's own evidence,
``tune_block_rho``, the sum of log P(observation) every update already
returns, which never sees a target event.

The shared component z_g is redrawn at every contest, a mean-zero draw
common to the group's members in that contest. A persistent group advantage
is a different object and belongs in the means (a group column in the design
of fit_design_ratings, or a shared offset), whatever this term is set to.

On the Formula 1 data that motivated the feature (bandits exp33 / exp34) the
correlation is real and is not a noise-scale artefact: same-team 1-2
finishes occur at 0.274 against 0.123 under independence, and at matched
idiosyncratic noise the team structure is worth +29.2 nats of training
evidence where pure noise reduction loses 5.2. It does not transfer.
Fitted and priced under one model on the current engine (main 62f80c0),
the blocked arm's held-out winner log-loss is worse by +0.0427 [+0.0089,
+0.0769] over 106 races, its joint advantage -0.0224 [-0.0558, +0.0081]
spans zero, and on the held-out order functional no contrast reaches
significance (+0.072 nats per race against +0.156 inside the fit window).

The cause is a rho that moves between seasons. The same-team 1-2 rate is
0.632 in 2015 and 0.045 in 2021 (chi-square 28.3 on 12 df, p = 0.005), so
a rho fitted on one window is wrong on the next, and the damage is on the
fit channel: with the price held fixed, fitting mu under an over-strong rho
costs +2.86 [+0.16, +5.58] nats of winner log-loss. Correctly specified
on synthetic data (K = 6 in three teams, rho = 0.4) the blocked arm beats
independence on mu RMSE (-0.0132), winner (-0.0055) and joint (-0.0215)
log-loss: the shared shock cancels within a team, so between-team
difference variance stays at 2 beta2 and within-team falls to 2 (1 - rho)
beta2. The term is sound; the F1 result is about an unstable rho, and
persistent team quality still belongs in the means.

Comparing rho values on ranked data. An order likelihood sees difference
variances, and the two normalisations move different halves of them. At
fixed marginal variance (the convention here: idiosyncratic (1 - rho) beta2)
the within-group difference variance shrinks to 2 (1 - rho) beta2 while
between-group stays at 2 beta2; at fixed idiosyncratic variance within-group
stays at 2 beta2 while between-group grows to 2 (1 + rho) beta2. Neither is
neutral. A shared component changes the ratio of within- to between-group
difference scale, that ratio is the model's content, and an equal-loading
global factor is the degenerate case that cancels entirely (independence at
idiosyncratic 0.6 and a global sqrt(0.4) factor at 0.6 return the same logZ
to 4e-15 at K = 17).

So rho and beta2 are not separately identified in the way two arguments
suggest, and a rho selected at fixed beta2 is a blended estimate. On F1 that
coupling was 28 percent of the damage: with zero loadings beta2 has an
interior optimum (1.0 in sample, 1.3 held out) while variance preservation
forced the blocked arm to 0.6. tune_block_rho(beta2_grid=...) sweeps both
axes; the fixed-marginal default stays, as the standard factor convention.
Per-race CSVs: bandits
results/exp34{b_2x2,c_noise_scale,d_recovery,g_crossover,h_order}.

Cost: one factor dimension per group of two or more in the contest; two or
fewer ride a 7^r Gauss-Hermite tensor (Qf), more ride 2**nodes_log2 Sobol
nodes (about 15 s per K = 8 field with four groups on one core; 15-29 s
for a 20-entrant field with ten pairs). Singletons cost nothing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..shapes import as_variance
from ._checks import require_distinct

from scipy.special import ndtr, ndtri

from .nway import (update_winner, update_ranking, update_ranking_exact,
                   update_winner_correlated, update_order_correlated,
                   update_prefix_correlated, update_topset_correlated, update_topk_correlated,
                   predictive_win_probabilities, _order_pass, _predictive_curves)
from .market import update_market
from .tuning import select
from ..factor.races import race_probabilities


def _neg(a):
    return -np.asarray(a, dtype=float)


def _truncnorm(mean, sd, lo, hi, rng):
    """One draw from N(mean, sd^2) truncated to (lo, hi) via inverse CDF."""
    a = (lo - mean) / sd if np.isfinite(lo) else -40.0
    b = (hi - mean) / sd if np.isfinite(hi) else 40.0
    Fa = ndtr(a); Fb = ndtr(b)
    return mean + sd * ndtri(np.clip(Fa + rng.random() * (Fb - Fa), 1e-12, 1 - 1e-12))


def order_augmented(m, v, order, beta2, rng, n_aug=60, burn=20):
    """Consistent censored-order update by data augmentation.

    Observing only the finishing order censors the performance magnitudes; a
    single Gaussian moment-match of the (non-Gaussian) rank posterior --
    ``nway.update_ranking`` -- is only approximately consistent. This reinstates
    the censored magnitudes and Gibbs-samples the joint (ability a, latent
    performance pi):

        pi | a  ~ N(-a, beta2)  truncated to the observed finishing order,
        a  | pi ~ conjugate posterior from prior N(m, v) and observation -pi
                  with noise beta2,

    returning the posterior (mean, var) of a. This is the principled treatment
    of the censored observation (proper Bayes, no Gaussian projection of the
    rank posterior). It is slow, a Gibbs sweep per contest, and exists only
    for order-only sports; whenever performance magnitudes are observed, feed
    ``scores`` instead -- the exact linear-Gaussian update.
    """
    m = np.asarray(m, float); n = len(m)
    v = as_variance(v, n); sb = np.sqrt(beta2)
    order = [int(i) for i in order]
    if len(order) <= 1:
        return m.copy(), v.copy()          # ranks nobody against anybody
    if len(order) < n:
        # a partial order ranks only the runners it names, among themselves,
        # as the exact and moment methods read it; the rest keep their prior.
        # This indexed a full-length pi by the partial order and raised.
        idx = np.asarray(order, dtype=int)
        Es, Vs = order_augmented(m[idx], v[idx], list(range(len(idx))), beta2, rng,
                                 n_aug=n_aug, burn=burn)
        E, Vv = m.copy(), v.copy()
        E[idx], Vv[idx] = Es, Vs
        return E, Vv
    pv = 1.0 / (1.0 / v + 1.0 / beta2)                    # var of a | pi (conjugate)
    a = m.copy(); pi = np.empty(n); pi[list(order)] = np.sort(-a)   # init respecting order
    sA = np.zeros(n); sA2 = np.zeros(n); cnt = 0
    for it in range(burn + n_aug):
        for r in range(n):                                # pi | a, order (truncate to neighbours)
            i = order[r]
            lo = pi[order[r - 1]] if r > 0 else -np.inf
            hi = pi[order[r + 1]] if r < n - 1 else np.inf
            pi[i] = _truncnorm(-a[i], sb, lo, hi, rng)
        a = pv * (m / v + (-pi) / beta2) + np.sqrt(pv) * rng.standard_normal(n)   # a | pi
        if it >= burn:
            sA += a; sA2 += a * a; cnt += 1
    E = sA / cnt
    return E, np.maximum(sA2 / cnt - E * E, 1e-6 * v)          # relative, as #660


def block_loadings(groups, rho, beta2=1.0):
    """Variance-preserving block loadings for a field with group labels.

    Returns (V, beta2_vec): V is (n, G) with sqrt(rho * beta2) on the members
    of each group of size >= 2 (one column per such group; None when there
    are none or rho == 0), and beta2_vec (n,) is the idiosyncratic variance,
    (1 - rho) * beta2 for grouped entrants and beta2 for singletons, so every
    marginal keeps variance beta2 whatever rho is. A label of None means "no
    group". Adding shared noise on top of unit noise instead (lambda z + eps)
    inflates the total to 1 + lambda^2 while the means were fitted at unit
    variance, and the marginals flatten mechanically -- measured at +0.077
    on a winner control before this parameterisation cut it to +0.017.
    On ranked observations the convention couples rho to the ordering
    noise, since an equal-loading shock cannot change an order (module
    docstring).
    """
    groups = list(groups)
    n = len(groups)
    b2 = np.full(n, float(beta2))
    if not 0.0 <= rho < 1.0:
        raise ValueError("rho must lie in [0, 1)")
    members: Dict[object, List[int]] = {}
    for j, g in enumerate(groups):
        if g is None:
            continue
        members.setdefault(g, []).append(j)
    multi = [ix for ix in members.values() if len(ix) >= 2]
    if rho <= 0.0 or not multi:
        return None, b2
    V = np.zeros((n, len(multi)))
    for k, ix in enumerate(multi):
        V[ix, k] = np.sqrt(rho * beta2)
        b2[ix] = (1.0 - rho) * beta2
    return V, b2


def _order_evidence(m, v, order, beta2, base):
    """log P(order) under the prior predictive N(m, v) + base noise: the
    evidence the independent order update does not return itself."""
    m = np.asarray(m, dtype=float); v = np.asarray(v, dtype=float)
    sd = np.sqrt(v + beta2)
    curves = None if base == "normal" else _predictive_curves(v, beta2, base)
    lp, _ = _order_pass(m, sd, np.asarray(order, dtype=int), base=base,
                        curves=curves)
    return float(lp)


@dataclass
class AbilityState:
    """Marginal belief for one entity: mean, variance, last-seen time."""
    mean: float
    var: float
    last_time: float


class AbilityTracker:
    """Per-entity marginal ability filter over a history of contests.

    Parameters
    ----------
    drift, drift_exp : between-contest variance term structure,
                       v += drift * dt**drift_exp; drift_exp < 1 keeps std growth
                       below sqrt(dt) (no level).
    init_var         : variance on an entity's first appearance.
    beta2            : intrinsic performance (Thurstone) variance -- also the
                       results observer's noise.
    tau2             : market observer's noise.
    base             : lattice base density name.
    rho              : share of performance variance same-group entrants have
                       in common (block_loadings); active only for contests
                       observed or predicted with ``groups``.
    Qf               : Gauss-Hermite nodes per factor dimension for the
                       block-correlated updates at rank r <= 2 (two groups
                       of two or more in a contest).
    nodes_log2       : log2 of the scrambled-Sobol node count at r >= 3,
                       where Qf is inert. Cost per blocked update goes as
                       nodes x K^2 and is the real ceiling on block
                       correlation at double-digit group counts: an F1-shaped
                       field (20 entrants, 10 two-car teams, r = 10) costs
                       15-29 s per update at the default 1024 nodes, and
                       neither update_order_full with a block-diagonal
                       covariance nor the winner update is cheaper (bandits
                       measurement, 2026-09-11).

    ``evidence`` accumulates log P(observation) over everything observed --
    market prices, scores, orders and winners, independent or blocked -- the
    filter's marginal likelihood, for tuning rho (tune_block_rho) or any
    other knob without a held-out target.
    """

    def __init__(self, drift: float = 0.02, drift_exp: float = 0.5,
                 init_var: float = 4.0, beta2: float = 1.0, tau2: float = 0.25,
                 base: str = "normal", order_method: str = "exact",
                 n_aug: int = 60, burn: int = 20, seed: int = 0,
                 rho: float = 0.0, Qf: int = 7, nodes_log2: int = 10):
        order_methods = ("exact", "moment", "augmented")
        if not isinstance(order_method, str) or order_method not in order_methods:
            expected = ", ".join(repr(method) for method in order_methods)
            raise ValueError(
                f"order_method must be one of {expected}; got {order_method!r}"
            )

        self.drift = float(drift); self.drift_exp = float(drift_exp)
        if not np.isfinite(self.drift_exp) or self.drift_exp < 0:
            # a negative exponent shrinks the diffusion as time passes and
            # raised ZeroDivisionError at dt = 0
            raise ValueError(f"drift_exp must be a finite number >= 0; got {drift_exp!r}")
        self.init_var = float(init_var)
        self.beta2 = float(beta2); self.tau2 = float(tau2)
        self.base = base
        if not 0.0 <= float(rho) < 1.0:
            raise ValueError("rho must lie in [0, 1)")
        self.rho = float(rho); self.Qf = int(Qf); self.nodes_log2 = int(nodes_log2)
        self.evidence = 0.0
        # order-only observations (no margins) -- 'exact' = winning's exact
        # win-node ranking factor (nway.update_ranking_exact; validated against the
        # order_augmented Gibbs in tests); 'moment' = the fast biased moment-match;
        # 'augmented' = the slow Gibbs reference. Irrelevant whenever magnitudes
        # are observed, in which case `scores` is the path.
        self.order_method = order_method; self.n_aug = int(n_aug); self.burn = int(burn)
        self.rng = np.random.default_rng(seed)
        self.state: Dict[str, AbilityState] = {}

    # -- belief access -------------------------------------------------------
    def _check_time(self, ids: Sequence[str], t: float, what: str) -> None:
        """Same clock contract as rate_history / predict_race (#654): each
        entity's clock only moves forward. An older t was priced as "now"
        (dt clipped to 0) and then REWOUND that entity's last_time, so the
        next contest diffused it over the stale interval again -- a
        zero-information observation moved later predictions. Equal times
        are fine; a non-finite t is refused. Raises before any state or
        evidence is touched."""
        tf = float(t)
        if not np.isfinite(tf):
            raise ValueError(f"{what} time t = {t!r} is not finite")
        for i in ids:
            s = self.state.get(i)
            if s is not None and tf < s.last_time:
                if what == "prediction":
                    raise ValueError(
                        f"prediction time t = {t!r} is older than the state of "
                        f"entity {i!r} (t = {s.last_time!r}); the state "
                        "already holds later evidence. Predict from a "
                        "tracker saved before t.")
                raise ValueError(
                    f"contest at t = {t!r} is older than the state of "
                    f"entity {i!r} (t = {s.last_time!r}). A forward filter cannot "
                    "fold in an out-of-order observation; sort the contests "
                    "by time, or rerun from a tracker saved before t.")

    def _gather(self, ids: Sequence[str], t: float) -> Tuple[np.ndarray, np.ndarray]:
        """Marginals for `ids`, variance grown forward to t (mean pegged)."""
        m = np.empty(len(ids)); v = np.empty(len(ids))
        for k, i in enumerate(ids):
            s = self.state.get(i)
            if s is None:
                m[k], v[k] = 0.0, self.init_var
            else:
                dt = max(float(t) - s.last_time, 0.0)
                m[k] = s.mean
                # no elapsed time, no drift: 0.0 ** 0 is 1, so drift_exp = 0
                # added the full drift between two contests at one instant
                v[k] = s.var + (self.drift * dt ** self.drift_exp if dt > 0 else 0.0)
        return m, v

    def _store(self, ids, m, v, t):
        # NO per-contest recentering. The global level is unidentified, but the
        # gauge is pinned once by the zero-mean prior on debuts; contrast
        # evidence cannot move a field's common level, so subtracting the field
        # mean here would actively zero each race's average ability and erase
        # the class differences that propagate between races through shared
        # runners (the varying-field washout bug: model sat at uniform).
        for k, i in enumerate(ids):
            # clipped at zero, not at an absolute 1e-9: the floor broke scale
            # covariance below a unit of about 1e-4 (win probabilities 0.26
            # off at 1e-6) and turned a declared-known v = 0 into 1e-9. The
            # update paths already floor relative to the prior (#660).
            self.state[i] = AbilityState(float(m[k]), float(max(v[k], 0.0)), float(t))

    def _blocks(self, groups, n, beta2=None):
        beta2 = self.beta2 if beta2 is None else beta2
        if groups is None:
            return None, beta2
        groups = list(groups)
        if len(groups) != n:
            raise ValueError("groups must have one label per entrant")
        V, b2 = block_loadings(groups, self.rho, beta2)
        return V, (beta2 if V is None else b2)

    def _event_beta2(self, beta2):
        """One observation's performance noise: the tracker's beta2, or the
        event's own. A scalar, finite and positive; a judge class is a
        property of the event, not of an entrant."""
        if beta2 is None:
            return self.beta2
        if isinstance(beta2, (bool, np.bool_)) or np.ndim(beta2) != 0:
            raise ValueError(f"beta2 must be one number for the event; got {beta2!r}")
        b = float(beta2)
        if not np.isfinite(b) or b <= 0.0:
            raise ValueError(f"beta2 must be a finite number > 0; got {beta2!r}")
        return b

    # -- prediction ----------------------------------------------------------
    def predict(self, ids: Sequence[str], t: float, points: int = 257,
                groups: Optional[Sequence] = None,
                beta2: Optional[float] = None) -> np.ndarray:
        """Predictive win probabilities among `ids` at t, belief uncertainty
        marginalised into the performance variance (same factor forward map).
        With ``groups`` and rho > 0 the field is priced under the blocked
        model that observe() fits -- the same V, never a different one.
        ``beta2`` prices a contest observed with that noise (observe's
        per-event beta2); default the tracker's."""
        require_distinct(ids, "ids")                                # #811
        self._check_time(ids, t, "prediction")                      # #654
        eb2 = self._event_beta2(beta2)
        m, v = self._gather(ids, t)
        V, b2 = self._blocks(groups, len(m), eb2)
        if self.base != "normal":
            # the belief convolved with the base noise, on the updates'
            # own node rule: predict and evidence agree on every base
            return predictive_win_probabilities(m, v, beta2=b2, base=self.base, V=V,
                                                Qf=self.Qf, nodes_log2=self.nodes_log2,
                                                points=points)
        return race_probabilities(-m, V=V, D=b2 + v, base=self.base, points=points)

    # -- observation ---------------------------------------------------------
    def observe(self, ids: Sequence[str], t: float, scores: Optional[Sequence[float]] = None,
                order: Optional[Sequence[int]] = None, winner: Optional[int] = None,
                prices: Optional[Sequence[float]] = None,
                groups: Optional[Sequence] = None,
                prefix: Optional[Sequence[int]] = None, top: Optional[Sequence[int]] = None,
                member_of_top: Optional[Tuple[int, int]] = None,
                beta2: Optional[float] = None) -> None:
        """Fold one contest's evidence. Both observers (market prices, results)
        are contrast evidence through the same conjugate update. ``groups``
        (one label per entrant, None for ungrouped) switches every observer to
        the block-correlated model when rho > 0; log P(observation) is added
        to ``self.evidence`` on every path.

        ``order`` lists entrants first to last finisher, best first. A rank
        array (position of entrant i) is the inverse permutation and is
        silently wrong at K >= 3; convert it with order_from_positions
        (winning.ratings.orders). ``prefix`` is the first k in order with
        everyone else behind them; ``top`` the first k as a set, order
        unknown; ``member_of_top=(i, k)`` that entrant i finished among
        the first k. Give at most one of order / prefix / top /
        member_of_top / winner.

        ``beta2`` is this observation's performance noise, in place of the
        tracker's for this event only: the results observer's noise on
        scores, and the Thurstone noise of the order, prefix, top and winner
        updates. It is how observations of different reliability (judges of
        different classes) are weighed in one filter, a larger noise being a
        smaller weight. Market prices keep ``tau2``, and are inverted under
        the event's performance model as before."""
        given = [k for k, x in (("order", order), ("prefix", prefix), ("top", top),
                                ("member_of_top", member_of_top), ("winner", winner)) if x is not None]
        if len(given) > 1:
            raise ValueError(f"give one outcome, not {given}: they are not independent evidence")
        # scores beside an order or winner is the historical contract (scores
        # win); beside one of the newer kinds it would be silently ignored
        if scores is not None and any(x is not None for x in (prefix, top, member_of_top)):
            raise ValueError("scores cannot be combined with prefix, top or member_of_top: "
                             "the scores subsume the placing, give one or the other")
        # A tracker carries state, so bad evidence does not merely give
        # a bad answer for one contest -- it poisons the filter. One NaN
        # score made every entity's mean and variance NaN, a later CLEAN
        # contest did not recover them, and nothing said a word. Same
        # for an infinite score and for a NaN price. The lengths are
        # checked here too: they did raise, but as "operands could not
        # be broadcast together", which names nothing the caller passed.
        require_distinct(ids, "ids")                                # #811
        self._check_time(ids, t, "contest")                         # #654
        n_ids = len(ids)
        for _name, _seq in (("scores", scores), ("prices", prices)):
            if _seq is None:
                continue
            _a = np.asarray(_seq, dtype=float)
            if _a.ndim != 1 or _a.shape[0] != n_ids:
                raise ValueError(
                    f"{_name} must have one entry per entrant; got shape "
                    f"{_a.shape} for {n_ids} ids")
            _bad = np.flatnonzero(~np.isfinite(_a))
            if _bad.size:
                raise ValueError(
                    f"{_name}[{int(_bad[0])}] = {float(_a[_bad[0]])!r} is not "
                    f"finite ({_bad.size} of {n_ids} are). A tracker folds "
                    "evidence into state it keeps, so this would leave "
                    "every entity's rating NaN and no later contest would "
                    "recover it.")
        eb2 = self._event_beta2(beta2)
        m, v = self._gather(ids, t)
        V, b2 = self._blocks(groups, len(m), eb2)
        if prices is not None:                                     # market observer
            # prices are inverted under the same (blocked or independent)
            # performance model the outcome is priced with
            # performance model the outcome is priced with -- its beta2
            # and base included, which were dropped when V was None (#94)
            model = {"D": b2, "base": self.base}
            if V is not None:
                model["V"] = V
            m, v, lz = update_market(m, v, np.asarray(prices, float), tau2=self.tau2, **model)
            self.evidence += lz
        if scores is not None:                                     # results observer, magnitudes
            # The consistent path whenever performance magnitudes are observed.
            # Transformed performances are a linear-Gaussian observation
            # of ability, so update_market's conjugate contrast update is exact --
            # verified unbiased (single race, performance-noise-only) and calibrated
            # under drift on synthetic data.
            if V is None:
                m, v, lz = update_market(m, v, np.asarray(scores, float), tau2=eb2, invert=_neg)
            else:
                # correlated contrast noise P (V V' + diag b2) P: the full-covariance
                # conjugate node on a diagonal prior, marginals kept (same ADF
                # projection the independent path makes)
                from .history import update_margins_full
                m, S, lz = update_margins_full(m, np.diag(v), scores=-np.asarray(scores, float),
                                               V=V, beta2=b2)
                v = np.maximum(np.diag(S).copy(), 1e-6 * v)      # #660
            self.evidence += lz
        elif order is not None:                                    # order-only fallback
            # Ranks censor the magnitudes. 'exact' uses winning's exact win-node
            # ranking factor (matches the Gibbs reference); 'moment' is the fast
            # biased moment-match; 'augmented' is the slow Gibbs reference itself.
            # With magnitudes available, `scores` is the right path, not this.
            from ..outcomes import as_order
            order = list(as_order(order, len(m)))              # #129
            if V is not None:
                m, v, lz = update_order_correlated(m, v, order, V, beta2=b2, Qf=self.Qf,
                                                   base=self.base, nodes_log2=self.nodes_log2)
            else:
                lz = _order_evidence(m, v, order, eb2, self.base)
                if self.order_method == "exact":
                    m, v = update_ranking_exact(m, v, order, beta2=eb2, base=self.base)
                elif self.order_method == "augmented":
                    m, v = order_augmented(m, v, order, eb2, self.rng,
                                           n_aug=self.n_aug, burn=self.burn)
                else:
                    m, v = update_ranking(m, v, order, beta2=eb2, base=self.base)
            self.evidence += lz
        elif prefix is not None:                                   # first k in order, rest behind
            m, v, lz = update_prefix_correlated(m, v, prefix, V=V, beta2=b2, Qf=self.Qf,
                                                base=self.base, nodes_log2=self.nodes_log2)
            self.evidence += lz
        elif top is not None:                                      # first k as a set
            m, v, lz = update_topset_correlated(m, v, top, V=V, beta2=b2, Qf=self.Qf,
                                                base=self.base, nodes_log2=self.nodes_log2)
            self.evidence += lz
        elif member_of_top is not None:                            # one entrant among the first k
            member, k = member_of_top
            m, v, lz = update_topk_correlated(m, v, member, k, V=V, beta2=b2, Qf=self.Qf,
                                              base=self.base, nodes_log2=self.nodes_log2)
            self.evidence += lz
        elif winner is not None:                                   # winner-only fallback (see order note)
            if V is not None:
                m, v, lz = update_winner_correlated(m, v, int(winner), V, beta2=b2, Qf=self.Qf,
                                                    base=self.base, nodes_log2=self.nodes_log2)
            else:
                m, v, p = update_winner(m, v, int(winner), beta2=eb2, base=self.base)
                lz = float(np.log(max(float(p), 1e-300)))
            self.evidence += lz
        self._store(ids, m, v, t)

    def rating(self, i: str) -> Optional[Tuple[float, float]]:
        s = self.state.get(i)
        return None if s is None else (s.mean, float(np.sqrt(s.var)))

    def _when(self, ids: Sequence[str], t: Optional[float]) -> float:
        if t is not None:
            return float(t)
        seen = [self.state[i].last_time for i in ids if i in self.state]
        return max(seen) if seen else 0.0

    def top_k(self, ids: Sequence[str], k: int, t: Optional[float] = None,
              performance: bool = False, points: int = 513) -> np.ndarray:
        """P(entity i is among the k best of `ids`), for each i, under the
        tracker's belief at one common time t (default: the latest time
        any of them was seen). An entity last seen before t carries its
        drift up to t, so this is not the same as reading rating(), which
        reports each belief as of its own last contest.

        By default this is about ABILITY: the belief N(m, v) alone, the
        question "is this one of the k best" that a ranking of the field
        asks. performance=True adds the performance noise beta2, the
        question "will it finish in the first k of a contest among
        exactly these entrants", and at k = 1 equals predict(). The beliefs
        are independent across entities, so this is the engine's top-k race
        (winning.factor.topk.top_k_probabilities) at locations -m (the race
        engine is min-wins) and variances v (+ beta2); sum_i P_i = k is
        checked there. The field may be every entity the tracker holds."""
        require_distinct(ids, "ids")
        if len(ids) == 0:
            raise ValueError("top_k needs at least one entity")
        k = int(k)
        if not 1 <= k <= len(ids):
            raise ValueError(f"k must lie in 1..{len(ids)}; got {k}")
        tt = self._when(ids, t)
        self._check_time(ids, tt, "prediction")
        m, v = self._gather(ids, tt)
        if self.base != "normal":
            raise ValueError("top_k is implemented for base='normal' only")
        if len(ids) == k:
            return np.ones(len(ids))
        from ..factor.topk import top_k_probabilities
        D = v + (self.beta2 if performance else 0.0)
        return np.asarray(top_k_probabilities(-m, k, D=D, points=points), dtype=float)

    def top_stability(self, ids: Sequence[str], k: int, t: Optional[float] = None,
                      points: int = 513) -> dict:
        """How settled the top of the ranking is. `shown` is the k entities
        with the largest posterior means (ties broken by position in ids),
        `p_top` their P(among the k best) from top_k, and `stability` the
        mean of p_top: the expected fraction of the shown top k that truly
        belongs there. It is 1 when the top k is certain and falls towards
        k / len(ids) when the field is indistinguishable."""
        q = self.top_k(ids, k, t=t, points=points)
        tt = self._when(ids, t)
        m, _ = self._gather(ids, tt)
        shown = [int(j) for j in np.argsort(-m, kind="stable")[:int(k)]]
        p_top = q[shown]
        return {"shown": [ids[j] for j in shown], "p_top": p_top,
                "stability": float(p_top.mean()), "top_k": q}


def _winner_of(contest) -> Optional[int]:
    if contest.get("scores") is not None:
        return int(np.argmin(np.asarray(contest["scores"], float)))   # min-wins
    if contest.get("order") is not None:
        return int(contest["order"][0])
    if contest.get("winner") is not None:
        return int(contest["winner"])
    return None


def walk_forward(contests: Sequence[dict], warmup: int = 20, market_arm: bool = True,
                 **params) -> dict:
    """Walk-forward: predict each contest from the history strictly before it
    (log-loss), then fold it in. Same return shape as ``history.walk_forward``,
    O(entrants) per contest. Each contest: 'runners', optional 't', a result as
    'scores'(transformed performances)/'order'/'winner', optional 'p_market',
    optional 'groups' (block correlation, see AbilityTracker), optional
    'beta2' (that contest's performance noise, observe's per-event beta2). The tracker's
    accumulated ``evidence`` is returned alongside.
    """
    trk = AbilityTracker(**params)
    ll_model = ll_market = 0.0; n_scored = 0
    recs: List[dict] = []
    for i, c in enumerate(contests):
        ids = c["runners"]; t = float(c.get("t", 0.0)); w = _winner_of(c)
        groups = c.get("groups")
        if i >= warmup and w is not None:
            p = trk.predict(ids, t, groups=groups, beta2=c.get("beta2"))
            ll_model += float(np.log(max(p[w], 1e-12)))
            rec = {"i": i, "p_model": p, "winner": w}
            if c.get("p_market") is not None:
                pm = np.asarray(c["p_market"], float); pm = pm / pm.sum()
                ll_market += float(np.log(max(pm[w], 1e-12))); rec["p_market"] = pm
            recs.append(rec); n_scored += 1
        trk.observe(ids, t, scores=c.get("scores"), order=c.get("order"),
                    winner=c.get("winner"),
                    prices=(c.get("p_market") if market_arm else None),
                    groups=groups, beta2=c.get("beta2"))
    return {"log_loss_model": ll_model, "log_loss_market": ll_market,
            "n_scored": n_scored, "records": recs, "tracker": trk,
            "evidence": trk.evidence}


def tune_block_rho(contests: Sequence[dict], rho_grid=(0.0, 0.1, 0.25, 0.4, 0.6),
                   market_arm: bool = True, beta2_grid=None, **params) -> dict:
    """Select the block correlation by the filter's marginal likelihood: one
    walk per grid point over contests carrying 'groups', summing
    log P(observation) from every update (nothing held out, no target event
    consulted). Returns rho_grid, evidence (per rho, or a (rho, beta2)
    matrix when ``beta2_grid`` is given), rho and beta2 (the argmax),
    at_edge (an argmax at either end of a grid is a capped rival, not a
    tuned one; widen the grid), and on the single-axis path inert, true
    when the grid does not move the evidence, so that the selection is a
    tie-break rather than a tuning (winning.ratings.tuning). ``params`` go to AbilityTracker (drift,
    beta2, base, Qf, ...); with ``beta2_grid`` pass beta2 through the grid.

    On Formula 1 this evidence preferred rho = 0.4 to independence by
    24.7 nats while held-out prediction got worse (module docstring): a
    likelihood ratio says the structure is present in the fit window, not
    that it transfers. rho and beta2 trade off under an order likelihood
    (module docstring), so a rho selected at fixed beta2 is a blended
    estimate; ``beta2_grid`` sweeps both and the argmax pair is the
    estimate. A rho that moves between seasons is not tuned by a longer
    window. Cost: one blocked walk per grid point (module docstring)."""
    def walk(rho, extra):
        trk = AbilityTracker(rho=float(rho), **extra, **params)
        for c in contests:
            trk.observe(c["runners"], float(c.get("t", 0.0)),
                        scores=c.get("scores"), order=c.get("order"),
                        winner=c.get("winner"),
                        prices=(c.get("p_market") if market_arm else None),
                        groups=c.get("groups"), beta2=c.get("beta2"))
        return trk.evidence

    rho_grid = tuple(float(r) for r in rho_grid)
    if beta2_grid is None:
        evidence = np.asarray([walk(rho, {}) for rho in rho_grid])
        best = int(np.argmax(evidence))
        # by value: a grid given out of order put an interior optimum at an
        # "edge" and the true end inside it
        axis = sorted(dict.fromkeys(rho_grid))
        _, report = select({r: -e for r, e in zip(rho_grid, evidence)},
                           "rho", order=axis)
        # edges of the unique axis select judged, not of the raw grid: a
        # repeated endpoint made argmax an interior index (#883)
        return {"rho_grid": rho_grid, "beta2_grid": None, "evidence": evidence,
                "rho": rho_grid[best], "beta2": float(params.get("beta2", 1.0)),
                "at_edge": rho_grid[best] in (axis[0], axis[-1]),
                "inert": report.inert, "report": report}
    if "beta2" in params:
        raise ValueError("pass beta2 through beta2_grid, not params, when sweeping both")
    beta2_grid = tuple(float(b) for b in beta2_grid)
    evidence = np.asarray([[walk(rho, {"beta2": b2}) for b2 in beta2_grid]
                           for rho in rho_grid])
    i, j = np.unravel_index(int(np.argmax(evidence)), evidence.shape)
    return {"rho_grid": rho_grid, "beta2_grid": beta2_grid, "evidence": evidence,
            "rho": rho_grid[i], "beta2": beta2_grid[j],
            # by value, so a repeated endpoint is still an edge (#883)
            "at_edge": (rho_grid[i] in (min(rho_grid), max(rho_grid))
                        or beta2_grid[j] in (min(beta2_grid), max(beta2_grid)))}
