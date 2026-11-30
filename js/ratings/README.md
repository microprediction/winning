# ratings.mjs: winning.ratings' tracker in the browser

`docs/js/winning/ratings.mjs` is a dependency-free ES-module port of
`winning.ratings.AbilityTracker` (Python is the reference), built on the
browser engine beside it. It has no dependencies. Issue #1098.

Ported:
- `AbilityTracker` with `observe(ids, t, {order | scores, prices})`,
  `predict`, `rating`, `evidence`, `toJSON` / `fromJSON`. An entity first
  seen partway through joins at the prior.
- `topK(ids, k)`: P(among the k best), from the belief at one common
  time; with `performance: true` it is P(in the first k of a contest).
- `topStability(ids, k)`: the mean P(top k) of the k largest means. Over
  240 entities, `topK` takes about 200 ms in node.
- `walkForward` (the tracker's, not the dense filter's).
- Per-event performance noise: `observe(..., {beta2})` and
  `predict(..., {beta2})`, and a contest's `beta2` in `walkForward`. This
  weighs observations of different reliability in one filter.
- `updateRankingExact`, `orderLoglik`, `updateMarket` (uniform tau2).
- The `orders.py` converters.

The dense filter's conjugate paths (slice B1): `rateHistory` on margins,
scores and market prices, with `updateMarginsFull` and `diffuseFull`. That
is a full-covariance belief over every entity, for small closed fields;
resumed state equals a single pass. Orders and winners in the dense filter
(the factor-node mixture) and `predict_race` (a covariance race) are slice
B2, deferred until a closed field with order-only data needs them. They are
refused by name.

Races with margins: pass `scores` as performances on the ability unit,
min-wins. For margins in lengths behind the winner, that is
`lengths * scale` with the scale calibrated as CLAUDE.md describes. A
dead heat is a zero margin. With no magnitudes, pass `order`, which
takes the exact ordered-statistics update.

Speed of an order update. The update costs 2n + 2 lattice passes for n
runners: the evidence, the gradient, and a central difference per runner.
Within one update, the passes share their grid unless the moved runner sets
an end of it, and each density row and the last finisher's CDF are computed
once per grid, mean and sd. The pass runs on typed arrays in the same
operations and order as the reference pass, so it returns the same bits; it
hands an underflowing stage, a NaN, or a broken shift invariance to the
reference pass, which reruns in logs. In node on a desktop, walking 300
races of 8 forward over 100 entities, scoring each before observing it,
takes 1.7 s (5.6 s before).

The parity test holds the order update to the reference pass bit for bit:
means, variances and evidence, on the Python update cases and on seeded
cases with partial orders, shared rows, a mean shared under different sds,
and a field far enough apart to underflow into logs. It also checks that the
typed pass and the row cache are taken on every linear case with no fallback,
so a wrong row that the shift test would hand back to the reference pass
still fails, and that each far-apart case falls back.

Planted faults in the order update, each caught: the row key without its sd;
the CDF key without its mean; the grid key without either end; rows from
another grid; the density's 1/sd; both trapezoid anchors; the middle and last
gradients' signs; the forward message not renormalised; the shift test
dropped; the CDF of the wrong runner; the typed pass or the cache unused; the
evidence and the update on different noise. One is not caught: dropping the
underflow test on a backward stage. On every far-apart field tried (96 of
them), a later denominator test hands the pass to the reference anyway. The
separate evidence test is the t = 2 denominator test written another way, so
it is not counted.

Refused by name rather than ignored: bases other than normal; `groups` /
`rho`; `prefix`, `top`, `memberOfTop` and `winner`; the `moment` and
`augmented` order methods; a non-uniform tau2.

Parity: `node js/ratings/test_parity.mjs` checks against
`test_vectors.json`, which `gen_test_vectors.py` generates from the
Python reference (seeded). Measured worst relative errors:

| family | worst |
|---|---|
| order log-likelihood and gradient | 4e-13 |
| exact ranking update | 2e-12 |
| contrast update, scores | below 1e-12 |
| contrast update, prices | 5e-10 (the inverse race map stops at its tolerance) |
| tracker predictions | 3e-13 |
| tracker ratings | 2e-12 |
| tracker evidence | 4e-14 |

The vectors include winning's regression cases for the log-domain
fallbacks (#655, #1079), a stage underflow, a 9-sd pair contrast and
`drift_exp = 0` at repeated times. Every family is shown to move the
answer before equality is believed.

Planted faults, each caught by the check:
- pair gradient sign;
- curvature scale;
- lattice padding;
- scores sign;
- drift at zero elapsed time;
- the shift-invariance fallback;
- both underflow fallbacks;
- the rank-one downdate;
- the log-domain CDF.

## Batch fits: factor_ratings.mjs

`docs/js/winning/factor_ratings.mjs` ports `winning.ratings.factor_ratings`:
MAP abilities `mu = Z theta` from ranked contests, on the same ordered-statistics
likelihood (slice C).

- `fitDesignRatings(events, nFeat, {ridge, weights, theta0, se})`: events are
  `[Z, order]`, with `Z` as K dense rows or `{shape, entries}`. A per-feature
  ridge and per-event weights are supported. Use this for a presentation-position
  column beside entity columns, or for a weight per judge class.
- `designSe`, `designLoglik`, and `designObjective` (the objective and gradient
  the fit minimises).
- `fitFactorRatings(events, nEntities, nCov, {ridge, weights, B0, se})`: events
  are `[subset, order, x]`. Also `factorSe`, `factorLoglik`, `factorAbilities`,
  `predictFactor` and `covariateContrastReport`.
- Orders can be full, partial (the unlisted rows are integrated out) or
  winner-only.

The likelihood follows Python step for step: the fixed 4001-point lattice,
events batched by (field size, ranked rows) and chunked identically, and
finite-difference Hessians from one shared pass. Each event therefore sees the
grid Python gives it.

The optimiser differs. Python uses L-BFGS-B; this port takes Newton steps on the
penalised Hessian. The optimum is unique, so it is checked against Python's fit
polished by Newton steps to a gradient of about 1e-15. The objective is smooth
only to about 1e-11 relative, because the lattice ends follow the extreme means,
so the line search accepts steps within that floor and the fit ends at the
gradient's root.

Speed. A Hessian costs 2K lattice passes per event, against one for a
gradient. Three things keep it affordable:
- The fit reuses its Hessian across Newton steps (the chord method) while the
  gradient falls tenfold a step, and recomputes it when it does not.
- The standard errors reuse the last Hessian when it was formed within 1e-9 of
  the optimum.
- Within an event's 2K finite-difference copies, each density row and the last
  finisher's CDF is computed once per grid and mean, and shared. This gives the
  same Hessian bit for bit.

The densities on the grid come from a two-multiply recurrence, restarted exactly
every 32 points and computed point by point where they approach underflow. In
node on a desktop, 100 entities in 300 races of 8 with a position column fit in
8 s (3 Hessians; 28 s before), and 200 entities in 600 races in 18 s.

Refused by name: other bases, and standard errors above 2000 coefficients.

## Tuning: tuning.mjs

`docs/js/winning/tuning.mjs` ports `winning.ratings.tuning`.
- `select(scores, {name, tol, satTol, order})` returns the argmin of a validation
  sweep and a report of the three ways a sweep can mislead: INERT, AT GRID EDGE
  and SATURATED. The report text is Python's, character for character.
- `selectGrid` profiles each axis of a product grid. `requireLive` throws on an
  inert parameter.
- Scores are a Map or `[value, loss]` pairs, so grid values stay numbers.

`sweepOffsetRidge(train, val, nEntities, nCov, {levelRidge, offsetGrid, ...})`
in factor_ratings.mjs tunes the offset penalty on a validation slice. Its
vectors hold each grid value's validation loss to Python's fit polished to its
optimum, at 1e-9. The generator also requires Python's own sweep to pick the
same penalty. One sweep lands inside the grid; one, with no true offsets, lands
at the scalar limit, so the flags are exercised both ways. `levelCol` is
range-checked here, where Python would index from the end.

Planted faults in the tuning code and the sweep, each caught:
- the last minimum taken, not the first;
- saturation judged against the far end;
- inertness reversed;
- trustworthiness ignoring saturation;
- a single value not reported inert;
- the order ignored;
- a grid axis profiled by its worst score;
- the exponent not padded as Python pads it;
- the scalar limit read at the bottom;
- the level ridge not set;
- the loss's sign;
- the sweep scored on the training slice.

| family | worst |
|---|---|
| objective, gradient, log-likelihood at a given theta | 5e-11 |
| standard errors at a given theta | 1e-11 |
| optimum vs Python's polished optimum | 1e-12 |
| factor form, prediction, contrast report | 1e-12 |

Planted faults, each caught: winner-pass padding; grid sized over unranked rows; no origin removal;
no clamp of a lattice sum above one; finite-difference step; Hessian not
symmetrised; event weights dropped from the gradient; pair score scale; factor
ridge tiling; chunk size (it changes the shared grid); duplicate sparse entries
not summed; the contrast report's ddof; prediction not negated; the Hessian's
penalty; the density recurrence's ratio and its restart block; a density cache
keyed by column instead of by mean; a CDF cache keyed without its mean; a stale Hessian reused for the standard
errors; the cached path's symmetrisation.

The cache is held to a direct oracle, not to the standard errors alone. On
every design case and at three thetas, its Hessian blocks must equal those
computed without it, bit for bit. A wrong key fails there whatever its size.
That matters because a CDF cache keyed without its mean moved the standard
errors by only about 1e-12 on every design tried, below any parity tolerance.

One more fault is not caught, though it could matter: the underflow floor below
which densities are computed point by point. It is protective, and no vector
reaches a case where it changes an answer.

Two changes are not caught, because they cannot change an answer. The order of
the unranked rows is invisible to the likelihood. The -700 floor for an
impossible order is never reached under the normal base, because an underflow
reruns in logs. The clamp is exercised on purpose: a family of near-certain
orders is kept only if at least one of its lattice sums exceeds one.

`tests/test_js_ratings_vectors.py` regenerates the vectors and fails if
the committed file no longer describes the reference.
