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

`tests/test_js_ratings_vectors.py` regenerates the vectors and fails if
the committed file no longer describes the reference.
