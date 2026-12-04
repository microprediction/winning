# Changelog

## Unreleased

- `tests/test_no_tabulated_primes.py` sweeps every port's shipped source
  for a literal table of Halton primes, the cause of #190, #233 and
  #143, and checks that each port with Halton nodes still generates
  them. The sweep found one table left: `_halton_unit` in
  `winning/fastmvn.py` and its vendored twin, six primes and no callers.
  It is deleted; no behaviour changes.

## 1.7.1 (2026-12-04)

- The `fast` extra requires `fastrace>=0.3.0`. winning 1.7.0 accepted the
  published fastrace 0.2.0, whose kernels predate three months of fixes:
  with it 87 of 1,435 compiled-path tests fail (boundary validation that
  panics where a ValueError is expected, missing mass-defect refusals for
  block and tree races, and Student-t and exponential-power bases that
  disagree with numpy). The Gaussian parity scenarios agree under both.
  Kernels are detected by name, so the package cannot tell the two apart.

## 1.7.0 (2026-12-03)

Everything since 1.2.0: the v1.3.0 to v1.6.0 tags were cut without a
changelog heading, so their entries are listed here. A 1.7.0 was prepared
on 2026-10-31 and never published; this is the first 1.7.0.

- `factor_model_projected` and `probit.fit_factor_model` (python and R)
  fit a scaled covariance as well as an unscaled one. The alternation
  stopped when D moved by an absolute 1e-12, so a Sigma scaled by 1e-12
  stopped after one sweep, with relative projected residual 0.12 against
  6e-5 at n = 5, k = 4. Both ports now fit at the power-of-four unit
  scale `fit_covariance` already uses and scale back, which also covers
  the absolute NNLS thresholds, so the fit of 4^j C is exactly the fit
  of C scaled. R's `fit_covariance` now does the
  same, as python's has since #101: its clustering clip and multistart
  floor were absolute too, and at 4^-25 every one of 60 random rank-3
  fields came back at a different rank, with D off by up to 54%.
  The working power of four now comes from the binary exponent of the
  mean variance in both ports, applied as exact exponent shifts. A
  rounded log2 put means just below 2 * 4^j on the next power, and
  half-to-even rounding put exact ties on alternate sides. The diagonal's
  sum could overflow near the top of the double range, and R's 4^512 was
  Inf. `probit.fit_factor_model` also fits at unit scale, so its polish
  works at any scale: at 1e-200 its squared residuals underflowed to
  zero. R also now removes the common shift once, before choosing the
  scale. Covariances with mean variance in [0.5, 2), including
  every correlation matrix, are bitwise unchanged. Away from unit scale R now fits as python does: on
  diag(1e-6, 1e-6, 1, 100, 100) its contrast residual is python's 2.1e-5,
  where the old absolute stop happened to give 9e-8 at that scale and
  the same 2.1e-5 at unit scale (#1052).
- `choice_loglik_and_score` (python, julia `MultinomialProbit`, R
  `mlogitfast` and `rprobitfast`): the factor Gauss-Hermite tensor's
  order now rises with the loading sharpness. The fixed 7^r tensor
  under-resolved the conditional choice probability below the
  sharpness-3 Sobol switch: against scipy's exact MVN on random J = 3-8
  fields its worst error was 2.6e-3 nats at smooth sharpness 1-1.5 and
  0.16 at 2.5-2.9 (rank 1; 0.061 at rank 2), and the exchangeable
  three-way race priced 0.3296 / 0.3353 / 0.3353 against 1/3. Past
  smooth sharpness 1 the tensor has 31 nodes per factor at rank 1 and 11
  at rank 2, blended in with a C1 weight over (0.8, 1.0) whose derivative
  the score carries. Worst error by band falls to 1.0e-4, 6.5e-5, 3.6e-4
  and 6.0e-4 at rank 1 (sharpness 1-1.5, 1.5-2, 2-2.5, 2.5-2.9) and to
  6.6e-5, 1.1e-3, 6.2e-3 and 1.1e-2 at rank 2; the exchangeable race
  prices 0.3326 / 0.3338 / 0.3338, and its 15-degree rotation moves the
  probabilities by 3.5e-3 instead of 1.4e-2. Calls at smooth sharpness
  at most 0.8 or past 3.1, at rank 3 and above, or with Qf at or above
  the new order are bitwise unchanged. Cost past the band is 1.7-2.0x at
  rank 1 and 1.9-2.2x at rank 2, at most 2.8x inside it (#1060).
- `ranking_loglik_and_score` no longer jumps at its two node-rule
  switches. A loading moved by 1e-9 across the fixed-to-adaptive gate
  (sharpness * sqrt(k) = 2) or the Gauss-Hermite-to-Sobol gate
  (sharpness = 2) moved the log-likelihood by up to 6e-4 and 4e-4 nats
  per observation, which the score could not see. The rules are now
  blended in probability with a C1 weight, over sharpness * sqrt(k) in
  (1.8, 2] and sharpness in (2, 2.2), and the score carries the weight's
  derivative (it matches finite differences to 2e-9 where the nodes do
  not move). Each band sits where the rule it blends in is the more
  accurate: median error against a high-order reference falls from
  2.5e-5 to 6.9e-6 in the first band and from 6.1e-4 to 3.0e-4 in the
  second. Observations outside both bands are bitwise unchanged. Inside
  them an observation costs what it costs just past the gate, plus the
  cheaper rule (#1063).
- `fit_covariance` (python and R): a polished fit's rank no longer
  depends on rounding. When the default k = 3 exceeds the rank an exact
  fit needs, the #1051 polish is singular at the solution and stopped
  wherever rounding left it, with a spurious column straddling the 1e-10
  column cut. A 1e-15 perturbation of an exact rank-1 field gave rank 2
  or 3 in 11 of 40 refits, which changes the node dimension `cov=`
  prices on. The polish now finishes at the fit's numerical rank, where
  it converges quadratically: 200 of 200 perturbed refits give the true
  rank with D exact to 2e-14. Only polished fits whose kept eigenvalues
  fall below a relative 1e-6 change; all other fits are bitwise
  unchanged (#1066).
- `ranking_loglik_and_score`: rankings of length k >= 2 at rank 1 or 2
  with loading sharpness s <= 2 and s*sqrt(k) > 2 now use adaptive
  Gauss-Hermite, the same Qf tensor moved to each ranking's factor
  posterior mode and scaled by its curvature. The fixed tensor's
  threshold had been measured on a single choice; a k-stage ranking's
  posterior is about sqrt(k) times narrower, so full rankings were
  up to 0.09 nats off at J = 5 and 0.32 at J = 10, with loading scores
  about half their true value. Worst error over 210 gated fields: 0.077
  to 3.0e-4 nats, at 2-4x the cost of those observations. Length-1
  orders, s*sqrt(k) <= 2, the Sobol branch and rank 0 are bitwise
  unchanged (#1017).
- `top_k_jacobians(V=...)` (python, browser `topKJacobians`, R, Julia)
  differentiates the automatic rank-one factor rule's weights. Those
  weights move with the sharpness sqrt(2) max_i |V_i| / sigma_i on
  15/8 < sharp <= 10 (#850 interpolation and pair, #783 blend), so
  `Jsigma` was missing a term there and disagreed with finite differences
  of the forward (sharpness 8.9: -0.0024 against +0.187). It now matches
  them to about 1e-9 in the column of the runner that sets the sharpness
  (the first such runner at a tie). Forward prices, `Jmu`, inverses,
  calls with an explicit `qa`, and `Jsigma` outside those intervals are
  bitwise unchanged; inside them the Jacobian costs up to about two-thirds
  more.
  The browser rank-one blend also drops a component whose weight is
  exactly zero, as python does: at sharpness exactly 10 its 72
  zero-weight Gauss-Hermite nodes widened the race window, and a 1e-8
  rescale of the loadings moved a race share by 2.9 points (#783).

- `tree_race_probabilities` and `tree_race_jacobian` (python and R) now
  centre a single leaf cluster's loading, as the block path and the
  browser tree already did. With one cluster its shock reaches every
  runner and cancels, but uncentred it widened the lattice: +40 on every
  loading raised a mass defect, and the Jacobian moved by 0.019. Trees
  with more than one cluster are bitwise unchanged (#1056).
- `mvn_cdf_fast(sigma=)` (python, vendored `fastmvn`, R `mvtnormfast`,
  Julia `FactorMvNormalCDF`): `factorize_covariance` no longer accepts a
  Heywood fit, one whose residual variance sits at the 1e-12 floor. It
  tries the next rank and otherwise falls back to the dense path. On
  random 3-5 dimensional Wishart covariances about 20% hit the floor,
  and their orthants were off by a median of 1.2e-4 and up to 8.5e-4.
  Covariances that do not hit the floor give bitwise identical results
  (#1015).
- Browser `blockRaceProbabilities` with caller-supplied factor nodes
  (`nodes`) adds `loading * f` to each runner, as the grammar
  `Y = mu + loading * f + eps` states; it priced the reflected factor
  law, which moves asymmetric rules by up to 0.92 of a share. Callers who
  reflected their nodes to compensate must remove that reflection.
  Automatic node rules are unchanged (#909).
- `polish_race` (python, browser `polishRace`, R) on a kinked base
  (laplace, `exponential_power_base` with beta < 2, a callable declaring
  `kinks`) runs its forward, Jacobian and inversion of `p0` on the
  kink-split lattice. On the uniform lattice the Jacobian was first-order
  wrong, and SLSQP hit its iteration limit with `converged=False` on 4 of 6
  capped laplace fields. The returned `p` is now
  `race_probabilities(mu, ..., kink_split=True)`; `kink_split=False`
  (browser `kinkSplit: false`) keeps the old lattice. Smooth bases and
  the default `race_probabilities` / `race_jacobian` are bitwise
  unchanged (#1011).
- `dividends_from_prices` (python `winning.classic`, `StatePricer`, R)
  maps a zero price -- a scratched runner -- to dividend `inf`, which
  `prices_from_dividends` maps back to 0; it returned NaN/`NA`, which the
  round trip read as a missing quote and revived at `nan_value`, so
  `normalize_dividends` was not idempotent. An all-zero book is all
  `inf` (python raised `ZeroDivisionError`). Simulated place prices from
  `skew_normal_place_pricing` are `inf`, not NaN, for runners with zero
  counts. NaN and negative prices, and all positive prices, are
  unchanged (#1009).
- `winning.probit.fit_factor_model` (and so `shares(..., Sigma=, k=)`)
  finishes fits whose alternation ran out of sweeps with Gauss-Newton on
  the same projected objective. An exact rank-1-plus-diagonal Sigma at
  n = 5 was left at projected residuals up to 2e-3 and now fits to
  rounding. Fits that converged on their own are bitwise unchanged
  (#1018).
- `fit_covariance` (python and R; behind `race_probabilities(cov=)`,
  the posterior refit and `top_k` intake) applies the same polish to a
  stage-one start that ran out of sweeps. The polished start replaces
  the fit only if the final projected residual is strictly lower in its
  largest entry and no higher in Frobenius norm; otherwise, and for
  every start that stopped on its own, the fit is bitwise unchanged. An
  exact rank-1-plus-diagonal C at n = 5 was left at projected residuals
  up to 1.5e-3 and now fits to rounding, with python and R agreeing to
  1e-14. The report gains `polished`. A polished fit replaces a stalled
  one that had often degenerated and been routed to GHK, and priced on
  the 2^11 factor nodes it could be less accurate than the stall had
  been (up to 5.7e-4 off a 2^21-node GHK reference against 4.5e-5). So
  `race_probabilities(cov=)` and `abilities_from_race(cov=)` route a
  polished fit of up to 15 runners to GHK at 2^14 nodes, and price a
  larger one (or a call that needs the factor form) on 2^12 factor
  nodes (4096 Halton nodes in R). Every other fit is priced bitwise as
  before. On two 360-covariance sweeps the changed prices (python 95
  and 100, R 103 and 102) cut the median error by 3x or more in every
  family; 4 python and 1 R price came out worse than before, by at most
  1.5e-5. cov= pricing over the sweep takes 1.1x as long in python
  (worst call 0.015 s -> 0.05 s) and 1.2x in R; the inverse 1.1x in
  python (worst call 0.36 s -> 1.5 s) and up to 2.6x per call in R
  (#1051).
- `winning.classic`: the longshot adjustment acts on normalized
  probabilities; it was treating them as decimal odds and adding one,
  so two price lists for the same book priced differently (#918).
- `winning.classic`: the Gaussian copula's `rho` is a correlation in
  [0, 1), so the conditional CDF is `sqrt(rho) z` on `sqrt(1 - rho)`;
  it was being used as a loading. Non-finite or out-of-range values are
  refused (#910).
- `winning.classic`: `solve_for_implied_offsets` iterates to
  `CALIBRATION_TOL = 1e-9` (budget `CALIBRATION_MAX_ITER = 100`) and
  returns the best iterate when it stalls, instead of three fixed
  sweeps that left an atomic law 1.27 points off its target; the browser
  and R ports do the same and the parity vectors and R goldens were
  regenerated (#904).
- Nested coupling of rank three and above is priced in a canonical
  factor basis, so a column sign flip, a rotation or a common shock of
  the coupling is the same race in Python as it already was in the
  browser (#911).
- The pandas adapters write results back by row position, so a frame
  with a duplicated index no longer gets rows cross-assigned (#908).
- The fast MVN CDF of a zero-dimensional problem is the empty product,
  one, in `winning.fastmvn` and the vendored `fastmvn` (#905).
- Ratings labels (`order`, `subset`) are validated before the integer
  cast: bools, strings, NaN, inf and fractional floats are refused
  rather than silently truncated (#915).
- The multinomial probit refuses non-finite designs and means in Python,
  Julia and R rather than reporting a flat ridge for them (#901).
- `GMRFExtremes.argmax_marginals` validates `resolution_tol` (#906).
- The R and Julia ports refuse a matrix where a per-coordinate vector is
  expected instead of flattening it (#903).
- The browser's span and kink metadata accept typed arrays, and Python
  reads kink metadata off numpy arrays (#907).
- The pair-mixture inverse solves the normalized two-runner map; its
  direct branch was minimising an unnormalized gap (#902).

- `winning.certified`: win probabilities of the independent race as
  Arb balls that provably contain the answer, for the normal, Gumbel,
  logistic and Laplace bases. `certified_race_probabilities` integrates
  with Arb's rigorous Gauss-Legendre rule (split at the Laplace kinks)
  and bounds the tails in closed form; it returns 30 digits in under a
  second for small fields and raises rather than return a wider ball.
  `bracket_race_probabilities` is an independent first-order
  certificate that uses only the monotonicity of the survival
  functions. Tests pin both to closed forms (two-runner normal,
  three- and four-runner arcsine orthants, Gumbel as Luce) and check
  the float engine against them: inside 1e-13 for every base. Needs
  `pip install winning[certified]` (python-flint).

- `certified_factor_race_probabilities`: the same guarantee for the
  factor race, U = mu + V f + sqrt(D) eps, on the analytic bases. An
  adaptive tensor Gauss-Legendre cubature over (x, f) whose per-box
  error is bounded by the Bernstein-ellipse theorem, with the integrand
  bounded rigorously on complex boxes; the truncation is bounded by the
  base's own tails. Five runners at rank one take seconds at 16 digits;
  rank two takes tens of seconds. It measures the default factor node
  rule: on a five-runner rank-one field it chose 15 Gauss-Hermite nodes
  and was 4.9e-7 (normal), 2.2e-5 (logistic) and 3.0e-5 (gumbel) off,
  falling to 1e-16 at 101-201 nodes, whatever the lattice size.

- `kink_split=True` (opt-in; default `False`) on `race_probabilities`,
  `race_jacobian` and `race_jacobian_row`: the Laplace base (and the
  exponential power family below beta = 2) integrates on a lattice split
  at every runner's kink, Gauss-Legendre on each piece
  (`races.kink_lattice`). The default uniform lattice is second order
  across a kink: a four-runner laplace race is 4e-4 off at the default
  257 points; with `kink_split=True` it is 3.5e-15 off at the same
  budget. The default path, its results and its compiled dispatch are
  unchanged, bit for bit. The split lattice keeps at most `points // 4`
  kinks (about `2 * points` nodes per factor node at any n) and costs
  1.0-1.7x the numpy default; it has no compiled kernel. Not yet carried
  over: `topk` (likely #267), and the R and Julia ports.

### Issue sweep, October 2026

Fixes from the port-by-port issue sweep. Each block is from the PR that made the changes, and the issue numbers are in the PR bodies.

#### Meta, CI and test infrastructure (#446)

- **CodeRabbit parity coverage (#431).** Path instructions covered only `winning/**/*.py` and `r/**`, so a JS-, Julia- or Rust-only PR got the generic review. Every port root now gets an instruction to compare with the Python reference and its parity checker. A test parses the config and checks that every port root is covered, along with every file under one that is not excluded.
- **factor_ghk truth certification (#433).** Take a crash/retry state with seed 101 at 2^17 and seed 202 at 2^15, rerun at `--truth-m 16`. It compared a 2^17 estimate against a 2^16 one and labelled the result 2^17. Both streams now end at the same count because the shorter one is extended, and `largen_truth()` raises on unequal counts. The committed n=1e3/1e4/1e5 states have equal counts and still load.
- **mlogitfast shipped docs (#142).** The README opened with `dfidx(Fishing, ...)` and the Rd pointed to `dfidx::dfidx`, but neither package is declared. The README now opens with a base-R example, which runs (logLik -52.061, converged), and the benchmark is marked as needing external packages. A new guard scans README and Rd usage for undeclared packages.
- **Benchmarks from an installed artifact (#141).** Before:
  - `winning[benchmarks]` did not install trueskill.
  - The benchmark scripts wrote to `<site-packages>/bench_results`.
  - The 1.6.0 sdist shipped 104 test files that failed collection without repo data.

  Now the extra includes trueskill and output goes to cwd or `--out`. The sdist ships no tests, since the suite needs the repository. CI checks the installed wheel from a scratch directory.
- **Discovery classifier (#80).** A missing `numpyy` used to be downgraded to "optional backend absent". Now only fastrace, jax, matplotlib, mpl_toolkits, pandas and trueskill count as optional, and a test keeps that list equal to what `winning/` actually imports.
- **Verifier worker test (#76).** Exact dict equality failed on a one-ULP residual at zero: 1.1e-16 vs 5.6e-17, in 1 of 284 statistics. Discrete outcomes are still compared exactly; floats are compared to a few ULP.
- **Scalar D everywhere (#84).** `D=1.0` raised IndexError or TypeError in 11 public verbs. All 53 public `D` parameters are now discovered. Each must be driven (scalar equals the full vector; malformed input raises ValueError) or explicitly exempted.
- **v/V swap guard documented honestly (#85).** All-positive loadings are legal because they are gauge-fixed downstream, so they pass as a variance and that swap is silent. The docs now say so and a test pins the limitation. A structural fix (keyword-only or typed arguments) is left open as an API decision.
- **Compiled-path CI (#72).** Before this, no CI job ran the compiled path. The new `native` job builds `rust/fastrace` from the PR checkout and requires 0 skips. Locally the compiled-path files gave 54 passed, 0 skipped, and the dispatching suites gave 742 passed. The fastrace publish workflow now installs and calls every wheel and the sdist before upload.
- **Bulk-window search (#112, partial).** Base evaluations per call drop from 162 to about 112, and the density and slope are no longer computed. Results are bitwise identical over 84 random races and all 47 parity vectors. Speedups for `race_probabilities`, pure numpy:

  | n | 5 | 20 | 40 | 100 | 500 | 2000 |
  |---|---|---|---|---|---|---|
  | speedup | 2.5x | 2.1x | 1.9x | 1.6x | 1.3x | 1.2x |

#### Classic lattice engine (#448)

- **Classic convolution (#404, #405, #406).** The crop branch of `middle_of_density` differenced a PDF twice, so `convolve_two(d, d)` on a 21-atom Gaussian came back with min -0.0171 and mass -0.0006 and raised "too much mass loss". It now crops the CDF, which gives mass 0.9999047 and mean -2.9e-6. `convolve_many([d])` convolved a singleton with itself (variance 0.5 -> 1.0); it is now the identity. `winner_of_many([d])` returned multiplicity `None`, which made `state_prices_from_densities([d])` raise TypeError; that call now returns `[1.0]`.
- **Classic dividends (#423).** The Python `prices_from_dividends` took `1/x` unconditionally, so `[2, 4, -5]` became `[0.909, 0.455, -0.364]` and was calibrated as if valid. It now gives `[2/3, 1/3, 0]`; a zero dividend no longer raises, and an all-infinite book gives zeros.
- **Classic exact dead heats (#418, #362, #348, #373).** The engine kept only the minimum's CDF and its *mean* multiplicity. That broke four cases:
  - A compact-support pair priced `[0.9167, 0.0500]` against an exact `[0.95, 0.05]`.
  - Twenty iid three-atom runners summed to 0.887.
  - Identical runners at offset 0.5 summed to 1.114.
  - A singleton shifted +19 on a uniform law priced 0.771.

  The engine now computes `P_i = sum_t f_i(t) int_0^1 prod_{j!=i}(S_j + u f_j) du`. That is exactly the equal-split claim, and n//2+1 Gauss-Legendre nodes integrate it exactly. The lattice is padded by L-1 atoms, and `integer_shift` puts overflow on the boundary atom. Every fixture now matches closed forms or brute-force enumeration to 1e-14 in Python, Rust, R and the browser. State prices sum to 1, where they used to sum to 0.99998675. That old total was pinned in three boundary tests as "lattice truncation"; those tests now pin the contract they state, a sum of one.
- **Classic inverse (#369 and convergence).** Each iteration is now a defect correction, `a += T^{-1}(p) - T^{-1}(P(a))`. Its fixed point is therefore the exact forward map. Previously the inverse converged to the table's own bias (1e-2 on a three-atom law). After 10 iterations the round-trip error is 2e-9 on a three-atom law and 1e-14 on the parity skew-normal. At the default 3 iterations it is 2e-7 to 3e-6 (the old code gave 2e-6 to 8e-5). The low-level default guess was `range(L/3)`, which sized the race by lattice width; it is now one zero per price. The parity vectors `classic_ability` and `classic_state_prices` and the R goldens are regenerated: abilities move about 1.5e-3 lattice units, prices about 3e-6. Only those two keys of `parity/vectors.json` changed.
- **Compiled classic kernels.** They are renamed `classic_exact_state_prices` and `classic_exact_calibrate`, so a fastrace wheel built before this change is never dispatched to. Built locally, they match the pure path to 2e-16 on the forward map and 1e-13 on the inverse.
- **Classic input contract (#339, #377).** Densities are validated and normalised in every port. Raw counts now price the same as frequencies; previously the 10x fixture priced `[0.894, -61.07, -2.82]`. Negative, non-finite and even-length vectors are rejected, and so is L <= 2, where `_low_high` pins every offset to one point. L = 3 round-trips. Target prices are normalised, so `p` and `c*p` give the same gauge-free abilities to 1e-12. Previously a 10% overround moved abilities by up to 0.90 lattice units, and a 10x book came back as an all-tie race.
- **Logistic base (#136).** The left tail cancelled, so NumPy priced `[0, 25, 50]` at 7.30e-19 / 9.24e-44 against the compiled 8.99e-19 / 1.86e-38. The reflected density now agrees with the compiled kernel and with quadrature to 1e-6 relative.
- **Skew-logistic base (#108).** Below alpha of about 0.029 the span overflowed to inf and every race came back NaN. At alpha = 0.001, 49% of samples were -inf. The tail also cancelled at alpha = 1: 14% low at a 25-sd gap in Python and 16.5% low in Rust. The base is now log-domain throughout and finite for alpha = 0.001 to 1. alpha = 1 matches the logistic to 1e-8 on both paths.
- **Skew-normal base (#399).** Standardization overflowed for |a| > 1.34e154, so the leader's share jumped from 0.665 to 0.982. It now uses `hypot`, and every saturated shape prices identically in Python, Rust and the JS ports.
- **failure_base (#389, #135).** width = 0 gave NaN, and width = -1 gave finite probabilities with positive own-slopes; both are now refused. The base also lacked a span, so at temperature 0.5 and offset 20 it priced `[0.678, 0.249, 0.073]` against `[0.515, 0.300, 0.185]` from subset enumeration. It now declares a span covering the lump: TV is 9e-5 at offsets 20 and 30, and the span stays `(12, 12)` at ordinary offsets.
- **Harville top-k (#384).** `softmax([1000, 0, 0])` gave a top-3 summing to 2. k >= n now returns ones, and an exact zero weight now matches the limit of 1e-300.
- **Student resolution (#385, #386).** For the bulk window at nu = 2.1, error rose from 9.4e-6 at 2001 points to 3.8e-3 at 4001. It now falls from -8.7e-7 to -3.1e-9 over 2001 to 32769 points, and the under-resolution warning fires where it applies. `top_k_probabilities` with Student nu <= 3 used to raise at every point budget. It now matches quadrature to 5e-7, with a warning that delta was relaxed.
- **exponential_power_base (#103).** beta < 1 had TV 0.058, slopes of the wrong sign and an inverse that did not converge. Those values are now refused with an explanation; beta >= 1 is pinned accurate.

#### Likelihoods and ratings (#449)

The notes here repeated the R ports (#450) section verbatim (#612); see PR #449 for this area's changes.

#### R ports (#450)

- **R top-k/race shape contracts (#319, #343, #441).** `D = c(1, 4)` at n = 4 priced `D = c(1, 4, 1, 4)` in the top-k, rank and inverse doors, and a 2-row `V` was recycled (membership change up to 0.19); a zero `D` in the race door crashed in `.bulk_window`. `n_iter = 0` ran two updates and reported zero. Now every door validates `D`/`V`/`n_iter` (python's `as_idio`/`as_loadings` contract) and `n_iter = 0` returns the initializer with its own residual.
- **mvtnormfast: scrambled Sobol at any rank (#143).** Rank 7 indexed a missing seventh Halton prime and errored; rank 4 was 1.06% high at 8192 points. Base-R scrambled Sobol (Joe-Kuo direction numbers as scipy ships them, linear matrix scramble + digital shift from a private generator, user RNG untouched) up to 64 dimensions; ranks 6-8 now within 1% of exact, rank-4 fixture 0.74% (python's own 2^13 rule scatters 0.32% across scrambles).
- **mvtnormfast dense fallback (#437).** `mean = c(0, 1)` at n = 8 was recycled by mvtnorm (9.6e-4 vs 2.31e-2); now refused like the structured path.
- **R MNP fitters (#388, #419, #324, #435, #215, #355).** Every rank-4 fit died in setup on a four-prime Halton table; the node dispatch used the raw row norm (fixture 0.16517 vs exact 0.151494); a double-choice observation cancelled a no-choice one and choices slid across ids; `mlogit_fast` priced rows by position (nll 0.0342 vs 23.94 for the same labelled data). Now: lazily built 2^10 Sobol in r+1 dims, the centred pairwise-safe statistic, choices keyed by id with exactly one per observation, and canonical (id, alt) order.
- **R `tree_from_linkage` one-leaf tree (#382).** An empty linkage returned `D = numeric(0)`; now `D = 1` and probability 1.
- **R `polish_race` controls (#426, #364).** Group member `-1` capped the complement and `0` produced a vacuous row reported as zero violation; `tol` was dead and `max_iter = 0` still ran thousands of evaluations. Members are validated; `max_iter` bounds every phase (python passes `maxiter` to each SLSQP attempt) and `tol` sets the thresholds (defaults reproduce the old fixed values).
- **R `fit_covariance` (#407, #427).** The absolute floor `1e-3 * mean(diag)` inflated a 2e-8 contrast variance 33,333x; an exact rank-2-plus-diagonal matrix stalled at a non-global start (contrast residual 0.159, degraded). Now a per-runner floor 1e-3 * max(C_ii, 1e-6 mean) with the lower-bounded solve, and python's multistart rescue; both fixtures are reproduced to ~1e-8. The multiplier is deliberately 1e-3, not python's 1e-6: 1e-6 made a degenerate full-rank fit's conditional races 32x sharper, one forward 11x slower and the degraded gumbel inverse ~4 min without converging (base 4 s, now 4.3 s).
- **R calibration extended offsets (#393).** A runner 500 units behind turned a 75/25 pair into 50/50. Python's `state_prices_from_extended_offsets` is ported; values match python to 1e-12.
- **Normal survival cancellation (#96).** `1 - ndtr(z)` / `1 - pnorm(z)` made a 20-sd longshot ~95x too unlikely in python, R and the browser; all three now evaluate the upper tail directly (span result exact to 1e-15 relative, as rust).
- **Base-aware bulk window in R and the browser (#106).** A custom Student-t(3) race missed its first share by 1.2e-4 at any point count; both now port python's `_bulk_window` (caller's survival, bracketing, delta relaxation, span pad), 1.6e-8 from the SciPy reference.
- **Overflowing target rescue in R, browser, julia (#326).** `[4e307, 2e307, 1e307, 1e307]` was refused; now inverts to the abilities of `[4, 2, 1, 1]`, as python. The `inv_p_huge` divergence waiver is gone.

#### Julia ports (#451)

The notes here repeated the R ports (#450) section verbatim (#612); see PR #451 for this area's changes.

#### Rust ports (#452)

The notes here repeated the R ports (#450) section verbatim (#612); see PR #452 for this area's changes.

#### Factor core (#453)

- **Shared input contract** (`winning/shapes.py`): new `as_points` (a lattice is a whole number >= 2), `as_target` (finite, 1-D), `as_factor_law` (validated, relative, zero-weight nodes dropped); `as_weights` divides by its max before summing. Re-vendored into `python/fastmvn`.
- **Weights (#263)**: `[1e308, 1e308]` overflowed to a zero rule and priced NaN; the Plackett–Luce node branch accepted `[2, -1]`. Both fixed in Python, R and both JS trees.
- **Zero-mass nodes (#416)**: zero-weight atoms at f = ±100 widened the core's window until every spike was missed, and the recovery path priced the default factor law (0.46 off); the standalone JS returned NaN. Null nodes are dropped; the fallback keeps (F, W) and reports the failed total.
- **Lattice size (#444)**: `points` 0/1 gave ZeroDivision / IndexError / a silent 257-point fallback (Python), "use the default" / NaN (JS), BoundsError (Julia), NA (R). Refused now in Python, R, Julia, standalone JS.
- **Non-finite targets (#110)**: NaN passed `p <= 0` and the pair closed form certified NaN abilities `converged=True`; `[1, 1e-17]` gave `±inf` (Python) / NaN (browser). Refused / fixed in every port.
- **Loading gauge in the inverse (#70)**: `V + 100` turned a 7e-8 inversion into residual 33.8 (Python) and a 94-unit miss (JS). Centred first.
- **Unit equivariance (#100)**: top-k residual 690 at c = 1e-2; block share error 0.40 at c = 1e-3; Nested/Tree 0.40; Julia log residual 51.6. All now scale-invariant to 1e-8 or better across c = 1e-6..1e6.
- **Top-k window (#370)**: absolute 1e-12 sd floor made top-1 raise "membership 66.9" at c = 1e-18. Window search runs in standardised units (Python, R, browser, Julia).
- **Top-k factor nodes (#340)**: fixed qa = 15 missed the race by 10.7 points on a sharp rank-1 field and broke rank-2 rotation invariance by 1.3 points. Default now follows the race's rule (top-1 = race to 3e-16; rotation 2e-4).
- **Bottom-k (#365)**: `1 - top_k(n-k)` returned 0 for a 7.7e-24 last place; direct now.
- **Ridge convergence (#353, #105)**: impossible boards reported `converged=True` at residual 1.57 / 3.11. Now requires stationarity and the nesting necessity.
- **Warm-start gauge (#360)**, **fractional ranks (#317)**, **middle-rank symmetry (#378)**, **post-clip invariants (#99)**.
- **Structure dispatch (#89)**: Python inverse refuses a second covariance, refuses base/temperature on hierarchical grammars, honours `n_iter`. R and browser: same, plus window/delta forwarding, refusal of dropped controls, n_iter/tol/returnInfo reaching every grammar.
- **ordered_probabilities k=1 (#73)**, **two-runner removal (#411)**, **capped removal lattice (#269)**: 5.1-point error at raw row mass 1.00025 now refined to exact.
- **polish_race (#104)**: returned the original violating race silently; now restores feasibility first (pair cap lands on ±0.9062) and reports converged/feasible/status.
- **Tree Jacobian (#350)**: Gram cross-cluster term moved 0.2467 → 0.1792 with an irrelevant root shock; exact forward derivative now.
- **Block Sobol budget (#392)**: qa above 9 was silently capped at 1024 nodes at rank >= 3; refinement now works (rank-6 rotation 3.6e-3 → 7.5e-5).
- **Tree.from_linkage (#430)**: absolute 1e-10 leaf floor changed near-duplicate monotone linkages (0.556 for Φ(1) = 0.841); exact 2h² now, height-0 refused, same in Python/R/browser.
- **Temperature (#424)**: negative/NaN silently priced the hard race; refused.
- **Square V (#71)**: documented and pinned.
- Small: the core inverse gained the dominant-pair damping gate (gauge-centring moved one rank-2 field onto its two-cycle); `bottomKProbabilities` left the browser forwarder exemption table since it no longer forwards.

#### Browser (JS) port (#454)

- **Browser quadrature orders (#442).** `qa: "15"` built `new Array("15")`, a one-node rule, and priced a different model (0.116 share error). Orders are validated integers everywhere.
- **Browser boundaries (#334 #440 #438 #329).** Typed arrays coerced nested arrays to NaN (crash in classic, wrong rank in races, every name cap dropped in polish); non-finite/empty abilities reached the top-k lattice; NaN classic offsets became near-certain favourites. Shared `asAbilities`/`asFiniteVector` doors; typed and plain inputs agree bit for bit.
- **Iteration budgets (#401 #413 #421 #428).** 0/NaN skipped solves (27-point miss in classic), Infinity froze the page. All solvers require finite positive integers; block inverse reports steps taken and stops when no step is accepted.
- **Top-k effective pair (#408).** Ported python's top-two damping and adaptive sweeps: #151 fixtures go from 3.84-point misses to 3.1e-9 / 9.5e-9 residuals.
- **Tree topology (#328).** Parent cycles hung forward/Jacobian/inverse in browser and python; validated in linear time.
- **Factor rules (#290 #325 #209 #374).** Half rules refused; forward and Jacobian share one rule chooser (FD gap 0.058 -> <1e-6); structured Factor keeps caller F/W; pair shortcut includes the rule mean and is verified by the forward for caller rules (8.2/12.2-point misses, 21.8 in python).
- **Inverse contract (#387 #354).** Target validated before structure dispatch (no more +-230 "inverses" of zero shares); warnings on non-convergence; true iteration counts.
- **Bulk window (#380).** Callable bases set the window: Student-t(3) error now falls with points (1.05e-3 TV floor removed).
- **polishRace (#379).** KKT stop: nearest feasible race (distance 2.7827 vs 3.0299 before), active set reported.
- **Linkage (#361 #346).** Asymmetric distance matrices refused; cutLinkage matches scipy maxclust on tied heights.
- **Demo helpers (#337 #341 #357 #383 #375 #394 #287).** structureCov covers all grammars; fitGrammar refuses invalid covariances, preserves pair contrasts, is scale equivariant (to 1e-9 over 1e-4 scale) and label-free on tied spectra; MC/GHK/ME floors relative; MC factorised in the race quotient (common-mode contrast 1.5 -> 2); Mendell-Elston ties broken by label-moving keys (browser and python).
- **Standalone factor engine (#198 #210 #254 #330 #331 #349 #358 #371 #391 #428 #443).** Validated D/V/F/W/nIter; lattice refined to half the smallest sd (tie density 10.3% error, deletion rows 9-13 points, home page 0.2 points all gone); deletion row masses checked; analytic skew-normal slope (alpha=400 round trip 0.014 -> 1.6e-10); pair solved against the forward; top-two damping and returnInfo/warnings; represented factor law (89-point miss at V*100 gone); normalised-share Newton slope (21-point lattice 22-point miss -> 4e-10). Python `abilities_from_probabilities_factor` gets the same represented-law and quotient-rule fixes (now also gauge-free) and `tie_densities` the same refinement.
- **Pages (#351 #398 #400 #391).** fit.html draws the fitted mixture for the selected base and states the pi/sqrt(6) temperature; circuit.html uses centred loadings; pages import factor_race v=4.

- `qmc_ghk(..., cov=)` validates the matrix it is handed (#102). The
  registry lets an explicit `cov=` skip `as_loadings`/`as_idio` on the
  promise that the method checks it, and it checked only the shape: an
  asymmetric matrix and its transpose priced two different races
  (`[.265, .451, .284]` against `[.334, .309, .357]`), a NaN matrix
  returned NaN probabilities, and `V`/`D` passed alongside were dropped
  silently. It now goes through `_validate_covariance` like every other
  covariance door, and `cov=` with `V` or `D` is refused.

- The #300 overflow rescue in `abilities_from_race` runs under
  `np.seterr(over="raise")`. Its trigger is the overflowing trial sum,
  which raised `FloatingPointError` before the rescue could act, so
  both ratings filters crashed on `[1e308] * 3` for a caller with
  strict float errors.

- `parity/check_divergence.py` tells an incomplete toolchain from a
  broken port. The R runner exits 77 when `jsonlite` is missing, and
  the scan treats that as absent rather than failed; every Windows CI
  runner has `Rscript` without `jsonlite`, which turned three scanner
  tests red there. `--require-all` makes any absence a failure, and the
  parity job, which installs all four toolchains, passes it.

- Evidence is a density on the contrast space, and rescaling it now
  costs what it should (#95). `_cardinal_observation` multiplied the
  observation by `lengths_scale` and returned `log_jac = 0` on the
  identity path, so evidence rose without bound as the scale fell. The
  documented `tune_history(tune=("lengths_scale",))` was therefore
  selecting COLLAPSE: an ordinary four-runner example ran to
  2.449979443e-10.

  A centred margin observation has `n - 1` free coordinates, so the
  `* s` step costs exactly `(n - 1) * log(s)`. On the reported
  four-runner example:

  | `lengths_scale` | was | now |
  |---|---|---|
  | 1 | -5.98403637 | -5.98403637 |
  | 0.1 | -3.81841137 | **-10.72616665** |
  | 0.001 | -3.79653856 | **-24.51980439** |

  The scale factors out of any transform -- `L -> g(L) -> * s -> centre`
  -- so the term is the same whatever `g` is. The per-coordinate `g'`
  terms keep their existing convention, which is what makes a
  compressive transform comparable to a gentler one; only the SCALE
  exponent moved, from `n` on the transform path and `0` on the
  identity path to `n - 1` on both.

  The test that matters is the consequence, not the constant: on 60
  synthetic five-runner races generated at a KNOWN scale of 0.8,
  evidence used to rise monotonically as the scale fell and put its
  argmax on the grid edge at 0.05. It now peaks at **0.8**, in the
  interior. A non-positive `lengths_scale` is refused, since `log(s)`
  is in the answer -- and so are `nan` and `inf`, which slipped past
  `s <= 0` and returned NaN evidence and NaN posterior means.

  The callable-transform path broke the same invariant. Margins are
  lengths behind the winner, so the winner's coordinate is pinned and
  the determinant is `s^(n-1) * prod_{j != winner} g'(L_j)`; the code
  summed `log g'` over all `n`, the pinned one included.
  `transform=lambda x: 2*x` at scale 1 and `lengths_scale=2` are the
  same observation, and returned identical posteriors but evidence
  -9.77394765 against -10.46709483 -- exactly `log(2)` apart. They now
  agree to 1e-8, on the individual and the team node. The asinh path is
  unchanged whenever the winner's margin is zero, since its
  `g'(0) = 1`. The ratings layer has no R, browser, Julia or Rust port,
  so there is nothing to bring into parity.

- A belief the caller declared perfectly known survives the evidence now
  (#78). `as_variance` documents zero as "a perfectly known quantity"
  and both updates accepted it; `update_market` then divided by it and
  returned NaN. Worse than the contract being unmet: **one** zero
  coordinate returned NaN for **every** runner, so a single known skill
  destroyed the whole posterior.

  The limit is not singular. With `u = 1/(1/v + 1/tau2) -> 0` and
  `b = m/v + y/tau2 -> inf`, the PRODUCT tends to `m` exactly -- it was
  simply evaluated as `0 * inf`. The closed forms

      u  = v*tau2 / (v + tau2)
      ub = (tau2*m + v*y) / (v + tau2)

  agree with the naive ones to every printed digit wherever `v > 0` and
  are finite at zero. The non-uniform-`tau2` branch inverted
  `diag(1/v)` instead, so it now solves the free block as the
  CONDITIONAL given the known coordinates, which is what a zero-variance
  prior means.

  `update_winner`'s means were already right -- `m + v*g` cannot move a
  coordinate with `v = 0` -- but its variance floor handed that
  coordinate 1e-6 of uncertainty it had just been told did not exist. A
  belief could not stay known across an update. The floor now applies
  only where `v > 0`, which is where it exists, to keep a downstream
  `1/v` finite.

  Measured as a no-op on the ordinary path: over 12 market fixtures
  spanning both `tau2` branches at n = 3 and n = 5, and 24
  `update_winner` fixtures over both bases, the outputs are
  BIT-IDENTICAL to before. One test pins values read off the pre-fix
  code, and another requires the v = 0 answer to be the limit of
  v = 1e-2, 1e-4, 1e-6, 1e-8 rather than a special case bolted beside
  it.

- `research/polysemy_pilot/exact_analyze.py` promised the checkout and
  could deliver the installed copy (#305). The comment says the repo
  root "goes ahead of site-packages" so the script "always reads the
  tree it sits in", but the guard inserted the root only when it was
  ABSENT. Already present and behind site-packages -- which is what
  `pip install -e` plus a plain `python script.py` produces -- and the
  import took the installed `winning.factor.core`, silently, with the
  documentation saying otherwise.

  Every occurrence is removed and the root inserted at index 0, so the
  promise is kept rather than stated.

  The regression puts a DECOY `winning.factor.core` ahead of the root
  and checks which copy the script imports, because that is the only
  convincing test of the claim. It runs from a NEUTRAL cwd: from the
  repo root `python -c` puts the checkout at `sys.path[0]` itself and
  the decoy never wins, so the defect is invisible exactly where a
  developer would look for it. A first test asserts the decoy really
  does shadow, otherwise the second would pass however the script
  behaved. Sabotaged back to the old guard, two of the three fail.

  The same conditional-insert appears twice more, in
  `research/qpo/run_closed_loop.py` and `research/qpo/snapshot.py`.
  Both left alone: they add an external directory that no installed
  package shadows, and neither claims precedence.

- `structureCov` described a different race from the one the kernels
  price, as soon as the cluster labels were not 0, 1, 2 (#306). Labels
  are arbitrary comparable values and every tree kernel remaps them
  densely; this read them as tree-node INDICES. Relabelling 0,1,2 to
  10,20,30 sent each lookup past the end of `parent`, so the ancestor
  set came back empty and every shared factor vanished -- a covariance
  0.52 out, silently, while `treeRaceProbabilities` returned the same
  prices as before. Negative and string labels threw
  `anc[...] is not iterable`.

  This is the browser twin of the python defect fixed in #146/#251. The
  remapper existed and was private to `blocks.mjs`; `clusterIndex` is
  now exported and `structureCov` calls it, so one place decides what a
  label means. A private copy of a shared rule is the same shape as the
  gauge-centering defect: the module that had it did not stop the
  module that lacked it from shipping.

  Checked end to end, not just for self-consistency: a 400k-path Monte
  Carlo sampling from `structureCov`'s covariance reproduces
  `treeRaceProbabilities` to 1.0e-3 against a 1.6e-3 noise floor, and
  does so identically for integer, offset, negative and string labels.
  The regression also asserts the fixture's ancestor factors contribute
  0.52, since a tree whose ancestors contributed nothing would pass a
  label-invariance test however it was indexed.

- `Tree.from_linkage` checks the premise it was built on (#133). Its
  docstring says the cophenetic increments are "nonnegative by linkage
  monotonicity" -- and nothing checked that. `centroid` and `median`
  linkage routinely invert (9 of 40 random 8-point centroid linkages
  here), and `max(lam2, 0.0)` then clipped the negative increment away,
  returning a tree whose implied covariance is NOT the cophenetic one
  the method promises. The gap reached **0.029** in covariance and
  **1.4 percentage points** on a head-to-head price, silently.

  A tree race is a nested variance decomposition, so a merge below its
  own parent has no representation in one. It is refused, with the
  size of the worst inversion, how many nodes invert, and what to do
  instead -- a monotonic method, `scipy.cluster.hierarchy.is_monotonic`,
  or an explicit `parent`/`strength`.

  Measured: the criterion agrees with `is_monotonic` on all 240
  linkages tried, with zero false refusals, and what is accepted still
  reproduces the cophenetic matrix to 2.2e-16 across 137 cases. The
  exactness check excludes merges above the `h = 1/sqrt(2)` horizon,
  where correlations are floored to zero deliberately and documented
  as such -- a first version of that check reported a 2.31 "error" that
  was entirely that floor.

  The R constructor `tree_from_linkage`, and `tree_from_hclust` through
  it, still clipped -- the same inverted linkage errored in Python and
  priced in R. It now refuses with the same message, node and size,
  pinned by one three-runner fixture tested in both languages. The
  browser's `treeFromLinkage` clipped too -- returning `D = [1, 1, 0.5]`
  for a unit-variance model -- and now refuses the same way, checked in
  `parity/check_js_api.mjs`.

- The browser's Mendell-Elston approximation depended on the contestant
  LABELS (#287). Sequential moment matching conditions one coordinate
  at a time and pretends the remainder is still normal, so the order
  decides the answer; `mendellElstonOne` applied it in raw contestant
  order while python's `_order_variables` sorts hardest-first. Permuting
  a four-runner race, evaluating it, and undoing the permutation moved
  a share by **3.9 percentage points**.

  The browser now fixes the order once from the initial moments, as
  python does: ascending `m_k / sqrt(S_kk)`, which is python's
  descending `a_t / sqrt(C_tt)` under this port's opposite sign
  convention -- smallest survival probability first, while the normal
  approximation is still exact.

  It is not merely self-consistent now. Against
  `winning.methods.orthant_extra.mendell_elston` on the reported
  fixture the browser agrees to **4.3e-15**, where before it was 3e-2
  away; and four permutations of that race return bit-identical
  shares. Exact ties stay order dependent, here and in python: two
  equally hard constraints have no canonical precedence.

  This is what `docs/converge.html` draws as the Mendell-Elston arm.

- The browser race and its analytic Jacobian priced a different race
  depending on the GAUGE of the loadings (#303). Adding the same
  loading to every contestant adds one common Gaussian shock to every
  performance and cannot move an argmin, so it must not move a
  probability. It moved a priced share by **0.0141** and a Jacobian
  entry by **0.0199**.

  python, R, julia and the standalone javascript copy all gauge-fix
  `V -> V - colMeans(V)` before anything reads the loadings. The newer
  `docs/js/winning/` API did not, in either `races.mjs` or
  `polish.mjs`. #139 fixed the standalone copy and this one was left
  behind, which is the recurring shape: an issue names the port the
  reviewer ran.

  The sharpness statistic had the same root. It decides the node family
  and the node order, and it was `max_i |V_i| / sqrt(D_i)` on the RAW
  rows -- missing both the centering and the `sqrt(2)` of the
  pairwise-safe bound `sqrt(2) max_i |(PV)_i| / sqrt(D_i)` that python
  and R dispatch on. So two of the three decisions the loadings feed
  were gauge-dependent, and the third was reading a statistic that can
  miss a sharp pair.

  `gaugeCenter` now lives in `core.mjs` beside `asLoadings`, because
  two modules needed it and the module that had it privately did not
  stop this one shipping without it. Centering also happens BEFORE
  `polish.mjs` computes `hasV`, so a constant loading column now reads
  as what it is -- the independent race.

  Checked, not assumed: `topk.mjs` was already invariant to 1.1e-16 and
  needed nothing. `blocks.mjs` takes a scalar block loading rather than
  a factor matrix, where a common shift genuinely changes the
  within-cluster correlation, so the invariance does not apply. All
  three parity harnesses still match the python reference, and the two
  new invariance guards fail on sabotage (1.96e-6 and 7.53e-3) against
  a fixture whose loadings move the race by 0.39 -- a near-centered
  fixture would have passed against the broken code.

- Every tracked javascript module is checked to PARSE
  (`tests/test_browser_modules_parse.py`). #275's marker sweep finds an
  unresolved conflict in any text file without a toolchain, which is
  the first net. It is not sufficient: resolving a later conflict in
  `parity/check_js_api.mjs` by keeping both sides dropped one closing
  brace, so there were no markers left, the sweep was green, and the
  file still did not parse. A conflict resolution is exactly when a
  brace goes missing. This asks node, so it skips where node is absent
  -- the second net, not the first.
- The probit variance floor now scales with the covariance it floors
  (#101). A race is unchanged by the unit its performances are measured
  in: scale every utility by `c` and every variance by `c**2` and the
  shares are the same numbers. The `D=` path had that exactly; the
  `Sigma=` path did not.

  `factor_model_projected` floored `D` at an **absolute** `1e-8`, so
  `Sigma = 1e-12 * I` came back as `D = 1e-8` -- the variance inflated
  ten-thousandfold -- and the shares collapsed from
  `[0.6085, 0.2626, 0.1288]` to `[0.3360, 0.3330, 0.3309]`, a near coin
  flip. The same race written with `D=` was exact at every scale.

  The rule was already settled 300 lines below, in `fit_covariance`:
  *"the floor is RELATIVE to each runner's own variance, not an
  absolute multiple of the mean ... An absolute floor destroys
  near-singular contrasts."* That fix was made in one of the two places
  this file floors a variance and not the other -- the same shape as
  every cross-port defect this week, except both copies are in one
  file.

  The MULTIPLIER is unchanged, so at unit scale the floor is the same
  ORDER it has always been -- but not the same number, and the
  difference is worth stating precisely rather than claiming none.
  Across 24 fits at n = 3, 5, 8 and rank 1 and 2, `D` is identical in
  22. In the other two the old floor was BINDING, and because those
  covariances have `diag(C)` near 1.6 the relative floor sits slightly
  above the old absolute one, so `D` rises by 1.2e-8 and the shares
  move by 1.0e-3. That is the fix doing its job -- the floor is tied to
  the runner's own variance now rather than to 1 -- not a side effect,
  and it only appears where a variance was already at the floor, i.e.
  already degenerate.

  `diag(1e-8, 1e-8, 1)` still keeps `Var(X1 - X2)` at exactly 2e-8
  rather than raising it, and scale invariance now holds to 1e-12 over
  nine decades, `1e0` down to `1e-9`.
- `structure=` describes the covariance; it no longer silences the
  numerical knobs (#89). `race_probabilities(..., structure=...)`
  dropped `points`, `window` and `delta` at the front door, and
  `dispatch_probabilities` dropped `points` a SECOND time recursing
  into `Independent` and `Factor` -- it is a named parameter there, so
  it never reached `**kw`. A caller asking for resolution got the
  default in silence: `points = 17`, `257` and `2049` returned
  byte-identical answers on a `Blocks` race, and a lattice too coarse
  to resolve the field never raised the mass defect it should have.

  `window` and `delta` join the REFUSAL list rather than the forward
  list for the hierarchical kernels. They choose their own window per
  cluster and take neither argument, so forwarding them would have
  dropped them silently -- the same defect one level down. `base`,
  `temperature` and `return_slopes` were already refused there for the
  same reason, and the message now gives the right reason for each
  group: a model-level refusal and a lattice-level one are not the same
  sentence.

  `structure=` together with `V=`, `D=`, `F=` or `W=` is refused.
  Both describe the covariance, and the front door answered one of them
  silently -- forward dropping the caller's `V/D` while the inverse
  could keep `V` and replace `D` from the structure, so a target
  inverted one way did not reprice the other.

- The browser's `hermiteNodes` built the whole `order ** rank` tensor
  and pruned it afterwards (#268), which is the defect python closed in
  #155 and this port kept. `Math.max(...W)` spreads every weight as an
  argument list, so rank 5 at order 15 -- 759,375 nodes -- died with
  `RangeError: Maximum call stack size exceeded` before pruning ever
  ran. Rewriting that one line as a loop only moves the wall: rank 5 at
  order 41 is 115,856,201 nodes to build and then throw away.

  The rule is now built one dimension at a time, as python's is. A
  partial product whose weight cannot reach the threshold whatever the
  remaining coordinates contribute -- each at most `wmax` -- cannot be
  in the answer, so it is dropped as soon as it appears. The kept set
  and its ORDER are exactly the full tensor's, because the test for a
  partial product is implied by the test for every full product
  extending it and the loops extend in the tensor's own order.

  Measured against the python reference: 20 rules over ranks 1-5 and
  orders 3-15 agree in nodes, weights AND order. Rank 5 at order 15 is
  83,757 nodes in 15 ms where it used to raise; rank 5 at order 41 is
  1,061,871 nodes in 192 ms, from a tensor of 1.16e8.

  `hermiteNodes` now also refuses a non-integer or non-positive rank or
  order rather than looping on `Math.pow(order, k)`.
- Browser factor APIs accepted a ragged `F` and a mismatched `W`
  without a word (#290). `condMeans` dotted each node row against the
  loadings over the ROW's own length, so the rank was whatever each row
  happened to be:

  | input | before | now |
  |---|---|---|
  | uniformly short `F` | priced a LOWER-RANK model, 0.46444 where the rank-2 answer is 0.38173 | refused |
  | ragged `F` | a different rank at each quadrature node, still finite and normalised | refused, naming the node |
  | extra weights | silently ignored | refused |
  | too few weights | `NaN` | refused |

  `asFactorNodes` and `asWeights` are now the one place those rules
  are decided, beside `asLoadings` and `asIdio` -- `asWeights` carrying
  python's own name for it. Every node carries
  exactly the loadings' rank, there is one finite non-negative weight
  per node, and the weights are normalised -- so `W` and `c*W` are the
  same law here too, as python's `as_weights` makes them.

  The same contract covers `raceJacobianExplicit`, which repeated the
  row-length loop, so `raceJacobian`, `polishRace` and
  `abilitiesFromRace` no longer differentiate or invert a different-rank
  model than the forward prices.

  Normalising the weights closed something nobody had reported.
  `raceJacobian` was SCALE-dependent here too: `J(W)` and `J(10W)`
  differed by 1.473, the same defect as #281 but in this tree rather
  than the standalone `js/factor` module. They are now identical, and
  the already-normalised answer is bit-identical to before.

  python refuses all of these already -- `np.asarray(F, float)` will not
  build an array from ragged rows and a wrong rank fails the matmul
  against V -- so this was the browser guessing alone. Distinct from
  #232 (the shape of V).
- A `Sigma=` supplied to `winning.probit` now goes through the same door
  as `cov=` (#102). It went straight to `fit_factor_model`, so an
  **indefinite** matrix -- eigenvalue -1 -- returned shares of
  `[1.0, 0.0]`, and an asymmetric one returned a plausible
  `[0.6485, 0.3515]`. Neither warned. A factor fit of a matrix that is
  not a covariance has nothing to be checked against, so the check
  belongs before the fit, not after it.

  The validation already existed, inside `fit_covariance`. It is now
  `winning.factor.core._validate_covariance` and both callers use it,
  so the squareness, finiteness, symmetry and PSD rules are decided
  once. Private, because `tests/test_port_surface.py` requires every
  PUBLIC factor verb to declare its status in every port and a
  validation helper is not a modelling verb -- `probit` already reaches
  across for `_projected_sq` the same way.
  The message names the argument the caller actually wrote, so a
  `Sigma=` mistake is not reported as a problem with `cov=`.

  `_prepare` is the single place `Sigma` enters, so `shares`,
  `utilities_from_shares` and `removal_shares` all inherit it -- with a
  test per verb, since inheriting it is the claim.

- The standalone javascript factor inverse depended on the SCALE of the
  quadrature weights (#281). `W` and `c*W` describe the same factor
  law, and the forward already knew it: it normalises its accumulated
  shares, so `p` was invariant to 1e-16 under any positive rescaling.
  But it returns the own-slopes UNNORMALISED and the inverse divides
  those by the normalised probabilities, so the Newton derivative
  carried a factor of `c` and only the inverse moved. A self-generated
  target repriced **0.164 away** after fifty iterations at `c = 0.1`,
  with no error -- a calibration failure that looks like a hard
  problem.

  `js/factor/factor_race.mjs` now normalises and validates `W` at its
  entry boundary, in both the forward and the inverse, with the
  contract `winning.shapes.as_weights` states: finite, non-negative,
  positive total. python's helper has the same internal mismatch and is
  saved by its front door, `races._setup`; this standalone module had
  no such boundary and now has one. Scaling the slope by the forward
  total instead would also work, and is deliberately NOT done -- python
  does not, and a silent divergence between ports is worse than either
  behaviour.

  Measured across twelve orders of magnitude, `c` from 1e-6 to 1e6, the
  inverse now reprices to 2.49e-7 at every scale -- the same number, not
  merely a similar one. The boundary also settles zero, negative,
  non-finite and wrong-length weights, each of which previously reached
  the kernel.

  The deployed copy `docs/assets/js/factor_race.mjs`, which
  `docs/fit.html` imports, is byte-identical as it must be.
- R's `race_jacobian` depended on the SCALE of the factor weights --
  #281's defect, in a third place. `W` and `c*W` describe the same
  factor law; the forward divides its accumulated shares by their total
  and was invariant either way, but the Jacobian does not, so `J(W)` and
  `J(10W)` differed by **1.473**. A Newton step scaled by the spelling
  of the law rather than the law.

  `.race_setup` now normalises `W`, as python's `_setup` does through
  `winning.shapes.as_weights` and as `abilities_from_race` already did
  for itself a few lines further down -- the rule was in the file, just
  not at the door. A weight that is not finite, is negative, or whose
  total is not positive is refused rather than normalised into
  something plausible.

  Found by sweeping the pattern after fixing it for the browser: the
  same defect is in `js/factor/factor_race.mjs` (#281) and
  `docs/js/winning/polish.mjs` (#290). julia's forward is already
  invariant and it has no `race_jacobian`, so it is clean -- a finding,
  not an omission.

  The same sweep found #290's OTHER half here: the caller's factor
  nodes were taken verbatim, so an `F` with the wrong number of ROWS
  was accepted and priced a different quadrature outright -- `0.64616
  0.12271 0.23064 0.00049` where the right answer is `0.38173 0.30061
  0.13687 0.18079` -- too few weights returned all `NA`, and extra
  weights were ignored. A short `F` did fail, but with "non-conformable
  arguments", which names nothing the caller passed. Every node must
  now carry exactly the loadings' rank and there must be one weight per
  node.

  Every already-normalised answer is bit-identical to before, and the
  rescaled ones now agree to 0 across twelve orders of magnitude.
- A top-k depth is a count, so it is an integer -- and a fractional one
  was silently floored, in all three ports. Every guard truncated
  FIRST (`int(k)`, `Math.trunc(k)`, `as.integer(k)`) and then
  range-checked the truncated value, so `k = 0`, `k = n` and `k > n`
  were all refused and only the non-integer slipped through:

      top_k_probabilities(mu, 1.5)  ->  the top-1 curve, mass 1
      top_k_probabilities(mu, 2.5)  ->  the top-2 curve, mass 2

  The caller asked for a curve that does not exist and got a different
  one, with no warning -- and the mass they can check is 1 or 2, not
  the 1.5 or 2.5 they asked about, so nothing downstream reveals it
  either. The neighbouring depths are genuinely different curves, so
  there was nothing odd-looking to notice. The existing message, "k
  must be in [1, n-1]", is the one sentence that reads as permitting
  1.5.

  `_as_depth` / `asDepth` / `.as_depth` is now the one place the rule
  is decided in each port, and it covers every door: the eleven
  single-depth entry points and the `loc_scale_from_topk_pair` pair,
  which checks `k1` and `k2` separately and by name. A float that IS
  whole -- `2.0`, or a numpy integer -- is still a depth of two.

  This was a shared gap rather than a divergence: all three ports had
  it identically, found by probing the doors rather than from a report.
- julia's `_race_setup` took the caller's factor nodes and weights
  verbatim, so an `F` with the wrong number of ROWS was accepted and
  priced a different quadrature outright -- `[0.646, 0.123, 0.231,
  0.0005]` where the right answer is `[0.382, 0.301, 0.137, 0.181]` --
  and an extra weight was silently ignored. The two spellings that did
  fail failed with a `DimensionMismatch` or a `BoundsError` from
  somewhere inside, naming nothing the caller passed. This is #290,
  filed against the browser; julia had its own copy, found by sweeping
  rather than by a report.

  Every node must now carry exactly the loadings' rank, there must be
  one finite non-negative weight per node with a positive total, and
  the weights are normalised -- so `W` and `c*W` are the same law here
  too, which was already true of julia's forward and is now true by
  construction rather than by accident.

  Valid inputs are unchanged to 1.1e-16, which is the rounding of
  dividing an already-normalised `W` by its own sum.
- The mixed Plackett-Luce likelihood used a FIXED 7-node rule whatever
  the loadings were (#272). `ranking_loglik_and_score` always called
  `_factor_nodes`, which at rank one or two is a Gauss-Hermite tensor of
  order `Qf` -- no dispatch on the loadings, no convergence check, no
  warning -- while the choice likelihood beside it escalates past a
  sharpness of 3.

  A length-one ranking is a mixed-logit choice probability, so a
  rank-one factor has a direct one-dimensional reference integral and
  the failure is exact rather than a disagreement between two
  approximations. On a field with a centred loading contrast of 4.8:

  | | before | exact | after |
  |---|---|---|---|
  | probability | 0.6927739 | 0.6136638 | rel 9.3e-08 |
  | utility score | 0.0481050 | 0.0734129 | rel 4.8e-07 |
  | loading score | 0.0002319 | 0.0204003 | rel 1.4e-06 |

  The loading score was smaller by a factor of **88**. These are
  derivatives of the TRUE mixed likelihood, so no finite-difference
  test against the same 7-node rule could see it, and the Monte Carlo
  test used loadings near one where `Qf=7` and `Qf=21` agree.

  Raising the order does not rescue it -- the integrand is a softmax
  and Gauss-Hermite is non-monotone on it, giving 0.6928, 0.6374,
  0.6128, 0.6121, 0.6137 at orders 7, 15, 31, 63, 127 and reaching
  5.7e-8 only at 255. The low-discrepancy rule the helper already uses
  past rank two gets 9.3e-8 from 1024 nodes.

  So the rule now dispatches on `sharpness_bound(V / tau)`, measured
  over 220 random fields:

      sharpness   GH Qf=7    Sobol 2^10
      [0, 1)      3.9e-05    2.6e-04
      [1, 2)      1.1e-03    2.4e-03
      [2, 3)      4.7e-02    2.3e-03    <- Gauss-Hermite collapses here
      [4, 6)      3.9e-01    1.8e-03
      [6, 20)     1.15       8.5e-05

  Gauss-Hermite is the better rule below 2 and 146 times cheaper, 7
  nodes against 1024, so the crossover goes there. The choice
  likelihood dispatches at 3.0 on a product of Gaussian CDFs; a softmax
  is a sharper integrand and turns over sooner, which is why the two
  numbers differ. Twelve smooth fixtures are bit-identical to before.

  `winning.ratings.nway` shares the helper through `_factor_grid` and
  is deliberately NOT dispatched: its integrand is the Gaussian order
  likelihood, so the crossover above does not apply to it, and its
  behaviour is gated by the ratings verifier. That needs its own
  measurement.
- Classic state prices summed to 188% at integer boundary offsets
  (#292), in every port. The field is built with `shifted_cdf`, which
  goes through `low_high` and PINS any offset at or past `L-2` to the
  boundary. `implicit_state_prices` then took a fast path for exact
  integers and called `integer_shift(cdf, k)` with the RAW `k`, whose
  own clamp is the much wider `+/-(m-1)`. So a runner could sit in the
  field at offset `L-2` and be PAID at 60:

  | offsets | before | after |
  |---|---|---|
  | `[48, -48]` | 0.9999867465 | 0.9999867465 |
  | `[49, -49]` | **1.0785974955** | 0.9999867465 |
  | `[49.000001, ...]` | 0.9999867465 | 0.9999867465 |
  | `[60, -60]` | **1.8835336397** | 0.9999867465 |
  | `[60.1, -60.1]` | 0.9999867465 | 0.9999867465 |

  An epsilon off the integer moved the total by 0.88, because the
  non-integer path had been clamped correctly all along -- the prices
  had stopped being exhaustive claims on one race, and the result
  depended on whether an offset happened to serialise as an integer.

  Guarding the fast path by the interior condition is exactly
  equivalent where it applies -- for an interior integer `low_high`
  returns `(k, 1), (k, 0)`, which is that shift with weight one -- and
  clamps the boundary integers the way the field already does. Interior
  results are unchanged.

  **The compiled kernel needs rebuilding.** `rust/winning/src/lib.rs`
  carries the identical branch and is what `state_prices_from_offsets`
  dispatches to by default, so with the shipped wheel the totals are
  still 1.0786 and 1.8835. The one-line guard is applied there too, but
  this checkout has no cargo and the rust workflow is
  `workflow_dispatch` only, so that change is NOT compiled or tested by
  anything here. It needs a build before the next wheel.
- The MNP tail likelihood went FLAT with a score of exactly zero
  (#270), in python, R and julia. The conditional log-CDF was
  `log(max(ndtr(a), 1e-300))`, and `ndtr` underflows to exactly zero
  below about -37, so every deep tail collapsed to the same number,
  log(1e-300) = -690.78. The Mills ratio, taken as
  `exp(logphi - logPhi)`, then underflowed to zero. Together those mean
  an optimizer declares convergence precisely where an observation is
  most badly contradicted: it cannot tell a maximum from a floor, and a
  central difference of the objective is zero there too.
- The dense-covariance race priced a different race depending on the
  common mode (#302). Adding `a 11'` to a covariance adds one shared
  Gaussian shift, which cancels from every ordering, so `I + a 11'` is
  the same race as `I` for every `a`. The winner moved by **0.033** at
  `a = 4e15`, and materially well before that: 0.0066 at 3e14, 0.0127
  at 2e15.

  `_race_dense` factored the covariance, handed the factor to
  `qmc_ghk`, and let it rebuild `L @ L.T + diag(D)`. That round trip is
  not lossless. The Cholesky's conditional-variance step is
  `C22 - L21**2`, catastrophic cancellation when an unidentifiable
  common mode dominates: at `a = 4e15` it gives `L22**2 = 1.4030` where
  the exact value is 2.0, and the reconstructed covariance has contrast
  variance **1.5** against the input's 2.0.

  The loss is invisible in float64, which is why it stood: evaluating
  `R00 + R11 - 2 R01` on entries of size 4e15 cancels to exactly 2.0,
  and only summing as rationals shows 1.5. The regression test measures
  it in `Fraction` for that reason, and asserts the float64 reading is
  the misleading one.

  `qmc_ghk` now takes `cov=` and uses the matrix as given. `_ghk_prob`
  already formed `M @ Sigma @ M.T` from whatever it was handed, so the
  fix is to hand it the original -- which is what the R port
  (`.ghk_one`) always did, making this a Python/R semantic discrepancy
  as well as an invariance bug. The Cholesky stays in `_race_dense` as
  the positive-definiteness TEST it also was, with its jitter now
  applied to the covariance rather than routed through a factorization.

  The registry normalises `V` and `D` at the door for all twelve
  methods; a method handed the covariance directly has no loadings to
  normalise, so an explicit `cov=` skips that and validates the matrix
  itself. Narrow on purpose -- forcing a caller who already holds a
  covariance to supply a factorization is precisely what this was.

  Measured as a no-op everywhere it was already right: on random dense
  covariances at n = 4 and n = 8 the probabilities are identical to
  main to every printed digit, and the pre-existing GHK quadrature
  noise (3.3e-5 permutation, n = 4) is unchanged. Beyond float64 the
  input itself has no contrast -- at `a = 1e16`, `1 + 1e16 == 1e16` and
  the stored matrix has contrast exactly zero -- so the fix holds to
  exactly where the input still determines the race, and a test states
  that boundary rather than leaving it to be discovered.

- The browser's block Jacobian returned an all-`NaN` matrix for
  supported rank-2 cluster loadings, and said nothing (#271). The
  FORWARD block kernel prices rank-r loadings; this Jacobian is written
  for rank one only. It takes each loading row as a NUMBER --
  `Math.abs(v)` for the quadrature amplitude, `v * a` for the shift --
  and javascript coerces a one-element array to its number, so an
  `(n, 1)` column kept working while a rank-2 row went NaN at both. The
  NaN then reached every cell.

  python's `block_race_jacobian` detects rank > 1 and raises; the
  browser now matches it rather than inventing a second behaviour.
  Every Jacobian door here funnels through `blockRaceJacobian` --
  `nestedRaceJacobian`, the structured `raceJacobian` front door,
  `abilitiesFromBlockRace` and `polishRace` -- so the one guard covers
  all of them, and each is checked. The tree grammar already had its
  own guard with its own message, since only the block grammar prices
  rank r at all.

  The message points somewhere: the forward still prices the field it
  refuses to differentiate, so finite differences of
  `blockRaceProbabilities` remain available, as does the factor grammar
  when the loadings are global. Distinct from #212 (a finite-grid
  derivative mismatch for loadings that ARE supported) and #264 (the
  nested `coupling` rank).
- A capped ordered-prefix lattice is policed per CELL, not by the total
  (#269). `ordered_probabilities` sizes its lattice by the widest
  runner and samples uniformly, so a field with sds of 22.0, 0.029 and
  0.011 needed 259,498 points, got the 16,385 cap, and then trusted one
  scalar invariant. That total was 1.00038 -- inside the default
  `mass_tol=1e-3` -- while the `(1, 2)` cell was **2.1% high**, because
  cell errors of opposite sign cancel in a sum. Normalising spread the
  residual and returned a plausible number.

  `points=` could not rescue it: `min(max(points, need), cap)` is the
  cap whenever `need` exceeds it, so every value of `points` returned
  the identical capped answer.

  When the lattice is capped the pass now refines -- doubling -- and
  watches the prefix probabilities themselves, stopping when they move
  by less than `mass_tol`. That fixture resolves exactly at 32,769
  points: the reported cell goes from 2.1% high to 6e-14 of the exact
  one-dimensional integral, and every other cell agrees to 1e-8. If the
  point budget runs out before the cells settle, the call RAISES and
  says the total mass is not evidence, instead of renormalising a
  guess.

  The refinement costs nothing on an ordinary field: it runs only when
  the lattice is capped, and fourteen uncapped fixtures over k=1,2,3,
  both bases, are bit-identical to before.

  Worth recording that the same fixture at `k=1` and `k=3` was ALREADY
  raising on the mass check (defects 2.0e-3 and 2.7e-3). Only `k=2`
  cancelled well enough to get through. All three now return the
  resolved answer.

  This is the ordered-prefix member of the family in #224, #244, #197
  and #228: a lattice spanned by the widest scale, sampled uniformly,
  with an AGGREGATE guard that cannot see a per-element failure.
- Two documents stopped pointing at a deleted tree (#250). Removing the
  dead `src/` package left `data/README.md` sending readers to
  `attic/src/winning/benchmarks/`, which went with it, and a research
  script explaining that `pip install winning` resolves to
  `attic/src/winning` -- which `setup.py` shows it never did, since it
  packages the top-level `winning.*` tree and the attic is neither
  installed nor importable through it. The README now points at
  `winning/bench/` and `BENCHMARKS.md`, and the script says what the
  path insertion is actually for: an INSTALLED copy may be an older
  release or a different checkout, so the repo root goes first.

  The audit the issue suggested is deliberately narrow. A repo-wide
  "every documented path exists" rule is not worth having here: of 216
  backticked paths in markdown, 115 do not resolve, and nearly all are
  URLs, MIME types, external dataset identifiers or paths relative to
  their own document. The rule is about the tree that just moved -- a
  path under `attic/` written in BACKTICKS must exist, because backticks
  mean go and look, while prose about something that used to be there is
  fine -- plus a check that `setup.py`'s packaged roots still match the
  claim the script makes about them.
- A tree's cluster labels mean the same thing on both paths (#146).
  Labels are arbitrary comparable values, and the forward dispatch says
  so: every tree and block kernel in `blocks.py` remaps them with
  `np.unique(..., return_inverse=True)`. `structure_variances`, which the
  generic inverse uses, cast them to `int` and used them directly as node
  IDs. So a tree labelled 10/20 priced fine and inverted with "index 10
  is out of bounds for axis 0 with size 3", and string labels died inside
  `int()`. Canonical 0/1 labels worked, which is why it survived.

  `Blocks` and `Nested` were already fine -- neither indexes anything by
  the label -- so this is the tree alone, and the tests record that so a
  later change cannot quietly break what worked.

  The fixture needed care. A tree whose leaf clusters hang off one parent
  gives every leaf the same ancestor variance, so relabelling cannot
  change the answer and the invariance would hold against a broken
  implementation; my first one was exactly that. These leaves hang at
  UNEQUAL depth, and the tests show the strengths move the race, and that
  a different PARTITION is a different race, before any equality is
  believed.
- R's `pmvnorm_fast` recycled every per-coordinate argument in silence
  (#285). R repeats a short vector whenever its length divides `n` and
  emits no warning, so `D = c(1, 4)` at `n = 4` became `c(1, 4, 1, 4)`
  and the call returned `[Phi(1)Phi(1/2)]^2 = 0.3384427299701321` -- a
  perfectly plausible probability for a Gaussian the caller never
  described. `mean = c(0, 1)` did the same, returning 0.0062928724.

  Sweeping the pattern rather than the reported symptom turned up two
  more sites. `lower` and `upper` went through `rep_len`, which recycles
  in exactly the same silence -- `upper = c(0, 1)` at `n = 4` returned
  0.1769652454 -- and `r/winning`'s `concentration_matrix` recycled
  `name_caps`, so a length-2 cap vector capped names 3 and 4 with the
  caps meant for 1 and 2 and returned a well-formed constraint system
  for a problem nobody posed.

  `.as_len` is now the one place that rule is decided in mvtnormfast,
  as `winning.shapes.as_idio` is for python: a SCALAR is broadcast on
  purpose -- that is what the `-Inf`/`Inf` defaults are -- and every
  other wrong length is refused by name, with the length it got and the
  dimension it needed. A variance must also be finite and non-negative;
  a bound may be infinite, a mean may not.

  The python reference validates through `as_idio`/`as_loadings` and
  julia fails on unequal lengths, so this was the only port guessing.

  The shipped manual said `lower` and `upper` were "recycled to
  dimension n" (#289). That promise was wrong rather than the check
  being wrong: `mvtnorm::pmvnorm`, which `pmvnorm_fast` is a drop-in
  for, REFUSES a length-2 bound at n = 4 --

      'diag(sigma)' and 'lower' are of different length

  -- while broadcasting its scalar `-Inf` default, which is exactly the
  contract here. The manual now says so.
  Every documented spelling still agrees: scalar `D`, length-n `D` and
  the default bounds all return the same number.
- `AbilityTracker.observe` refuses evidence that would poison its state.
  A tracker CARRIES state, so bad evidence is not one bad answer -- it
  is a corrupted filter. One NaN score made every entity's mean and
  variance NaN, and a later CLEAN contest did not recover them:

      before NaN:            [0.8, 0.0, -0.8]
      after NaN:             [nan, nan, nan]
      after a CLEAN contest: [nan, nan, nan]

  An infinite score and a NaN price did the same, all three silently.
  Nothing downstream could tell a poisoned filter from a filter that
  had simply learned nothing, and there is no way back: the ratings the
  caller keeps asking for stay NaN for the rest of the run.

  `scores` and `prices` are now checked at the door for finiteness and
  for one entry per entrant. The length did already raise, but as
  "operands could not be broadcast together with shapes", which names
  nothing the caller passed; it now says which argument and what it got.
  The message for a non-finite entry names the index, counts how many
  there are, and says why it matters rather than just that it is
  refused.

  A refusal leaves the filter exactly as it was -- the ratings before
  and after are identical objects -- so a caller who catches it can
  carry on with the next contest.

  The DENSE filter had the same hole. `rate_history` does not carry
  state across calls the way the tracker does, but it carries it across
  the history it is given: one non-finite `margins`, `scores` or
  `p_market` entry made every entity's mean and covariance NaN for the
  rest of that history. Both are now checked in the per-race loop, with
  the same two messages.

  Neither `walk_forward` needs its own check: the dense one routes
  every race through `rate_history` and the tracker's through
  `observe`, so they inherit the contract. That is the point of fixing
  the door rather than the callers, and there is a test that pins it.

  Those checks look at the ENTRIES, which is not enough (#300). For a
  market law like `[1e308, 1e308, 1e308]` every entry is finite and the
  SUM is not: `target / target.sum()` in `abilities_from_race` divided
  by inf and gave NaN, and both filters then stored NaN means and NaN
  evidence from input they had just accepted, correctly, as finite.
  A market law is defined up to a positive factor, so that is the same
  law as `[1, 1, 1]` and must give the same answer -- it now does, for
  scales from 1e-300 to 1.7e308.

  The rescale is CONDITIONAL, taken only when the sum overflows, so
  every ordinary input is bit-identical: 25 random inverses agree with
  main to 0.000e+00.
- `as_loadings` checks finiteness, as its two siblings already did. The
  three shape contracts are the one place each rule is decided and
  should refuse the same kinds of thing: `as_idio` names a non-finite
  variance and `as_weights` names a non-finite weight, but
  `as_loadings` let a NaN through.

  It did not produce a wrong answer -- the NaN travelled as far as the
  lattice sizing and came back as `ValueError: cannot convert float NaN
  to integer`. That is a refusal, but one that names nothing the caller
  passed and points at the wrong module: someone reading it goes
  looking in the lattice code for a bug in their loadings.

  Both copies are updated, since
  `python/fastmvn/src/fastmvn/shapes.py` must stay byte-identical to
  `winning/shapes.py`.
- The ports disagreed about what to REFUSE, in ten of thirty cases, and
  nothing was looking. `check_vectors.py`, `check.mjs`, `check.R` and
  `check.jl` compare the ports' VALUES on well-formed inputs; nothing
  compared their DECISIONS on malformed ones. A port that quietly
  recycles a short `D` agrees with everyone on every vector in those
  files and still prices a different race.

  `parity/check_divergence.py` runs one case file through all four
  ports and fails when they disagree. What it found, none of it
  reported before:

  | case | python | browser | R | julia |
  |---|---|---|---|---|
  | non-finite `mu` | NaN out | NaN out | refuse | refuse |
  | empty `mu` | refuse | **accepts** | refuse | refuse |
  | `D` wrong length | refuse | refuse | **recycles** | refuse |
  | `D` zero | refuse | refuse | refuse | NaN out |
  | scalar `V` | accept | accept | **refuse** | **refuse** |
  | inverse `p` wrong length | refuse | refuse | **accepts** | refuse |

  The worst is R's recycling in the core race verb: `D = c(2, 9)` at
  n = 4 prices EXACTLY the race `D = c(2, 9, 2, 9)` prices -- same
  numbers, no warning. That is #285's defect in `r/winning` itself
  rather than `mvtnormfast`, and it would have been missed: `W` and `F`
  were fixed at that same door earlier without anyone checking `D`.
  R's inverse had it too, answering a two-runner race from a
  four-entry `D`.

  `mu` turns out to be the one argument nobody checked anywhere: `D`
  goes through `as_idio`, `V` through `as_loadings`, `W` through
  `as_weights`, and the abilities went straight to the lattice. python
  and the browser now refuse a non-finite or empty `mu`.

  The scalar-`V` row went the other way: python and the browser
  implement the contract `as_loadings` documents -- a scalar is the
  same loading for everyone -- and R and julia refused it. They were
  moved to the documented behaviour, not the reverse.

  All forty-four cases now agree across all four ports, and the check
  runs in CI, skipping any port whose toolchain is absent rather than
  passing vacuously.

  Extending the scan to the node rule, the rank spellings and the other
  verbs found the rest of #68 and one new defect. **Rank zero** is the
  empty product -- one node of weight 1 with no columns -- and the
  factor grammar already documents `Independent = Factor with empty V`,
  with `as_loadings` accepting `(n, 0)`. Four paths could not price it,
  each because the node constructors build the tensor by looping over
  the rank and at rank zero that does not raise: python's
  `hermite_nodes` returned the RANK-ONE rule, `_gh_nodes` raised from
  inside `np.meshgrid`, julia's `_gh_nodes` built every `r != 1` as rank
  two and then failed multiplying a `Q**2 x 2` node matrix by a `0 x n`
  loading transpose, and R raised from inside `expand.grid`. The
  browser and julia `hermite_nodes` already fell through to the right
  answer, so the fix moved the other two onto their behaviour. Both
  fastmvn copies and `FactorMvNormalCDF` now return exactly `0.5**n` for
  the rank-zero rectangle, and the browser stopped refusing an `(n, 0)`
  loading matrix outright -- a guard added by the very commit whose
  purpose was to match the reference, which accepts it.

  A negative rank and a zero order are now refused by name in all four,
  rather than each falling through to a different well-formed rule for
  a different problem.

  The scan compares ANSWERS now, not just accept/refuse decisions: two
  ports agreeing to accept is not agreeing on the race. That is what
  turned up #304 -- a contestant whose idiosyncratic variance is small
  but legal is priced at exactly **zero** by every port, its mass
  renormalised onto the others, at 68% error by sd 3e-3 and 100% by sd
  1e-3. `D = 0` is refused, so the boundary guard exists; it is just
  drawn at zero rather than at what the lattice can resolve. Filed with
  the measurement rather than fixed here: the repair is a lattice
  change in four ports.

  Two entries sit in `EXPECTED`, each with a reason and the PORTS whose
  disagreement it is about, and the list is strict in both directions --
  an entry that stops diverging fails the scan, so a waiver cannot
  outlive its defect. Naming the ports is what makes that safe: a
  waiver can only be judged when all of them ran. Judging it from the
  survivors made the scan falsely red on a python-and-node machine and
  told the reader to delete a live waiver, because with julia absent
  nothing establishes that julia still refuses a fractional depth
  (#310). It now prints "known, not judged: julia absent" and exits 0.

  A third guard came out of reviewing the diff rather than from it
  failing: a waiver is only examined while walking the cases, so one
  whose case has been DELETED from the file is never looked at again
  and sits there forever. That is the stale-waiver failure one step
  earlier, and the stale check runs too late to catch it. The scan now
  reports an `EXPECTED` id that the case file does not contain.

  Rank zero then earned its keep rather than merely stopping a crash:
  `factorize_covariance` now tries it FIRST. A diagonal covariance is
  exactly `V V' + diag(D)` with no factors, but the search began at
  rank 1 -- which also fits a diagonal exactly, the off-diagonals being
  already zero -- and chose a fit that put the variance in a LOADING.
  On `diag([1, 1, 1, 1, 1e8])` it returned a loading of 9487, turning
  an independent rectangle into a near-step factor integrand: **1.8e-3**
  relative error where the answer is a product of univariate CDFs
  (#132). Rank zero is exact to 1.8e-16 and **4x faster**, the
  quadrature being one node instead of Q. A correlated matrix still
  finds its factors -- rank zero is tried first, not instead.

  Rank zero was still wrong in three more node builders, each with the
  same shape as the four already fixed: rank 1 special-cased, every
  other rank sent through a rank-2 tensor. `winning/factor/topk.py`,
  `winning/likelihood.py::_factor_nodes` and
  `docs/js/winning/topk.mjs` took an `(n, 0)` matrix into a
  two-dimensional factor space the race does not have, and top-k, rank
  marginals and the ranking likelihood raised rather than answering
  (#309).

  The issue named python and the browser, which is the pair the
  reviewer ran. Adding the case to the scan showed R and julia had it
  too -- R's shared `.cluster_nodes` refused rank 0 with a message
  about needing Sobol nodes for rank >= 3, and julia's
  `_topk_factor_nodes` built the rank-2 tensor. Four ports, one defect,
  found by extending the scan rather than by reading four files. All
  four now return the independent answer, agreeing with each other in
  value and not merely in verdict.

  Three of the first five "divergences" the value comparison reported
  were the harness, not the ports: julia `vec`s a matrix column-major
  where the reference ravels row-major, the julia runner was rounding a
  fractional depth the port cannot express, and `rbind` turned a scalar
  `V` into a 1x1 matrix. A parity tool that cannot be wrong about the
  ports is not measuring them, so the scanner now fails loudly when a
  present toolchain's runner exits non-zero, instead of dropping that
  port and reporting that everyone agreed.

- `block_race_jacobian` reads a rank-one loading in every spelling
  (#145). `winning.shapes.as_loadings` is the one place that rule is
  decided -- a scalar, a length-n vector, `(n, 1)` and `(1, n)` are the
  same rank-one loading -- and `block_race_probabilities` went through
  it while the Jacobian did not. It called `np.asarray` and kept whatever
  shape it was handed, so the `(n, 1)` spelling reached the kernel as a
  matrix and died inside an unrelated `np.take` with "input operand has
  more dimensions than allowed by the axis remapping". Every inverse and
  polishing path that calls the Jacobian inherited it, so a caller who
  wrote `v[:, None]` got a forward pass that worked and an inverse that
  crashed. All four spellings now agree exactly, and rank two is still
  refused with its own reason.

  The function also had no docstring: a statement sat above the string
  literal, so python never bound it as `__doc__` and `help()` showed
  nothing. The guard moved below it.
  Symmetrising must not overflow what the finiteness check just passed
  (#279). `0.5 * (C + C.T)` doubles before it halves, so a finite
  variance near the double ceiling became `inf` between the check and
  the fit, and `race_probabilities([2.0], cov=[[1e308]])` failed with
  `D has a non-finite entry` for input it had itself accepted. Halving
  each term first is the same number everywhere else -- multiplying by
  0.5 is exact, and over 2000 random matrices spanning 400 orders of
  magnitude the two spellings are bit-identical.

  `log_ndtr` / `pnorm(log.p = TRUE)` / a new julia `logndtr` replace the
  floor. The objective now falls monotonically -- -669, -1594, -4645,
  -19271 at gaps of -40, -60, -100, -200 -- and the score rises with the
  surprise instead of vanishing. julia's `logndtr` uses the cephes
  `ndtr` in the ordinary range and the `erfcx` continued fraction only
  past 2.5 sigma, where that fraction has converged; the crossover
  matters, since taking it at 1 sigma is wrong by 5e-7 relative. It
  agrees with scipy's `log_ndtr` to 4.5e-16.

  What this does NOT fix, deliberately: the quadrature underneath. The
  fixed Gauss-Hermite rule samples the chosen alternative's own noise
  where the PRIOR has mass, and for a large observed contrast the
  integrand's mass is far outside it -- at a gap of -20 the mode is at
  z = 10 and a 7-node rule reaches |z| < 3.8 -- so the likelihood is
  still 38% from the closed form there and the score 62%. The tests
  RECORD those numbers rather than pretending otherwise.

  A Laplace-tilted rule fixes it to machine precision; it was written
  and measured, and is held back. Tilting makes the quadrature depend
  on the parameters, so the analytic score stops being the gradient of
  the computed objective, and an end-to-end fit went from 4 s and
  `converged = true` to 160 s and `converged = false` in julia, 5.7 s to
  52 s in python -- with the estimates still correct, but the optimizer
  unable to certify them. Closing that properly needs the tilt's own
  derivative through the implicit mode condition, and belongs in its own
  change rather than folded into a floor fix.

- A one-runner field with `cov=` crashes instead of returning `[1]`
  (#273), in python and in R. `race_probabilities([2.0], cov=[[4.0]])`
  raised `ZeroDivisionError`; the R `fit_covariance` raised
  `Error: 0 x 0 matrix`. The equivalent plain race, `race_probabilities
  ([2.0])`, already returned `[1]`, so passing a covariance to a
  one-entry field turned a working call into a crash.

  Both ports divide by the same quantity. The centred Gram the inner
  solver works with carries a factor `(1 - 2/n) + n/n^2`, which is
  exactly zero at `n = 1`; #181 added an `n <= 2` branch to that solver
  and the branch it added divides by it too. In R the same degeneracy
  shows up one step earlier, as `min(k, n - 1) = 0` factors and a
  `0 x 0` matrix that then fails to multiply.

  There is nothing to estimate here, so neither port should reach that
  arithmetic. A one-runner field has no covariance STRUCTURE: no pair
  to correlate, the whole variance idiosyncratic, and the answer is
  `[1]` for any positive variance. Both now return the exact rank-zero
  fit -- `V = [[0]]`, `D = [c]`, `W = [1]` -- with the full report the
  ordinary path returns, so a caller reads a one-runner fit the way it
  reads any other rather than special-casing it.

  Only python and R have a `fit_covariance`; the browser and julia
  ports have no `cov=` path to fix.
- The browser's classic inverse accepted an ASCENDING `offsetSamples`
  and silently miscalibrated (#274). python raises
  `ValueError("Not descending")` and R stops with `offset_samples must
  be descending` for the same input; only the browser guessed.

  The direction is a precondition of the algorithm, not a presentation
  choice. The interpolation table is built by mapping over
  `offsetSamples` and read back with `interpClamped`, whose `xp` must
  ascend -- descending offsets are exactly what make the prices ascend.
  Reverse them and the binary search runs on a descending table, so
  every lookup falls off an end and clamps: three distinct prices came
  back as the lattice boundary `[24, -25, -25]` and repriced 0.53 away
  from the target, with no error and nothing in the return value to say
  so.

  `asDescendingOffsets` is now the one place that rule is decided, in
  the same spirit as `asLoadings` and `asIdio`. It also refuses the two
  neighbouring inputs the sweep turned up, which were silently wrong in
  the browser for the same reason: an empty array returned
  `[undefined, undefined, undefined]`, and a NaN among the offsets
  returned `[-5, -5, -5]`. Ties stay legal in all three ports -- a
  repeated offset is a flat step in the table, not an ascent.

  The default `offsetSamples`, which the browser builds itself, and
  every descending call are bit-identical to before.

  Two findings from the sweep that are NOT fixed here. python's rust
  kernel PANICS on an empty `offset_samples` (`index out of bounds`
  through PyO3) where the numpy path raises; that needs a rust build,
  which this checkout cannot do. And R's guard is
  `any(diff(o) > 0)`, which on a NaN offset is `NA`, so it fails with
  `missing value where TRUE/FALSE needed` rather than naming the
  argument.

- An unresolved merge conflict was sitting in `parity/check_js_api.mjs`
  on main, so the browser API checker had not run since it landed. The
  file did not parse: `node parity/check_js_api.mjs` exited on
  `SyntaxError: Unexpected token '<<'` instead of running its
  ninety-odd behavioural checks -- the ones that exist because #186
  shipped past tests that only read the source.

  Both sides of the conflict were correct and additive, one block of
  checks each. Deleting the three marker lines is the whole repair and
  every check then passes; nothing else had to change, which is why it
  went unnoticed.

  It reached main because three things lined up. The branch was merged
  without rerunning the checker. CI runs it (`ci.yml`, "Browser API
  guards") but had not run on main for five weeks: the Actions pool was
  saturated, and a push at saturation creates no run AT ALL rather than
  queueing one. And nothing looked for the marker itself.

  `tests/test_no_conflict_markers.py` closes the last of those. It
  sweeps every tracked text file, which needs no toolchain and so
  cannot be skipped by a starved one. A bare `=======` is not an
  offence -- it underlines headings in reStructuredText -- only the
  directional markers are.

- CI checks every R package, on pull requests, and their tests actually
  run (#142). The R workflow was path-triggered by changes under
  `mvtnormfast`, `mlogitfast` OR `rprobitfast` and then always built and
  checked exactly `mvtnormfast`, so a change confined to either of the
  other two produced a GREEN check that never loaded the changed
  package. It ran on pushes to main only, so no pull request was gated.
  And `r/winning`, the largest R package here, was gated by nothing at
  all.

  That is not hypothetical: a tabulated prime list survived in three of
  these packages at once (#143), each with a silent cliff in a public
  rank argument, because nothing ran them.

  Adding them to a matrix turned out not to be enough. `R CMD check`
  reaches `tests/testthat/` only through a `tests/testthat.R` driver, and
  three of the four packages had testthat FILES and no driver -- so those
  tests had never run anywhere except by hand. With the driver added they
  ran, and failed: each file began
  `source(file.path("..", "..", "R", ...))`, which works from the repo
  and cannot work inside a check, where the package is installed. It is
  also the wrong thing to test. Under `test_check` the package NAMESPACE
  is attached, internals included, so sourcing the files checks a copy of
  the source rather than the thing that ships.

  All four now pass `R CMD check --as-cran` with one NOTE and no skips:
  15, 14, 6 and 21 tests.

  CI then caught what my local run could not. `mlogitfast` suggested
  `mlogit` and `dfidx` and used them NOWHERE -- not in the code, the
  tests, the examples or a vignette, only named in prose on a manual
  page. `R CMD check --as-cran` ERRORS on a suggested package that is
  absent, so it passed here, where this machine has them, and failed on
  the runner with "Packages suggested but not available". They are
  dropped, and two new tests close the class: every declared dependency
  must be one the workflow installs, and no package may declare a
  dependency nothing references. `mvtnormfast` declares the `TruncatedNormal`
  it was already using, which also clears a check WARNING, and CI
  installs it so that test runs rather than skipping.
  `tests/test_r_packages_are_all_gated.py` fails if a package is missing
  from the matrix, if the workflow stops running on pull requests, if a
  package has testthat files it cannot run, or if relative sourcing
  returns.

- `predict_proba` checks the design instead of guessing it, in Julia and
  in Python (#195, #261).
  It decided whether to prepend generated alternative-intercept columns
  from the COLUMN COUNT alone, and `MNProbit` recorded neither whether
  it had generated them nor how many covariates the caller supplied. New
  data with the wrong number of features were therefore silently
  REINTERPRETED rather than refused.

  A model fitted on two covariates without intercepts, handed one
  covariate, prepended two synthetic intercept columns and then used
  only the first `p` of the three. It applied coefficients fitted to the
  covariates to the intercepts, IGNORED the supplied feature entirely,
  and returned a plausible probability row.

  The model now records `intercepts` and `p_raw`, so the count is
  checked: `p_raw` columns means raw covariates and the intercepts are
  generated exactly when the fit generated them, `p` columns means the
  design is already assembled, and anything else raises with both
  numbers named. The alternative count is checked too.

  The python reference had the identical defect and it is fixed here
  too. Review found it, not me: I fixed the port the issue named and did
  not sweep, which is the rule I had just written down. Python's version
  is sharper -- the guess is wrong exactly when the wrong width plus the
  `J - 1` generated columns EQUALS the fitted width, so three covariates
  fitted without intercepts, handed one, gained two synthetic intercepts
  and returned `[0.198, 0.605, 0.198]`.


- The exact likelihood refuses a choice it cannot account for, in all
  three ports (#194). The cores iterate over the LEGAL alternative
  labels and gather the rows matching each, so a row whose choice is
  outside the range is never visited: it contributed nothing to the
  log-likelihood and a zero row to the score, and the fit silently
  optimised a SUBSET of the data while reporting it as the whole.

  The direction is what makes it dangerous. Dropping observations RAISES
  the log-likelihood, because there is less of it -- five bad rows out
  of forty moved it from -55.699 to -49.134 -- and nothing downstream
  can tell that from a better fit. The tests assert that property
  directly rather than describing it.

  Julia additionally accepted a choice vector SHORTER than `T` and
  dropped the tail; R left `logp == 0` for `NA` rows, which adds zero
  negative log-likelihood and zero gradient. All three now name the
  first offending row and count how many there are. An integer-valued
  float is still accepted, because refusing `1.0` would be pedantry
  rather than a guard.


- Prediction and likelihood choose the same quadrature (#213).
  `choice_loglik_and_score` gauge-centers `V` and dispatches on the
  pairwise-safe bound `sqrt(2) max_i ||(PV)_i|| / sqrt(min D)`.
  `MNProbit._prob_of` dispatched on `max_i ||V_i||`: no centering, no
  `sqrt(2)`, no `D`. A fitted model could therefore optimise and report
  under scrambled Sobol and then be PRICED on the 7-point Hermite
  tensor. Julia already matched its own likelihood.

  Two ways it showed. It was not gauge-invariant -- only loading
  DIFFERENCES decide a race, yet adding a common offset of 5 to every
  row moved the statistic from 2.0 to 7.0 and swapped 49 nodes for 1024
  on an unchanged race. And it was too weak: a centred spread of 2.2
  scored 2.2 against the likelihood's 3.11, so prediction took the
  Hermite tensor and priced 2.9e-2 away from the rule the fit used.

  The rule now lives in one place, `likelihood.sharpness_bound`, because
  it was written twice and the copies drifted. Below the threshold
  nothing changes: the same field measures a 3.161e-3 row-sum defect
  before and after. Above it the sharp field improves from 1.6e-3 to
  6.2e-4, which is the escalation doing its job.





- The relative-weight contract reaches the ROOT namespace, and refuses a
  signed rule (#263). #245 put the rule in `_setup` and swept
  `winning.factor`, reporting every verb covered.
  `softmax_probabilities` and `plackett_luce_order_logprob` are exported
  from the package root and skip `_setup` when the caller supplies the
  law, so they kept scaling with `sum(W)`: the same factor law spelled
  `[5, 5]` instead of `[0.5, 0.5]` returned TEN TIMES the probabilities,
  and the ordered log-probability `log(10)` higher. `harville_*` are
  aliases of those, so they carried it too.

  A sweep that names its own scope too narrowly reports success for the
  part it looked at. The discovery now walks both `winning` and
  `winning.factor`, and names the two that escaped.

  The second gap is the check itself. `sum(W) > 0` admits a SIGNED rule:
  `W = [2, -1]` passed and returned "probabilities" of `-0.144` and
  `1.999`. Entries must be non-negative, not merely the total positive.
  An individual ZERO stays valid -- it is a node that contributes
  nothing.

  The rule lives in `shapes.as_weights` now, beside `as_loadings` and
  `as_idio`, rather than inline in `_setup` where three other verbs
  could not reach it.

- `D` goes through the idiosyncratic-variance contract, in the browser
  and in python's top-k family (#254). The browser normalised `V` and
  left `D` alone, so a scalar -- which python defines as the same
  variance for every contestant -- threw `D.slice is not a function`,
  and short, zero, negative and non-finite entries propagated NaN
  through forward and inverse alike. The dangerous one was a `D` with
  ONE EXTRA entry: accepted, and returned a normalised, plausible,
  materially wrong answer, `[0.888, 0.102, 0.010]` where the race is
  `[0.507, 0.312, 0.181]`.

  `core.mjs` gains `asIdio`, the companion of `asLoadings`, and the
  forward, the inverse (which keeps its own copy of `D`) and the whole
  top-k family call it.

  Sweeping for the same pattern found it in PYTHON too, and worse there.
  `winning/factor/topk.py` called `np.asarray(D, float)` at seven sites,
  so a scalar became a 0-d array and the COMPILED kernel indexed past
  it: `PanicException: index out of bounds: the len is 1 but the index
  is 1`. A rust panic is not an exception a caller can catch in the
  ordinary way, which is worse than the wrong answer it replaced. The
  browser accepted a scalar and python panicked on it, so the ports
  disagreed and python was the one that was wrong. Both now give
  `[0.818841, 0.687865, 0.493294]`.

  The rehearsal also found a hole in the checker itself: `accepts()`
  wrapped the CALL but not its predicate, and the predicate usually
  calls the API again to compare against. A throw there still killed the
  file -- the first sabotage produced one named failure and then
  aborted, hiding five more. It now reports 8 with all 97 checks still
  running.

- The browser's nested `coupling` is a loading matrix like any other
  (#264). It was normalised by hand in `blocks.mjs` -- wrap a flat
  vector, otherwise take it as given -- and never transposed, so a
  `(rank, n)` spelling, which python treats as the SAME race, was read as
  rank n and refused. `asLoadings` decides that rule everywhere else,
  and now here too, in both nested verbs.

  Rank 3 was refused outright, and the message told the caller to
  "supply nodes explicitly" -- a remediation that cannot be followed,
  since no nested verb takes a `nodes` option and `checkOpts` rejects it
  before pricing. Rank >= 3 now escalates the FAMILY to Halton, which is
  what `races.mjs` already does for high-rank loadings and what python
  does with scrambled Sobol.

  Different QMC families, so the agreement is to quadrature tolerance
  rather than to the digit: 6.5e-5 against python on a rank-3 coupling,
  rows summing to one at 1e-12, and the rank-3 Jacobian within 7.7e-11
  of finite differences of its own forward.

  Fourth parameter this session found bypassing the shared contract,
  after `V` (#232), `D` (#254) and `W` (#208, #263).

- The browser's race Jacobian differentiates the lattice its own forward
  integrates on (#212, partly). It built its OWN grid -- a plain span
  window, no adaptive placement, no refinement -- while
  `raceProbabilities` uses an adaptive bulk window plus a refinement when
  the spacing exceeds half the narrowest performance sd. So the two
  parted company exactly where the lattice is coarse relative to the
  field.

  Measured against finite differences of its own forward, on a
  four-runner race whose variances span 4005x:

  | points | before | after | python |
  |---|---:|---:|---:|
  | 257 | 1.02e-3 | 1.51e-5 | 1.74e-8 |
  | 1025 | 1.51e-10 | 1.51e-10 | 1.91e-9 |

  A sweep of 40 random fields puts the median at 1.4e-11 and shows the
  degradation appearing only past a variance ratio of about 1000, which
  is why it went unnoticed.

  `forwardGrid` is now exported from `races.mjs` and both verbs call it,
  mirroring python's `forward_grid`. This does NOT close #212: the issue
  also asks for the own-density derivative to be integrated rather than
  the diagonal imposed by a zero-row-sum identity, and for the
  normalisation's quotient-rule term. I ported both and measured the
  result WORSE on an unresolvable field -- 1.33 against 0.355 -- so the
  port has a defect I have not found, and shipping it would have traded
  a clean 68x improvement for a regression. The remaining terms stay
  open, with the measurement above as the baseline. R has the same
  divergence and is untouched.
- GMRFExtremes answers a threshold out in the tail (#197). The grid was
  built from the chain's means and marginal sds alone, so a threshold
  above the last cell left the occupancy identically one and every
  answer stopped depending on `u`: 9, 10 and 20 sd out all returned the
  same 1.11e-15, which is quadrature noise rather than a tail. The
  excursion was then taken as `1 - max_cdf`, a subtraction of two
  numbers that agree to every bit, so it went NEGATIVE at 10 sd, and
  `first_passage` differenced the same quantities and returned a
  negative passage mass.

  Three things, because one alone was not enough and I measured each:

  1. the grid covers the threshold, with the SPACING preserved -- the
     point count grows with the range, up to a memory budget that
     accounts for the O(n L^2) transitions, and past that the caller is
     told rather than left with a silently coarser lattice;
  2. the exceedance is summed over the cells ABOVE `u` instead of
     subtracted from one, so it is a sum of small positive terms with
     full relative accuracy;
  3. the cell mass falls back to the midpoint density where `ndtr` has
     saturated, since the double-precision CDF reaches exactly 1 around
     8.3 sd and the difference underflows to zero there.

  With (1) and (2) alone the answer was exactly 0.0 at 9 sd and at 12
  sd alike -- no longer negative, still independent of `u`.

  | threshold | before | after | exact |
  |---|---|---|---|
  | 6 sd | 9.911e-10 | 9.878e-10 | 9.869e-10 |
  | 9 sd | 1.110e-15 | 1.128e-19 | 1.1286e-19 |
  | 12 sd | 1.110e-15 | 1.780e-33 | 1.7765e-33 |
  | 20 sd | 1.110e-15 | positive, decreasing | -- |

  `first_passage` at 9 sd was `[-3.1e-15, 1.0]` and is now
  `[1.09e-19, 1.0]`.

- Malformed portfolio limits are refused, not dropped (#247). `nameCaps`
  and `groups` encode name and sector caps, so a typo that DROPS a
  constraint returns an ordinary-looking result that is simply
  under-constrained -- worse than an error. In the browser:

  | input | before |
  |---|---|
  | `nameCaps` of length n-1 | last name uncapped; an 80% position came back with `maxViolation` 0 |
  | `nameCaps` of length n+1 | silently truncated to n |
  | a group index of n | wrote past the row; every runner NaN, reported feasible |
  | a negative group index | stored as a non-element property, member silently ignored |
  | an `A` row of the wrong width | the constraint vanished |

  Two of these needed the python side too, because the ports disagreed
  about what the input MEANT rather than both being wrong. Numpy read a
  negative group index as counting from the end, so python silently
  capped the LAST name where the browser dropped the member. Neither is
  documented and neither is what a group membership means, so both
  refuse it now.

  A non-finite `name_caps` ENTRY is left alone: "NaN/None entries
  skipped" is the documented contract, meaning no cap for that name, and
  my first cut broke it. That is a feature in both ports.

- A worthless dividend prices at zero, in the browser AND in R (#242).
  `prices_from_dividends` maps only a MISSING quote to `nan_value`. The
  browser used `Number.isFinite(x) ? x : nanValue`, which conflates every
  non-finite value with a missing one, and both ports divided by the
  dividend unconditionally. So an infinite-dividend entrant took
  `1/2000` of the book instead of nothing, a dividend of `0` produced
  `Infinity` and then `NaN` after normalising, and a NEGATIVE dividend
  came back as a negative probability.

  The issue reported the browser. R shares two of the three: only the
  `Inf` case was right there, because `1/Inf` is 0 on its own. Both now
  follow python exactly -- a non-positive dividend (and `-Inf` with it)
  prices at 0, `+Inf` prices at 0, a missing quote still takes
  `nan_value`, and the book is normalised only when its total is
  positive, so an all-infinite book is zeros rather than `0/0`.

  | dividends | was (browser) | was (R) | now, all three |
  |---|---|---|---|
  | `[2, 4, Inf]` | 0.666, 0.333, 0.00067 | correct | 2/3, 1/3, 0 |
  | `[2, 4, 0]` | 0, 0, NaN | 0, 0, NaN | 2/3, 1/3, 0 |
  | `[2, 4, -5]` | 0.909, 0.455, **-0.364** | same | 2/3, 1/3, 0 |
  | `[Inf, Inf]` | 0.5, 0.5 | NaN, NaN | 0, 0 |

- The browser differentiates and polishes the factor law it was GIVEN
  (#209). `raceProbabilities` has always accepted caller-supplied factor
  nodes and weights, `{V, D, F, W}`. `raceJacobian` and `polishRace`
  rejected `F` and `W` outright, and `raceJacobianExplicit` built its own
  standard-normal Hermite rule whenever `V` was nonzero. So the browser
  could PRICE a discrete or otherwise non-Gaussian factor and could not
  differentiate it: dropping `F, W` is not a workaround, it silently
  changes the model.

  This was not a cosmetic gap. On a two-point law `F = [[-3], [3]]`,
  `W = [0.5, 0.5]`, the Jacobian the browser returned differed from the
  true one by 0.205 in absolute terms. It now agrees with finite
  differences of the same forward to 8.1e-12, and `polishRace` threads
  the law through its forward, its Jacobian AND the inverse that builds
  `mu0` -- polishing under a different law than the caller priced with
  optimises the wrong model. A binding cap of 0.35 reprices to
  (0.35, 0.30, 0.35) under the caller's own nodes.

- The browser prices the one-leaf tree (#241). An EMPTY linkage is the
  valid scipy-style spelling of a hierarchy with one leaf, and
  `treeFromLinkage([])` computed the leaf variance as
  `1 - rho[parent[i]]` with `parent[i] = -1`. Javascript has no negative
  indexing, so that is `undefined` and `D` came out `[NaN]`; pricing the
  tree then failed instead of returning the certain `[1]`. The guard was
  already written correctly one loop above, for the node strengths.

  Python reaches the right answer by accident: numpy wraps `rho[-1]` to
  the sole zero entry. Both now give `D = [1]` for the empty linkage and
  `D = [0.5, 0.5, 1]` for a three-leaf one.

- A coordinate with no idiosyncratic variance is treated as
  deterministic, in all three structured-MVN ports (#206). Given the
  factor draw such a coordinate is a CONSTANT, `X_i = mu_i + v_i . f`, so
  its conditional cell is an INDICATOR, not a gaussian interval. Every
  port divided by `s_i = 0` anyway. Off the boundary that happened to give
  the right answer; on an inclusive boundary it is `0/0`, so the
  documented `P(X_1 <= 0) = 1` for `X_1` identically zero came back as
  `nan` from python and Julia, and as "missing value where TRUE/FALSE
  needed" from R.

  A constant that lies outside its own interval now returns exactly
  `0.0` with method `outside-support`, rather than the `1e-300` the cell
  floor gave it and a trip through the recentered path looking for a
  probability that is not there. Checked against one-dimensional
  quadrature for the harder case where `D_i = 0` but `V_i != 0`, so the
  coordinate is constant only GIVEN the factor and the indicator
  restricts the factor region instead: filter 0.32379233, quadrature
  0.32379181.

- Julia broadcasts a scalar bound, as the specification does (#184).
  `winning.fastmvn` broadcasts with `np.broadcast_to` and the R port with
  `rep_len`, but `julia/FactorMvNormalCDF` called `collect` on the
  argument. A scalar `Float64` is not iterable, so the ordinary joint-CDF
  spelling `mvn_cdf_fast(V=V, D=D, upper=0.0)` threw before evaluating
  anything, on the structured and the delegated dense path alike. A
  length that is neither 1 nor `n` now raises with both numbers named,
  rather than recycling silently.

- Quadrature weights are RELATIVE, in every verb that takes them (#208).
  `W` and `c*W` describe the same factor law, and every verb normalises
  its own result, so the common scale cancels -- except in the
  pre-normalisation mass checks, which compared an unnormalised row sum
  against 1. `removal_shares` and `ordered_probabilities` therefore
  REJECTED `W = [5, 5]` while accepting the identical law
  `W = [0.5, 0.5]`, with a "mass defect 9.00e+00" that is just the
  weight total minus one.

  The issue named `removal_shares`. Sweeping every public verb that takes
  `mu`, `F` and `W` found two more: `ordered_probabilities` raised the
  same way, and `plackett_luce_prefix_logprob` returned a
  log-probability shifted by exactly `log(sum W)` -- the same law spelled
  `[5, 5]` read -1.5071 as +0.7955 -- because it skips `_setup` entirely
  when the caller supplies the law.

  `_setup` is where the factor law is assembled, so it is the one place
  the rule is decided, as `as_loadings` is for `V`. Every rule the
  library generates already sums to one, so nothing it produces changes;
  a zero or negative weight total is now refused with a reason instead of
  being carried into a mass check. The sweep lives in
  `tests/test_shape_contract.py`, which fails if a new verb takes a
  factor law and is not covered.

  The R and Julia helpers clamp in floating point before converting
  (#228). Both computed the uncapped requirement in a fixed-width integer
  and overflowed BEFORE `min(need, 8193)` -- in the very regime the cap
  exists for. A narrowest sd of 1e-10 needs about 5.9e11 points: R's
  `as.integer()` returned NA, so the `if (need > 8193)` meant to warn
  errored with "missing value where TRUE/FALSE needed", and Julia threw
  `InexactError`. Python was unaffected only because its integers are
  unbounded, which is precisely why a port cannot inherit a numeric
  argument from it. All four now return 8193 there and warn; the browser
  then rejects the field on the mass check, which is the right layering.

- Top-k and rank refine the lattice to the NARROWEST runner, in all four
  engines (#224). The window is set by the widest runner and the grid by
  `points`, so a heterogeneous field left the narrowest density between
  samples: sds of 0.093 and 6.02 at the default 513 points gave a spacing
  of 0.174, nearly twice the narrow runner's whole standard deviation,
  and its top-4 membership came out 4.4e-3 wrong.

  The mass check could not see it, and no tightening of that check would
  have. It is ONE SCALAR -- the memberships sum to k -- and runner-level
  errors of opposite sign cancel in it: the raw total was 3.99440 against
  a tolerance of 0.02, comfortably inside, and the routine then rescaled a
  wrong vector to sum to four. The cure is resolution, not a tighter
  aggregate.

  Same rule the win race has had all along (`races.forward_grid`): about
  two points per narrowest sd, capped at 8193, warning when the cap still
  leaves the lattice coarse. Measured on the reported field, the error
  falls from 4.4e-3 to 4.8e-9 at the default `points`, and stops moving
  with resolution at all -- 513 and 2049 now agree to 1e-9 where they
  differed by 4.4e-3.

  It subsumes two earlier rejections. The #203 field promotes itself to
  2171 points and the #221 field to 6845, both then agreeing with an
  8193-point answer to 5e-11, so neither has to be refused any more. The
  guards from #221 stay as the backstop for what refinement cannot reach:
  a field whose narrowest sd is 5e-5 needs about a million points, and it
  warns and is rejected. Tests cover all three bands -- resolved, warned,
  rejected. Parity vectors are unchanged, since the refinement does not
  fire on fields with mild scale spread.

- GMRFExtremes integrates its transition kernel over each lattice cell
  instead of sampling the density (#244). `npdf(z) * dx` is a probability
  only where the density is flat across a cell. An innovation sd far
  below the lattice spacing makes the kernel a SPIKE between samples, and
  the spacing is set by the MARGINAL sd, so a chain with innovation
  sd 1e-4 gave transition columns summing to about 80: `max_cdf` returned
  79.988 for a probability, `excursion_probability` -78.988, and
  `first_passage` a vector with a -79.488 in it.

  The cell mass is a CDF difference with the variance deflated by
  `dx^2/12`, which is exactly what averaging over a cell adds. That
  matters: the plain CDF difference is exact in mass but smooths by a
  boxcar at every step, and it measured WORSE than the old midpoint rule
  where the old rule worked. With the deflation the resolved regime is
  unchanged to the digit, and the unresolved one gets its correct
  degenerate limit.

  | innovation sd | before, 200 points | after | before, 3200 | after |
  |---|---:|---:|---:|---:|
  | 1.0 | 1.3e-4 | 1.3e-4 | 5e-7 | 5e-7 |
  | 0.25 | 3.6e-4 | 3.6e-4 | 1.4e-6 | 1.4e-6 |
  | 0.01 | **1.1** | 1.6e-3 | 3.4e-5 | 3.4e-5 |
  | 1e-4 | **160** | 1.6e-5 | **9.5** | 1.6e-5 |

  Renormalising the columns would have produced numbers in [0, 1] and
  hidden the resolution failure, which is what #217 and #221 are about.

- The Euler-Maclaurin end correction is gone from both browser copies of
  the tabulated base (#216). #211's description and this changelog both
  said the correction measured worse and was removed; it was left in the
  code, so an undocumented numerical change landed on `main` and it
  touched every tabulated base, not just the `t4` span widening that PR
  was about. Measured on the committed fixtures, removing it:

  | fixture | with correction | without |
  |---|---:|---:|
  | skew forward vs scipy | 4.518e-7 | 4.472e-7 |
  | t4 forward vs scipy   | 8.439e-7 | 8.423e-7 |
  | skewNormalBase(0) = normal | 2.68e-7 | 3.52e-7 |

  Two of the three improve and the third degrades, all of them a fifth or
  less of their tolerances -- which is the point: the correction never did
  anything, and it could not have. The cumulative is chained across three
  pieces with two different step sizes, corrected per piece with that
  piece's `h` and with nothing at the joins, and `f'(a)` was taken as
  `fpL[0]`, which the centred-difference helper never writes, so it was
  identically zero rather than the derivative at the left end. What
  actually closed the 1e-5 survival gap in #211 was the span widening,
  `BASES.t4` `[12,12] -> [24,24]`. Both copies stay byte-identical.

- `polishRace` accepts `mu0` again (#207). It reads the option as
  `const { mu0: mu0In = null } = opts`, and #204's allowlist named the
  destructured LOCAL, `mu0In`. So a call that had worked since the
  function was written threw `unknown option 'mu0'`, while `mu0In` was
  accepted, ignored, and then failed with `give p0 or mu0`.

  The surface test that exists to catch this searched the function body
  for the allowlisted string and found the local name, so it passed. It
  now parses the destructuring and compares PUBLIC keys, and a second
  test covers the opposite direction -- a key the function reads that its
  allowlist rejects, which is the half that refuses valid callers and the
  half #207 actually was. Sweeping all 21 guarded browser APIs that way
  turns up no others. `parity/check_js_api.mjs` calls `polishRace` both
  ways, because neither direction is visible without making the call.

  The first cut of that sweep exempted forwarding wrappers outright, and
  review pointed out the hole (#237): a wrapper reads nothing off `opts`,
  so the audits had nothing to compare its allowlist against and skipped
  it -- leaving `bottomKProbabilities` and `locScaleFromWinAndSecond`
  unguarded in exactly the direction that refuses valid callers. Dropping
  `D` from the first one's list turned `bottomKProbabilities(mu, k, {D})`
  into `unknown option 'D'` with all three source audits still green. The
  exemption now names the API each wrapper forwards to and requires the
  two allowlists to be equal, which is a checkable claim rather than a
  waiver, and the checker calls both wrappers with every option at a
  non-default value.

- The browser inverse honours the two options it advertised (#226).
  `targetFloor` and `returnInfo` were on `abilitiesFromRace`'s allowlist
  and read by nothing, so they passed validation and vanished -- the
  precise failure the allowlist exists to prevent, reintroduced by
  deriving that list from python's signature rather than from what the
  function reads. It now matches python: a zero share raises, because it
  has no finite inverse; `targetFloor` floors deliberately and reports
  which entries were floored; `returnInfo` returns the record rather than
  the bare vector, and does not change the answer.

  A test now requires every allowlisted key to be read by the function
  that advertises it. Two functions legitimately forward their whole
  options object onward, and that is DECLARED rather than inferred --
  "the body mentions opts somewhere" would have excused this very bug,
  since `abilitiesFromRace` forwards on its structure branch while
  `targetFloor` vanished on every other path. Sabotage-tested by putting
  an unread key back.

- The browser honours the loading-shape contract, in every module that
  takes `V` (#232). `winning.shapes.as_loadings` is the one place the rule
  is decided -- `V` is `(n, rank)`, one ROW per contestant, and a scalar,
  a length-n vector, `(n, rank)` and `(rank, n)` are all the same race.
  Four browser modules decided it for themselves instead, by indexing `V`
  and taking the rank from `V[0].length`. So a length-n vector threw
  `V[i].reduce is not a function`, a valid `(rank, n)` matrix was read as
  rank n and rejected with a message about the rank cap, and a RAGGED `V`
  was truncated to the first row's width and answered all-NaN with no
  complaint at all. `core.mjs` now exports `asLoadings`, and `races.mjs`,
  `topk.mjs` and `polish.mjs` call it at the door. All four spellings now
  agree with the python reference to 1.4e-16, and `(rank, n)` is
  bit-identical to `(n, rank)`.

- Halton bases are generated, not tabulated (#233). The low-discrepancy
  nodes read their primes from a literal array: 24 entries in
  `races.mjs`, 16 in `demo.mjs`. One factor past the end gave
  `base = undefined`, and the node loop produced NaN rather than an error,
  so a rank-25 race and a rank-17 demo returned NaN for every runner in
  silence. `firstPrimes(d)` generates them. This is the same defect as
  R's 30-prime table in #190, in a tree I did not grep when I fixed that
  one; the browser checker now exercises ranks 8, 17, 25 and 40.

  Both fixes are guarded behaviourally in `parity/check_js_api.mjs`, which
  CALLS the functions rather than reading the source. Rehearsing four
  sabotages against it found a fifth defect in the checker itself: an
  exception on a happy path killed the file, so the run failed with no
  named check and every later check silently went unrun. A new `accepts()`
  helper turns a thrown exception into a named FAIL.

- The pre-renovation `src/` package is gone, all but the one part still
  used. It had sat since the August renovation: not packaged (`setup.py`
  lists only `winning.*`), not collected (`pytest.ini` does not name it),
  and four of its filenames -- `lattice_calibration`, `lattice_conventions`,
  `skew_calibration`, `std_calibration` -- shadowed live ones under
  `winning/classic/`, so a grep returned two hits with nothing saying
  which was current. Those are deleted, with `elo`, `kernels`, `shims`,
  `thurstonerating`, the old test tree and the benchmarks: nothing
  referenced any of them.

  What survives is `attic/src/winning`, holding the dependency closure of
  Glicko-2 -- `glicko2.py`, `exact.py`, `ratingsystem.py` -- because six
  chess experiments compare against it and the live package has no
  Glicko-2.

  **It had stopped working.** `exact.py` imported the external `thurstone`
  package, which is retired, and `winning.thurstone` is now a tombstone
  that raises on import, so every one of those experiments would have
  failed at the Glicko-2 step. It imports `winning.research` now, which is
  the migration that tombstone's own message prescribes. Verified end to
  end: A beating B three times gives A 1753, B 1247, win probability 0.82.
  A test covers it, since nothing else looks at that directory -- which is
  precisely how it broke.

- The sampler goodness-of-fit test uses a STABLE seed (`zlib.crc32`
  rather than `hash`). `str.__hash__` is salted per process unless
  `PYTHONHASHSEED` is set, so `np.random.default_rng(hash(name) % 2**32)`
  drew a different sample on every run and re-rolled the test's own 9e-5
  tail risk each time. Thirteen bases across six CI platforms is 78 draws
  per round, which is a failure every few rounds: one hit a macos runner
  at 0.010262 against the 1e-2 bound, on a pull request that changed only
  browser javascript. The comment in the test blamed platform differences;
  those are why the scipy-backed samplers consume the stream differently,
  not why the draw changed between two runs on the same machine.

  Each (base, platform) pair now has one fixed draw: it passes forever or
  fails immediately, rather than being re-rolled. Locally the worst base
  sits at 0.006956, a 1.44x margin, and over 120 seeds the previously
  failing base has median 0.0038 and max 0.0067.

- All four structured-MVN ports reject an empty rectangle instead of
  pricing it at the underflow floor (#235). `P(lower <= X <= upper)` with
  `lower_i > upper_i` is an EMPTY event. Python, the vendored standalone
  python, R and Julia each formed the negative conditional cell --
  `Phi(0) - Phi(1) = -0.341344746...` -- and then clamped it with
  `max(cell, 1e-300)`. So an impossible observation came back as a finite
  probability, and in log-likelihood code as about `-690.8` rather than
  `-inf`. On the recentered path it is worse than a clamp: importance
  integration then integrates the artificial constant cell.

  `mvtnorm::pmvnorm`, which `r/mvtnormfast` is a drop-in for, raises on
  reversed bounds and returns 0 when a coordinate has `lower == upper`.
  All four ports now do exactly that, and report the degenerate case as
  method `degenerate-rectangle` with a value of exactly `0.0`, not
  `1e-300`. The error names the offending coordinate.

  The check sits in front of the dense routes too, not only the factor
  one. `scipy.stats.multivariate_normal.cdf` returns the NEGATIVE number
  `-0.341...` for a reversed rectangle rather than raising, so the python
  fallback branch needed its own guard; the julia dense delegation and
  the R `mvtnorm` fallback are covered the same way. Distinct from #196,
  which is about cancellation on VALID upper-tail intervals.

- `rprobit_fast` and `mlogit_fast` reject a malformed choice set instead
  of reshaping it (#230). Both price a field by a POSITIONAL reshape --
  `matrix(X %*% beta, nrow = Tn, ncol = J, byrow = TRUE)` -- so row order
  alone decides which alternative a row is priced as, and the only guard
  was a count: `nrow(df) == Tn * J`. An observation that duplicates one
  alternative and omits another still has J rows, so it passed, and the
  duplicate row was priced as the alternative that was missing. The
  reported case fits a covariate value of 10 onto an alternative that
  does not exist for that observation and returns an ordinary-looking
  coefficient.

  The contract is one row per (observation, alternative), which is a
  table and not a total, so both packages now check the contingency table
  and name the offending observation and alternative. A well-formed panel
  is untouched.

- The browser inverse honours the two options it advertised (#226).
  `targetFloor` and `returnInfo` were on `abilitiesFromRace`'s allowlist
  and read by nothing, so they passed validation and vanished -- the
  precise failure the allowlist exists to prevent, reintroduced by
  deriving that list from python's signature rather than from what the
  function reads. It now matches python: a zero share raises, because it
  has no finite inverse; `targetFloor` floors deliberately and reports
  which entries were floored; `returnInfo` returns the record rather than
  the bare vector, and does not change the answer.

  A test now requires every allowlisted key to be read by the function
  that advertises it. Two functions legitimately forward their whole
  options object onward, and that is DECLARED rather than inferred --
  "the body mentions opts somewhere" would have excused this very bug,
  since `abilitiesFromRace` forwards on its structure branch while
  `targetFloor` vanished on every other path. Sabotage-tested by putting
  an unread key back.

- `rank_probabilities` keeps BOTH guards, before and after normalisation
  (#221). The entry above replaced the raw check with a post-normalisation
  one, and that was wrong: they are independent, not alternatives. Row
  normalisation can ERASE a gross raw defect. On a field whose sds span
  232x the raw matrix is off by 0.249 in a row and 0.199 in a column, and
  dividing by those same row sums leaves a column defect of 0.0047 --
  inside the 5e-3 tolerance -- so it returned a false success, while
  `top_k_probabilities` rejected the same field at 0.056. The raw check
  sees the quadrature; the post check sees what the caller gets; neither
  implies the other.

  The two fields now on record prove the independence, and each slips past
  the guard that does not catch it: #221's is caught only before
  normalisation, #203's only after. A test asserts that, and another
  asserts what the user actually saw -- that rank and top-k agree about
  whether a field resolves at all. Python, R, Julia and the browser all
  carry both; R and the browser agree with python to 9e-10 at 2001 points.

- Binary choices fit in `rprobitfast` and `mlogitfast` (#183). The
  triangular-loading loop read `for (row in (col + 1L):J)`, and at J = 2
  with the default rank 2 the second pass evaluates `3:2` -- which in R
  is the two-element vector `c(3, 2)`, counting DOWN, not an empty range.
  The first assignment was therefore `V[3, 2]` on a 2x2 matrix and every
  binary-choice fit died with "subscript out of bounds"; `nw` counts one
  free loading there, so `wfree[2]` was past the end of the parameter
  vector as well. `col + seq_len(J - col)` is empty exactly when it should
  be, and identical elsewhere -- checked, not assumed: at J = 5, rank 2
  the two loops visit the same seven cells in the same order.

  Fixed in all three copies of the loop (`mlogitfast/R/mlogit_fast.R`,
  `rprobitfast/R/engine.R`, `rprobitfast/R/rprobit_fast.R`). A 180-subject
  binary probit now recovers a true slope of 0.8 as 0.757, where it raised
  before.

- The browser factor race's own parity suite runs in CI (#140, second
  half). `js/factor/test_parity.mjs` checks the tabulated bases against
  scipy-generated vectors, and nothing ran it -- which is why it sat
  failing on `main` at 1.01e-5 against its own 2e-6 tolerance until #211.
  An ungated suite stays broken for exactly as long as nobody happens to
  run it. It is now a step in the `parity` job, alongside the vector
  check, both port checkers and the browser API guards.

- `rank_probabilities` validates the matrix it RETURNS, in all four
  engines (#203). It checked the raw quadrature matrix, divided by the raw
  row sums and returned that, and row normalisation is not neutral: it
  makes every row exact and MOVES the columns. On a field whose sds span
  73x (0.19 to 14.3) at 513 points, the column excess grew from 4.5e-3 to
  5.4e-3 through that division, past the tolerance the check had just
  applied -- and the documented identity, that cumulative rank rows
  reproduce `top_k_probabilities`, broke by 2.6e-3. Nothing looked at the
  matrix afterwards.

  The columns are deliberately NOT forced. Alternating row/column scaling
  would make both identities exact and would do it by hiding what caused
  the defect: the same field at 2001 points has a column error of 3.5e-9,
  so the quadrature is what is wrong, not the normalisation. Raising says
  so, and the error now names both errors and where they were measured; a
  doubly stochastic answer to a question the lattice could not resolve
  does not. Above 2001 points that field's cumulative rows reproduce
  `top_k_probabilities` to 3.5e-9, which is the quadrature's own error.

  Python, R, Julia and the browser all carry it, and R and the browser
  agree with python to 1e-15 on the fixture at 2001 points.

- The browser factor race's Student-t4 base integrates over a window wide
  enough for its tails, and `js/factor/test_parity.mjs` is green for the
  first time in a while. Its `t4 forward shares vs scipy` check had been
  failing at 1.01e-5 against a 2e-6 tolerance, and the cause was neither
  the tabulated survival (accurate to 1e-9 against scipy's exact `sf`,
  measured) nor the lattice resolution (python at 257, 501, 2001 and 8001
  points spans 1e-7): it was the `spans` constant. A t4 keeps real mass
  far out, and 12 sd truncated it. Measured on that fixture at the default
  501 points:

      span   forward error   inverse over 501..4001 points
        12       1.01e-5     2.9e-7 .. 2.3e-6
        20       1.75e-6     2.9e-7 .. 5.0e-7
        24       8.42e-7     2.9e-7 .. 3.5e-7
        32       2.37e-7     2.9e-7 .. 5.3e-7
        40       1.39e-7     NaN at 501, 1001 and 4001

  Both ends cost something, which is why this is a table and not a maximum:
  too narrow drops tail mass, too wide spreads a fixed point budget until
  the bulk is under-resolved. 24 is where the forward clears its tolerance
  with margin and the inverse is better than it was at every resolution.
  The NaN past 40 is the inverse's own fragility rather than this constant
  and is filed separately (#210); nothing ships near it.

  Recorded because it was nearly fixed wrongly twice: an Euler-Maclaurin
  correction to the cumulative, which measured 1.39e-7 against 1.21e-7
  without it and was removed, and a reading that blamed the 257-versus-501
  default mismatch, which accounts for 1e-7 of a 1e-5 gap.

- R's `fit_covariance` threw for every 2x2 covariance (#181). The closing
  solve is against `P o P = a I + b 11'` with `a = 1 - 2/n`, and at n = 2
  that `a` is exactly zero, so the matrix is rank one and `solve()` failed
  on any two-runner input, public `cov=` calls included. The python
  reference has had the two-runner branch all along -- one contrast, so
  the total is spread evenly -- and R now has it too, matching python to
  1e-14 at rho = 0, 0.6 and 0.95.

- The browser factor race no longer invents a longshot floor (#182), and
  its deployed copy is the same file as its source (#139). `tabulatedBase`
  clamped the lookup at the table edge for the density as well as the
  survival, so beyond 40 sd the density stopped decaying: a Student-t4
  two-runner race reported 3.5e-7 for gaps of 80 and 100 alike. Heavy
  tails are where that bites, since a t4 survival decays polynomially and
  no span makes the omitted mass negligible -- and the old normalisation
  divided by the inner mass alone, which is the same error twice. There is
  now a coarse outer tier to 4000 sd and one cumulative sweep across all
  of it, so the tail falls as it should: 4.9e-7, 8.8e-8, 2.6e-8, 1.0e-8,
  5.7e-10 at gaps 40 to 200, a ratio of 18 from 100 to 200 against the
  2^4 = 16 that t4's exponent predicts.

  `docs/assets/js/factor_race.mjs` is what three doc pages load and is a
  copy of `js/factor/factor_race.mjs`. It had silently missed the loading
  gauge fix (#139) and would have missed this one the same way, so a test
  now requires the two to be byte-identical.

- Every browser entry point validates its own options, not two of twenty.
  The guard added for `cov=` covered `raceProbabilities` and
  `abilitiesFromRace`; review walked into the rest inside a day, which is
  fair, because a javascript object swallows a key nobody reads and
  eighteen exports were still relying on the language to catch what it
  cannot. `checkOpts` now lives in `core.mjs` with the reasons worth
  giving, and each of the twenty declares its own key set. A test fails
  if any options-object export does not call it, and
  `parity/check_js_api.mjs` CALLS all twenty-one cases rather than reading
  the source for markers -- which is how the first round shipped.

  Two of those swallowed keys were changing the answer:

  `rankProbabilities` ignored `V` and `qa` and returned the INDEPENDENT
  rank matrix (#199) -- plausible, doubly stochastic, and for the wrong
  model. It now takes the same factor-node mixture `topKProbabilities`
  does, matching python to 2e-16 with and without loadings; the loadings
  move that fixture's matrix by 0.096, which is the error that used to be
  silent. A parity scenario pins it, declared for the browser because R's
  `rank_probabilities` does not take `V` yet (#202) -- the metadata says
  so in the open rather than the scenario being left out.

  `locScaleFromTopkPair` and `locScaleFromWinAndSecond` ignored `V` and
  could report `converged: true` (#200). Python RAISES there, because with
  fixed loadings two curves carry 2n - 2 numbers against 2n - 1 unknowns
  and a flat direction survives the lost rescaling gauge. The browser
  carries that reason now instead of turning a required refusal into a
  confident answer.

- Six defects in the same day's work, all found by review within hours of
  merging, all fixed here. Recorded plainly because the pattern is the
  lesson: a safety net built quickly has holes, and four of these six were
  in the net rather than the engine.

  **The GHK route crashed above 31 runners** (#190). `.halton_unit` held a
  30-prime table and called `stop()` past it, so a degraded `cov=` at n=32
  terminated a call that used to return a factor-fit answer. Primes are
  generated now. The family's high-dimensional projections were the real
  question, so the agreement was measured rather than assumed: max|R -
  python| is 2.7e-4 at n=16, 5.6e-4 at n=32 and 3.6e-4 at n=48, all far
  inside the 4.6e-3 that pricing the degraded fit costs.

  **R routed on a predicate that missed two of python's three failure
  classes** (#189). `close_fit` clamps `D` at `1e-3 * mean(diag(C))` while
  the degradation test compared it against `1e-6 * diag(C)` -- three orders
  of magnitude apart, so a clamp-bound fit counted ZERO bound entries and
  was priced rather than routed, silently restoring the divergence #188
  had just closed. The clamp is now reported by `close_fit` and tested
  against, and the pairwise-contrast residual python also keys on is
  computed. On the n=8 fixture `bound` goes 0 -> 8.

  **A `ports` typo made a scenario skip everywhere and still pass**
  (#191). `"r"` or `"bogus"` matched neither checker, both printed a skip,
  and CI exited 0: a committed fixture became a no-op. The names are a
  closed set now, validated when vectors are written and again when they
  are checked.

  **A NaN passed the staleness gate** (#185). `d = max|a - b|` is NaN if
  either side is, and IEEE makes both `d <= tol` and `d > tol` false, so
  the row printed STALE and the process exited 0 -- a false negative for
  precisely the catastrophic regression the gate exists for. Non-finiteness
  is now its own failure, on either side and on the tolerance.

  **Each browser API accepted the other's options** (#186).
  `raceProbabilities({nIter: 1})` and `abilitiesFromRace({returnSlopes:
  true})` returned plausible answers while ignoring the key, because one
  shared allowlist served both -- recreating the exact failure mode the
  guard was added to remove. Separate allowlists, and the inverse hands the
  forward an explicit object instead of spreading its own options through.
  `parity/check_js_api.mjs` now CALLS these, in the gated job: the previous
  tests read the source for markers, which is why this shipped.

  **The surface registry covered two modules of seven** (#187).
  `top_k_jacobians`, `race_jacobian`, `polish_race` and `fit_covariance` --
  three exported by R, two by the browser -- had no declared status while
  this file claimed to cover the surface. Discovery now walks every factor
  module (53 verbs, up from 28), and a second test audits the other
  direction: an R or browser export that answers to no python verb must be
  declared too. It immediately found two undeclared browser exports.

- R serves the `cov=` route itself, forward and inverse (#173 in part).
  The warning added above said the packages disagree by design; they now
  agree. `r/winning/R/ghk.R` ports the GHK the python package routes a
  degraded fit to, with both properties that route learned the hard way:
  the runners are sorted into a canonical order before the estimate and
  mapped back, so the answer is exactly permutation-equivariant where a
  fixed point set was 8.8e-3 label-dependent; and everything stays in log
  space, because a runner far behind underflows to zero and the inverse
  Newton-steps on log residuals. Halton uniforms keep the package
  dependency-free where python uses scrambled Sobol.

  Measured against the python route on its own n=8 fixture: 3.4e-5 at
  4096 nodes, against 4.6e-3 for the fit R used to price -- a factor of
  135 -- and exactly equivariant. GHK accumulates d log p / d mu in its
  conditioning pass, so the inverse Newton-steps against the routed map
  with those slopes rather than against the fit; routing only the forward
  would make the two front doors describe different races, which is
  python's #164. The round trip closes to 2.6e-10.

  The degraded-fit warning stays for the paths that cannot route -- the
  slopes, a non-normal base -- exactly as in python.

- The parity harness can express partial coverage. A scenario may declare
  which ports implement it, and the others print a visible skip instead of
  a failure; before this, a capability one port lacked could only be
  expressed by leaving the scenario out entirely, which is how the
  browser's silent `cov=` survived. Two scenarios pin the route
  cross-language (R: 3.4e-5 forward, 1.4e-10 on the inverse; the browser
  declares the skip), and `bottom_k_probabilities`, `hermite_nodes` and
  the inverse under a non-normal base are now covered in all three.

- Closing the port gaps the surface audit made visible, starting with the
  one that was silent. R serves `cov=` and has no GHK, so where python
  routes a degraded fit to scrambled-Sobol GHK, R prices the fit -- 4.6e-3
  apart on the n=8 exactly-rank-3 correlation -- and `fit.R` contained no
  `warning()` at all. `fit_covariance` now reports the two failure classes
  python keys on (the fit degenerating to full rank or driving D onto its
  floor, and a bad residual), and `race_probabilities`/`abilities_from_race`
  warn on them, naming the measured gap and saying the two packages
  disagree here by design. A healthy fit is still priced in silence, and
  agrees with python to 4.5e-4 (Halton against Sobol nodes). Tested on
  both sides: R's own suite, and the surface test, which now requires the
  R warning exactly as it requires the browser's guard -- a waiver for
  `cov=` is only allowed while every port says what it is doing.

  The browser keeps rejecting the key rather than gaining a fit: its
  `fitGrammar` is a reduced pipeline (blocks omitted for latency), so
  wiring it in would trade one silent divergence for another.

- Cross-language divergence is now detected rather than stumbled upon.
  The parity comparison has existed for a long time and had **never been
  gated**: `parity/check.R` and `parity/check.mjs` were run by hand, which
  is why three divergences reached `main` before anyone noticed -- the
  rank-one handover (#153), the pair closed form's weight normalisation
  (#171) and the inverse's damping (#178), each ported only after the
  fact. A CI job now runs both checkers on every pull request, and first
  asserts the committed vectors still describe the python reference: a
  python change that moves a scenario without regenerating them leaves the
  ports compared against yesterday's answers, which was true of eleven
  scenarios when the job was written.

  `tests/test_port_surface.py` covers what no scenario can, since the
  failures that hurt were code nobody called. Every public race verb
  carries a declared status per port -- covered by parity, present but
  uncovered, or absent with a reason -- and a new verb fails the suite
  until someone decides. Every keyword of `race_probabilities` and
  `abilities_from_race` must be exercised by a scenario or waived by name.
  The rule that matters is that a declared gap must be a LOUD gap: `cov=`
  may be waived only because the browser now rejects the key, having
  previously accepted it and returned the independent race. Sabotage-
  tested: an undeclared public verb, a port dropping a verb it claims, a
  new unexercised keyword and the browser quietly accepting `cov` again
  each fail.

  Two gaps the audit found and closed rather than waived: `bottom_k_
  probabilities` and `hermite_nodes` are exported by all three engines and
  were exercised by none, and the inverse had never been run under a
  non-normal base in any port. Scenarios added for all three, and
  `hermite_nodes` immediately earned its keep -- the ports pruned the
  product grid without renormalising, so their weights summed to
  1 - 2e-9 against exactly 1 in python. The R comment asserted it matched
  "exactly as the reference", which stopped being true when python started
  renormalising and the ports did not follow. Both fixed; 44 scenarios now
  agree to 1e-15 there.

- Port audit against the python reference, prompted by three divergences
  the 39 parity scenarios did not catch (#153's handover, #171's pair
  weights, #178's damping). Every decision constant in the three race
  engines was extracted and compared: 27 of 27 agree. Two real defects
  turned up outside that set.

  `race_probabilities(cov=)` in the browser port **silently returned the
  independent race**. `cov` is not among the keys the options object
  destructures, and a javascript object swallows a key nobody reads, so
  the answer was bit-identical to `D = 1` -- including for an all-zero
  covariance matrix. Unknown option keys now throw, in both
  `raceProbabilities` and `abilitiesFromRace`, with `cov` named
  explicitly and pointed at `fitGrammar`. Python and R get this from
  their languages (TypeError, unused argument); only an options object
  needs it spelled out, and a test pins all three.

  R's `fit_covariance` died with "subscript out of bounds" on an n = 8
  exact-rank-3 correlation -- the #118 fixture. The greedy allocation
  (k global + m eigendirections + one per block) can ask for more
  columns than there are eigenvectors, 10 at n = 8, and where python's
  `_top_eigen` truncates silently, `seq_len()` ran off the end. Clamped
  to n. On a healthy fit R now agrees with python to 4.5e-4, which is
  the Halton-versus-Sobol node families, not a rule difference.

  Known and deliberate gaps, recorded rather than closed: the ports have
  no GHK dense route (#161/#164), no temperature, and no ordered
  prefixes, so `cov=` on a DEGRADED fit differs by design -- 4.6e-3 on
  that fixture, where python routes to GHK and the ports price the fit.
  The browser port also accepts a narrower set of `V` shapes than
  `as_loadings` does; it raises rather than mispricing, so it is safe.

- The inverse's damping can go back up, and a monotone mode is summed
  rather than waited out (#178). `_jacobi_sweeps` gave two mechanisms one
  number: the Richardson damping, a persistent fact about the Jacobian's
  spectrum, and a safety net that undoes a sweep failing to contract and
  halves the damping, a response to a transient. Sharing `alpha` meant an
  early transient drove it to the 0.1 floor with nothing able to raise it
  again. On a dense short-length-scale correlation at n = 30 the residual
  fell to 5.7e-1 by sweep 10, ROSE back to 1.1 by sweep 30 as the floor
  took hold, then crawled at 0.981 a sweep and was still 3.2e-1 short at
  120 -- while the same sweeps with no damping at all converged in 93.
  They are now `alpha_base` (persistent) times `penalty` (transient,
  restored a third of the way back on each contracting sweep). Restoring
  `alpha_base` instead does not work: a contracting sweep does not repeal
  a negative eigenvalue, and the #149 heterogeneous cases then stop
  converging at all. Both directions are pinned by one test.

  The remaining mode is not the oscillation the damping was built for.
  Measured on the stalled iterate, the cosine between consecutive steps
  is exactly 1.0 and the residual falls monotonically: two runners 1.5e-5
  apart have a contrast sd of 0.014, so their difference is nearly
  unidentified and the own-slope preconditioner -- which sees each
  runner's own marginal, not the contrast -- understates the step by the
  same factor every sweep. Eigenvalue near +1, not -1, so damping was the
  wrong medicine. Collinear steps decaying geometrically are a geometric
  series, so the step is scaled by 1 / (1 - ratio) and the pair measured
  fresh: Aitken extrapolation in the iterate. It is gated to residuals
  above 1e3 tolerances, because nearer than that the ratio is noise and a
  hundredfold extrapolation overshoots (the top-k pair at n = 10 stalled
  at 1.3e-6 that way).

  Dense n = 16 / 30 / 40 now converge in 43 / 65 / 69 sweeps to ~1e-10 in
  probability where all three failed at 120. Unchanged: the pinned counts
  (n = 8: 10 sweeps, n = 150: 7), the heterogeneous cases (19, 18), the
  effective pairs (17) and the `(V, F) -> (V/c, cF)` invariance (14).

  **The "known limit" recorded against this case in the previous entry is
  withdrawn.** It was described there as two near-duplicate runners
  trading a residual, a mode no diagonal preconditioner could contract.
  That was wrong on the mechanism -- the iteration is monotone, not
  oscillating -- and wrong on the conclusion, since removing the damping
  entirely already converged.

  R and browser ports carry the split and the extrapolation. The
  persistent term is `alpha_base`/`alphaBase`, not `base`: `base` is the
  density argument in every port, and shadowing it made the R inverse die
  inside `.BASES[[base]]`. A test asserts both names and the shared gate
  across the three files.

- The factor-node rule is per rank, and rank 3 gets the order it needed
  (#156). One sharpness threshold of 3.0 served every rank, and at rank 3
  it was defending against a Gauss-Hermite cap of 15 that was itself worse
  than the scrambled-Sobol rule it escalated to: at sharp 4 the cap
  carries total variation 4.4e-4 against Sobol's 1.3e-4, while Q=31 --
  4067 nodes after pruning, half of Sobol's 8192, and 29791 before it,
  inside the same 1e5 budget -- carries 1.8e-5. The cap was the defect,
  not the family. `GH_RULE` now pairs each rank with its cap and the
  sharpness past which even that order loses: rank 2 (41, 3.75), rank 3
  (31, 4.75), rank 4 and up unchanged at (15, 3.0), because a rank-4
  tensor is already 10929 nodes and there is no cheap side to reach for.
  The tensor budget is measured on the cap rather than on a hard-coded 15,
  so raising a cap cannot quietly breach it.

  Measured at n = 250: a rank-3 field at sharp 4 takes 1.50s where the
  escalation took 3.04s, for total variation 2.1e-5 where it was 1.6e-4 --
  twice as fast and several times more accurate. This is the common case,
  not an edge case: a caller reported a calibration costing the same 76s
  at rank 2 and rank 3 because a realistic correlated field crosses the
  threshold at every rank. In correlation terms the old threshold is a
  communality of 0.82, and it is ONE runner's exposure that decides it,
  the statistic being a max -- which is also why the same field could cost
  four times more from one draw to the next.

  Both thresholds are the last sharpness at which Gauss-Hermite beat Sobol
  on EVERY field over 8 seeds, not the median one. That distinction is the
  whole of it: an earlier cut of this table used 3-seed medians and put
  rank 3 at 6.0, and the regression test written to defend it immediately
  found a field losing at 5.6. At rank 3, sharp 5.3 the median says
  Gauss-Hermite wins by 1.6x while the worst of eight fields loses by
  1.35x. The table in `races.py` carries the win rates.

  The R and browser ports carry the same table, and a test reads the caps
  and thresholds out of all three files and asserts they agree, as the
  rank-one handover test does. Not changed, and not measured here:
  `fastmvn._nodes_for` and `likelihood.nodes_for_likelihood` have their
  own `sharp > 3.0` rules over different integrands -- and `fastmvn`
  spells `sharp` without the sqrt(2), so three places compare different
  statistics to the same constant.

- `parity/vectors.json` is regenerated. The committed file had gone stale:
  eleven iterative scenarios (the inversions, the polish and loc-scale
  solvers) differed when regenerated on `main` itself, all below the
  checkers' tolerances, which is why both ports still passed.

- The compiled kernels now take the gauge-fixed loadings and return the
  normalised derivative, as the numpy spec does (#114, #124). The
  kernel does not center `V`; the numpy path subtracts each factor's
  mean loading (a common shock cannot move an argmin) before building
  its lattice window, and the compiled dispatch in `factor.core` and
  `methods.native.lattice` passed `V` uncentered -- a common shift of
  100 moved the forward by 3e-2 and the JVP by 1e-1 with rust on, 3e-16
  off. Centering now happens before the dispatch. The compiled JVP also
  returned the raw derivative of the unnormalised rectangle sum where
  `normalized=True` promises the quotient-rule derivative; the two
  differ by 3.5e-4 at 25 lattice points (the parity test ran at 3001,
  where the total mass is 1 to 1e-13 and the difference is invisible).
  The quotient is now applied from the compiled forward's masses, and
  the rust JVP sums to zero on the simplex as the numpy one does.
- `WINNING_PURE` is decided before the extension loads (#113). Nine
  modules each imported `fastrace` and then consulted the environment;
  under pure mode the extension still ran its loader, so a wheel with an
  ABI or dependent-library failure could take the package down when the
  user had asked for python. `rustconfig.load_fastrace(*kernels)` is
  now the one door: it returns `(None, False, False)` without importing
  under `WINNING_PURE`, and otherwise the module, whether it has every
  named kernel, and the active flag. `factor.permutations` gets its own
  ceiling (it borrowed `races`' flags, and `use_rust(True)` defaulted a
  missing `_RUST_OK` to True, reporting a kernel it could not call). A
  test asserts no module imports `fastrace` directly and that
  `import winning` under pure mode leaves it out of `sys.modules`.
- The `cov=` GHK route is permutation-equivariant and inverted by the
  same map (#162, #164). GHK conditions the runners in the order given,
  so one 8-runner field priced 8.8e-3 apart under two labelings and
  5.6e-3 from a 12M-path Monte Carlo reference at 1024 nodes; the route
  now sorts the runners canonically (by ability, ties by covariance
  row) before the estimate and maps back, which makes relabeling exact
  and, as it happens, halves the error, and spends 4096 nodes: 7.2e-4
  on that field in 13 ms (16384: 1.6e-4 in 46 ms). `abilities_from_race
  (cov=)` used to iterate against the fitted lattice while the forward
  returned GHK, so the two front doors described different races, 4e-3
  to 8e-3 apart on exact rank-1/3/5 fixtures. GHK now accumulates
  `d log p_i / d mu_i` in its conditioning pass (the score of the
  conditional product, holding the truncated draws fixed: 5-25% above
  central differences, a preconditioner not a gradient) and the inverse
  Newton-steps against the routed map itself with those slopes, in log
  space throughout (`qmc_ghk` returns `info["logp"]`, finite where `p`
  underflows: a runner displaced from its near-duplicates on a
  near-singular n=30 correlation has log p = -16000 at the warm start,
  a real value the step recovers from). The three fixtures and the
  #162 field round-trip to 1e-9 in 24-36 sweeps; a dense n=16
  correlation in 43. The degenerate fit's own-slopes are used for
  nothing: with `D` on its floor the conditional race is a near-step
  and the lattice inverse of the rank-1 fixture ran to a log residual
  of 690.
- The inverse damps by the contraction it observes and reads its scale
  off the nodes it is given; `abilities_from_topk(k=1)` shares both
  (#149, #151). Heterogeneous variances make the pair's negative
  Jacobi eigenvalue with no top-two share to gate on (`p = [.6, .2,
  .2]`, `D = [.03, .03, 1]`: share 0.8 exactly, 60 sweeps and 1.7e-4
  short; `[.45, .3, .25]` with `D = [.1, 30, 1]`: share 0.75). The
  sweeps now estimate the dominant mode from consecutive steps and take
  the Richardson damping for it, 2 / (2 - lambda) -- 2/3 at the pair's
  -1, which is why the fixed 0.7 was right where it applied -- and undo
  a sweep that contracts neither the max nor the rms residual. Both
  cases converge in 19; the dominant pair goes 19 -> 17, an ordinary
  n=8 field 13 -> 10, n=150 stays at 7. The warm start and step cap's
  scale is the median idiosyncratic variance plus the factor variance
  under the represented nodes, so `(V, F) -> (V / c, c F)`, the same
  forward map, gives the same inverse in the same 13 sweeps (reading
  `V` alone put the start 33x off at c = 0.03 and returned `[0, 4e-10,
  1]` for `[.6, .25, .15]`); the pair closed forms, forward and
  inverse, use the same node covariance when nodes are supplied (the
  forward gave 0.51 for an exact 0.70 at c = 0.03). `abilities_from_
  topk(q, 1)`, documented as `abilities_from_race`, kept the `n > 2`
  gate after #150 and failed on the same fields; it now runs the same
  sweeps with the win race's gate at k = 1 and the pair's at k >= 2.
  Known limit, stated in the sweeps' docstring -- WITHDRAWN, see the
  #178 entry above: two near-duplicate runners inside a large field were
  said to trade one residual between themselves, a mode no diagonal
  preconditioner contracts. The mechanism was misread (the iteration is
  monotone, not oscillating) and the conclusion was wrong: the damping
  itself was causing the stall.
- R and browser ports carry the rank-one handover at 80 and the
  inverse's safeguards (#153): the node-aware scale, the top-two gate,
  the adaptive damping and the pair closed form, each marked "matching
  python". A test reads the handover threshold out of all three files
  and asserts they agree, and that the port files carry the safeguards.
- `hermite_nodes` builds the product rule one dimension at a time and
  prunes as it grows (#155): a partial product that cannot reach the
  threshold whatever the remaining factors contribute is dropped then,
  so the k-fold tensor is never materialised. Q=41 at rank 5 was 116M
  nodes and ~9 GiB before pruning; it is now 0.2 s and 1.06M nodes, and
  the kept set, its order and its weights are exactly the tensor's
  pruned once (tested at ranks 2-4). The factor_ghk experiment's fixed
  Gauss-Hermite orders are now chosen by rank to keep the pruned tensor
  under ~3e5 nodes.
- The `cov=` degeneration warning names a recipe that runs (#158): it
  recommended `winning.methods.qmc_ghk` (not an attribute) with
  `V=chol(cov)` and no `D` (TypeError). It now says the forward normal
  race and `abilities_from_race` route the case automatically, which
  calls cannot (slopes, ordered prefixes, a temperature, a non-normal
  base), and gives `get_method('qmc_ghk')(-mu, cholesky(cov), zeros(n))`
  for win probabilities alone; a test executes the recipe out of the
  warning text.
- The `winning.thurstone` tombstone and the `winning.research`
  deprecation say that `calibrate_abilities` is the NORMAL race by
  default, name `base=` for the other built-in races, and say that a
  custom research `Density` has no front-door equivalent and calibrates
  a different model (#126). The dangling changelog bullet left by
  #150's rebase is folded (#127).

- `abilities_from_race` converges on small-scale fields, and the normal
  pair is now closed form. Two names with near-identical high loadings
  (b = 0.99, `D = 1 - b^2`, one contrast with sd 0.199) came back with
  gap 1.2755 for an exact 0.1679 and a forward map of [1, 0] after 60
  non-converging sweeps; b = 0.80 and 0.95 were exact. Measured, the
  same divergence appeared at n = 2 and n = 3 with `D` = 0.005 / 0.001
  and no loadings at all, while n >= 4 held -- so it was scale, not the
  pair: the warm start `-(log p - mean)/2` and the step cap of 2 were
  written in unit-variance units, and on a field with sd 0.1-0.2 that
  start is many sd off, the forward saturates, and a capped step is
  10-20 sd. Both now scale with the field's contrast sd
  (`sqrt(median(D) + mean ||V_i - mean||^2)`): every failing case
  converges in 12-21 sweeps, and fields near unit scale are untouched
  (the pinned sweep counts did not move). Separately, the normal pair
  with no temperature takes the inverse closed form, mirroring the
  forward one from #83: `mu1 - mu0 = sd_d Phi^-1(p0)`, exact, zero
  sweeps. Handed over by a client whose two-name factor race hit it;
  #149's effective-pair case was already fixed by #150.
- `race_probabilities(cov=)` is now correct where it was warned. When the
  grammar fit is degraded -- either failure class: it reproduces `cov`
  badly (the residual warnings), or it reproduces `cov` by degenerating
  to full rank with `D` on its floor (the #118 case, which the residual
  checks cannot see) -- the forward normal race with no slopes is routed
  to scrambled-Sobol GHK (`winning.methods.qmc_ghk`, 1024 nodes, fixed
  seed) instead of the fitted lattice. Measured against 4M-path Monte
  Carlo on dense correlations: 4.7e-4 at n=16 and 5.0e-4 at n=30 where
  the fitted lattice was 8.9e-3 and 6.5e-3, in a tenth of the time,
  deterministic, and smooth in its inputs (a common shift moves it by
  3e-17). No amount of extra fitting closed that gap -- more factors send
  `D` to the floor and the quadrature error returns; a fractional `D`
  floor bottoms out at ~2e-3. A healthy fit (exact rank 3 at n=40) is
  untouched and still equals the V=/D= lattice answer. Calls that need
  the factor form -- `return_slopes=True`, a non-normal base, a
  temperature, `abilities_from_race`, `ordered_probabilities` -- keep the
  fit with its warnings; `abilities_from_race(cov=)` used to call
  `fit_covariance` directly and warned on nothing, and now warns like the
  rest. The #118 pins flip from strict xfail to passing at GHK's
  accuracy; the mechanism test stays, so the routing stays necessary.

- The shape sweep now covers `n == 2` as well as `n == 5`. Ten factor
  verbs that accept a pair get the same three contract checks, which
  matters because the pair is where the arguments are most confusable: at
  rank one `V` is `(2, 1)` and `D`, `mu` and the belief variance are all
  `(2,)`. When the two-runner closed form landed, its spellings were
  checked BY HAND, which is what this file exists to replace.

  What the sweep actually guards is narrower than it first appears, and
  worth stating: sabotaging the closed form to read `V` with
  `np.atleast_2d` -- the original #66 bug, planted in the new code --
  does NOT fail the sweep, because `_setup` normalises `V` upstream and
  the call is a no-op on an already-`(2, rank)` array. The real risk is
  an `n == 2` fast path added ABOVE `_setup`, bypassing the contract to
  skip its cost; sabotaging THAT fails three checks at once.

  `removal_shares` is deliberately absent from the pair set: removing one
  of two runners leaves one who wins with probability 1, so the result is
  the constant permutation matrix and the loadings cannot enter it. The
  loadings-move-the-answer guard found that rather than it being assumed.
- Regression test for the `ordered_probabilities` points floor reported
  in #66: a negative-correlation block (regular simplex, rank k-1) at
  k=3 prefixes succeeds at `points=501` and raises below it for every
  k = 2..5. The test also pins WHY lowering `points` did not help: a
  request below `need = ceil(span / (sd_min/8)) + 1` is silently
  promoted to `need` (184/216/258/320 for k = 2..5), so 65 and 257
  points give bit-identical results at k >= 4. `need` was calibrated
  for the win race's spectral lattice; the 3-prefix kernel's inner
  cumsum is first-order and 8 points per sd leaves 2-5e-3 of mass
  against a 1e-3 tolerance. No code change; the test names the fix.
- A `D` entry of exactly zero reached the lattice and died as
  `OverflowError: cannot convert float infinity to integer` in
  `forward_grid`'s grid sizing, which divides by the smallest sd. A zero
  variance is legal as a belief (`as_variance`: a perfectly known
  quantity) but not as performance noise on a lattice, so `as_idio` gains
  `positive=True`, the lattice kernels (`_setup`, `win_probabilities_
  factor`, `jacobian_vector_product`, `abilities_from_probabilities_
  factor`) use it, and the error now says what the zero is and what to
  do.
- `cov=` warns on the case its residual checks cannot see. Those checks
  judge how well `V V' + D` reproduces `cov`, and they do fire on a dense
  correlation the grammar fits badly (dense n=16: projected residual
  8.3e-2). What they miss is the opposite failure: the fit reproduces
  `cov` to ~1e-6 by going to full rank with `D` on its floor, and the
  conditional race is then a near-step the factor nodes cannot resolve
  -- an exactly 3-factor correlation at n=8 prices 6.6e-3 off its own
  exact V/D answer this way (#118). The new warning keys on the fit's
  shape (full rank, or the floor bound) and names the alternative. Pushing the fit further does not help -- more factors
  drive `D` to the floor and the quadrature error returns; a fractional
  `D` floor bottoms out at ~2e-3. `winning.methods.qmc_ghk` on the same
  inputs is 4.7e-4 / 5.0e-4 at 1024 nodes in 24 / 67 ms, deterministic
  and smooth in its inputs (a common shift moves it 3e-17), against the
  fitted lattice's 8.9e-3 / 6.5e-3 in 219 / 495 ms; the warning names
  it. Routing `cov=` to it on degeneration is the natural next step and
  is not done here. An exactly low-rank `cov` at n >= 30 fits at its
  true rank with `D` healthy and does not warn.
- The rank-1 node rule hands over from Gauss-Hermite to the midpoint-
  quantile grid at Q > 80 (sharpness ~10) instead of Q > 201 (sharpness
  ~25). Swept on an 8-runner rank-1 field against 3M-path truth (se
  ~3e-4): GH at its scaled order was 7.3e-4 at sharpness 6.7 and 8.3e-4
  at 10.5, then 2.8e-3 at 14.9 (Q = 120) and 4.0e-3 at 21.1 (Q = 169)
  -- erratic past Q ~ 100 rather than slowly worsening (Q = 201 gives
  4e-5 at 14.9 and 2.4e-3 at 21.1) -- while the midpoint grid at the
  same Q sat at the truth floor (3.3-3.5e-4) throughout, and is also at
  least as good as GH below the threshold (6.1e-4 vs 9.0e-4 at 6.7). So
  the default rule was ten times LESS accurate at sharpness 21 than at
  47, because only the sharper field had escalated. Found while
  prototyping GHK-style importance sampling in factor space, which at
  rank one does not beat the grid: a single truncation removes little,
  and per-winner draws multiply the lattice passes by n.
  `tests/test_rank1_node_handover.py` pins the former gap at the floor
  and GH's regime below it.

- `abilities_from_race` now converges when two runners hold nearly all
  the mass, at any field size. The solver already damped the N = 2 case
  (alpha 0.7) because the K_2 Jacobi update has eigenvalue -1 and
  two-cycles -- but keyed on N == 2 literally, so an EFFECTIVE pair at
  any N got alpha = 1 and two-cycled the same way: with two dominant
  runners and the rest at 1e-4 the residual after 60 sweeps was 5.8e-2
  at N = 3, 7.5e-3 at N = 10 and 1.1e-2 at N = 30, 500 sweeps was worse
  (oscillation), and under the skew-normal base a 3-player field with
  one missing price came back with the two favourites SWAPPED while
  only warning. Three substantive runners always converged. The damping
  is now keyed on the target's top-two share (> 0.8): the failing cases
  converge in 19-20 sweeps to ~4e-9, and every field below the
  threshold takes exactly the sweeps it took before -- "0.7 always"
  would have tripled the sweeps on a 150-runner field. Measured before
  choosing: four damping rules on the failing, degrading, ordinary and
  large fields. `tests/test_inverse_effective_pair.py` pins the fixed
  cases, the favourites' order, the skew round-trip, the untouched
  sweep counts below the threshold, and that three or more contenders
  still converge. Found migrating a client whose late-contest fields are
  exactly this regime.

- `winning.thurstone` now fails honestly: importing it raises an
  `ImportError` that names `winning.research` (where the code went),
  `calibrate_abilities` (what to prefer, and why) and the external
  `thurstone` package (the usual route in), instead of a bare
  `No module named 'winning.thurstone'`. It was a deprecation alias for
  `winning.research`, itself the retired research engine, so an import
  of `thurstone` crossed two deprecation layers to reach code that is
  ~38x slower than `calibrate_abilities` on the inverse problem
  (1.01 s vs 0.026 s at n=40) and round-trips to 3.8e-5 against
  1.3e-9 -- the allocation session's measurement on its inputs, not
  reproduced in this repo -- and has no Rust dispatch. The external `thurstone` shim package
  imports this alias and will now fail; that is the point. Nothing
  inside `winning` imported it. `winning.research.AbilityCalibrator`
  stays but now warns on construction, naming the front door and the
  measured gap, so nobody lands on it by accident.
- Pinned: `race_probabilities(cov=C)` does not reproduce an exactly
  structured C at small n. An exact r-factor correlation has an exact
  V/D, yet `cov=` is 5.3e-3 / 6.6e-3 / 8.4e-3 off the V/D answer for
  r = 1 / 3 / 5 at n = 8, invariant to `points`. The mechanism is not a
  one-factor collapse: `fit_covariance` stacks k=3 factors + block
  loadings + m=5 eigendirections + floored D, validated at large n; at
  n = 8 the stages sum to n and it degenerates into a FULL-rank fit with
  D on its 1e-6 floor. The residual is then ~1e-6, so no warning fires
  -- they judge fit quality -- but with D ~ 0 the factor-node quadrature
  cannot resolve the near-step conditional race. `tests/
  test_cov_exact_structure.py` carries the defect as a strict xfail and
  pins the mechanism (full rank, floor bound, residual small) so the fix
  goes to the fit's rank selection, not to the race. Reported by the
  allocation session against a 3M-path simulation; no code change here.
- The compiled kernels now reach the ratings hot path. `rust_active()`
  returned True while `update_winner_full` ran pure numpy for 97% of its
  time: the two `factor.core` kernels that ARE that 97%
  (`win_probabilities_factor`, 24-31%; `jacobian_vector_product`,
  68-72%) had no dispatch, and `core` was not in
  `rustconfig._rust_modules()`, the hand-kept list the one switch
  toggles. Both kernels now dispatch to fastrace, which matches numpy
  to ~5e-17 on both JVP forms. Measured, same inputs, switch off vs on:
  `update_winner_full` 34.1 -> 14.4 ms at K=8 (2.4x) and 197.8 -> 72.2
  ms at K=20 (2.7x), agreement 1e-15.

  Dispatch requires two or more factor nodes. At a single node the
  compiled JVP is SLOWER (0.59 vs 0.42 ms at K=8, a ~0.5 ms fixed cost)
  and the forward is a wash once the argument copies are counted;
  `nway.update_winner_correlated` calls both 119 times with one node
  each and ran 25% slower with rust on before the guard. With it, that
  path is bit-for-bit unchanged (1.00x, max diff 0). Rust wins from two
  nodes (1.2x) to fifty (3.2x). Deletions, per-node windows and the
  unnormalized JVP have no compiled form and fall through to numpy.

  `methods.native` and `alternatives.reprs` imported fastrace directly
  and tested `is not None`, so `use_rust(False)` and `WINNING_PURE` never
  reached them; both now carry the standard flag and are registered.
  `tests/test_rust_dispatch_core.py` pins rust == numpy for both core
  kernels, that one node stays on numpy, that the switch reaches every
  registered module, and -- the guard that would have caught all three
  -- that every module importing fastrace is in `_rust_modules()`.
  The structural speedup for correlated updates, one batched kernel call
  instead of 119 per-node calls, is nway's algorithm and is not done here.

- `race_probabilities` now takes the closed form for a two-runner normal
  race instead of building the lattice. A pair is a single Gaussian
  contrast, so with `Sigma = V V' + diag(D)` the answer is
  `p0 = Phi((mu1 - mu0)/sd)`, `sd^2 = S00 + S11 - 2 S01`. The identity was
  always exact -- the engine agreed with it to 2.6e-12 -- but nothing
  dispatched to it, so a pair paid 7.0 ms against 1.1 us for the `ndtr`
  call, about 6,000x, and most of that was the grid-window bisection
  running in Python before any compiled kernel. The inverse was already
  asymmetric with this: `core.py` shortcuts `N == 2`.

  Both tails are computed directly, `ndtr(u)` and `ndtr(-u)`, rather than
  as `1 - ndtr(u)`: the subtraction rounds the loser to exactly zero at a
  9 sd contrast where the true value is 1.1e-19, and the pair then depends
  on which runner is listed first. That defect was found by review of the
  first cut while all 775 verifier checks passed, and it is what the
  extreme-tail test pins.

  Measured over 2000 random pairs at rank 1-4: max deviation from the
  analytic value 2.2e-16, permutation equivariance exact, normalisation
  exact, own-slopes against finite differences 1.3e-11. Guarded to
  `n == 2` and `base == "normal"`, after the structure and temperature
  dispatches, so every other race is unchanged.
- The loading-shape contract is now ONE function, `winning.shapes.as_loadings`,
  and every public verb in the package goes through it. It was previously
  re-implemented at twenty-odd call sites in three incompatible ways:
  `np.atleast_2d` alone (silently misread a length-n vector as one
  contestant with n factors -- #66), `np.atleast_2d` plus a hand-rolled
  transpose (seven sites in `winning.ratings`, correct but unvalidated),
  and an explicit row-count check (`winning.probit`, which REJECTED the
  spelling the rest accepted). Measured before the change, on a field of
  5 with non-constant rank-one loadings: `winning.factor` panicked out of
  ndarray or silently priced the independent race; `fastmvn`,
  `likelihood` (2), `methods` (12) and `probit` raised useless errors
  ("not enough values to unpack", "tuple index out of range", "setting an
  array element with a sequence") several frames below the call. All of
  them now accept a scalar, an `(n,)` vector, an `(n, rank)` matrix and a
  `(rank, n)` matrix as the same race, and raise one `ValueError` naming
  `(n, rank)` for anything else. `as_idio` does the same for `D`.
  `winning.methods.registry.register` enforces it for all twelve
  integration methods at once, since they share one signature.
- `as_loadings` returns a C-contiguous array for every spelling. The bare
  transpose view handed BLAS an F-ordered matrix, and the `(rank, n)`
  spelling then answered the `(n, rank)` one to 1 ULP rather than exactly.
- `winning.factor.core.win_probabilities_factor` and
  `winning.factor.topk`'s five correlated entry points did not normalise
  loadings at all; `topk` additionally refused a `(rank, n)` matrix as
  "factor rank > 2". Found by the sweep below, not by a user.
- `tests/test_shape_contract.py`: the harness that would have caught #66.
  It DISCOVERS every public function taking a `V` and fails if one is
  neither driven nor exempted with a stated reason, so a new entry point
  cannot join the package without joining the sweep. For each of the 46
  it drives, it checks that every spelling of the same loadings gives the
  same answer, that a mis-shape raises the one contract error, and -- the
  guard the old suite lacked -- that the loadings move the answer at all
  before any equality is believed. A static check keeps `np.atleast_2d`
  off loadings package-wide. With the #66 bug reinstated, 231 of its 288
  checks fail; the suite as it stood passed 462 of 462 with that bug
  present.
- `python/fastmvn` vendors `winning/fastmvn.py` byte-for-byte, and that
  file now says `from .shapes import as_idio, as_loadings` -- which
  resolves to `winning.shapes` in one tree and `fastmvn.shapes` in the
  other, so the vendored copy stays identical. `winning/shapes.py` is
  vendored alongside it and a second sync test pins the two against each
  other, so the shape contract cannot drift between the packages.
- Belief variances are validated, which closes a second brittleness in
  the same signatures. `v` (belief variance) and `V` (loadings) differ
  by case alone in five public verbs, and at rank one they have the SAME
  shape, so exchanging them was silent: measured at 1.09 on the
  posterior mean in `update_winner_correlated`, 0.71 in
  `update_order_correlated`, 0.053 in `predictive_win_probabilities`,
  and a `sqrt` of a negative -- NaN, with a RuntimeWarning and nothing
  else -- in `simulate.correlated_draws`. Exchanging `m` and `v` was
  silent too, and nothing in the package rejected a negative variance
  anywhere. `winning.shapes.as_variance` now requires finite entries of
  the right length that are non-negative to a relative 1e-12; every
  public verb taking a belief variance uses it, and `as_idio` shares the
  check. The discriminator is free: loadings are gauge-fixed to mean
  zero, so a non-trivial loading vector always carries a negative entry
  and a variance never can. All eleven measured swap and
  negative-variance cases now raise a `ValueError` naming the likely
  cause.
- That check is a TOLERANCE, not `>= 0`. A variance that is negative
  only by round-off IS zero, and a strict test would have turned a
  1e-18 eigenvalue residue out of `fit_covariance` into an exception in
  a caller that was doing nothing wrong. Entries within 1e-12 of zero
  (relative to the largest entry) are clipped to zero; anything below
  that raises. Loading entries are O(0.1-1), so the swap is still
  caught with twelve orders of margin.
- The sweep skips a verb whose optional backend is absent, visibly and by
  name, rather than failing or quietly vanishing: CI installs only
  `.[test]` (pytest, pandas, matplotlib), so `cdf_gradient_shares` has no
  jax there. `driver(..., requires="jax")` turns that into five named
  SKIPs whose reason says the contract is unverified in that environment,
  not waived.
- The sweep's discovery guard now decides "optional backend absent" from
  the CAUSE, not a list of module names. The first version allowlisted two
  paths that did not exist, so `winning.bench.season_ranked` needing
  `trueskill` failed CI on five platforms while passing locally, where
  trueskill happens to be installed. `winning` itself needs only numpy and
  scipy, so a `No module named X` where X is neither a hard dependency nor
  a `winning.*` module is an optional backend: recorded, warned about by
  name, and not fatal. Any other import failure still fails, because a
  module that stops importing takes its verbs out of the sweep silently.

- Factor loadings given as a bare length-n vector were read by
  `np.atleast_2d` as `(1, n)` -- one contestant carrying n factors --
  rather than as n rank-one loadings. Nothing downstream caught the
  difference: the gauge-fix subtracted the single row from itself, so
  the loadings became zero and the rank was read as n. With `fastrace`
  the compiled kernel then indexed n rows that were not there and
  panicked out of ndarray; a panic is not an `Exception`, so a sweep
  wrapped in `try/except Exception` aborted instead of skipping the
  race. Without `fastrace` there was no symptom at all: the call
  returned the INDEPENDENT race, to 4e-15, discarding the correlation
  it was given. `winning.factor.core.as_loadings` now normalises
  loadings to `(n, rank)` at the Python boundary -- a scalar is a
  common column, a length-n vector is rank one, an `(rank, n)` matrix
  is transposed, and anything else raises a `ValueError` naming the
  expected shape -- and `as_idio` does the same for `D`. Both run in
  `_setup`, so `race_probabilities`, `abilities_from_race`,
  `ordered_probabilities`, `polish_race`, the tempered paths,
  `jacobian_vector_product` and
  `abilities_from_probabilities_factor` inherit one contract and the
  compiled side is no longer reachable with a mis-shaped array.
  Reported in #66.
- The tests could not have found the above. Every one of them spells
  loadings `(n, 1)` or `(n, r)`, so no equivalent spelling was ever
  compared against another; and the shapes that do appear are usually
  CONSTANT columns, which the gauge-fix sends to zero, so a factor race
  that had silently become the independent race looked right.
  `tests/test_loading_shapes.py` pins the representation invariance
  with non-constant loadings, on both the compiled and the numpy path,
  and asserts up front that the loadings move the race at all.
- `ordered_probabilities` took neither `structure=` nor `cov=` while
  `race_probabilities` and `abilities_from_race` took both, so a
  covariance described declaratively for the inverse had to be
  re-expressed as `V=`/`D=` for the forward ordered-prefix call. It now
  accepts both, sharing the forward call's fit-and-warn path.
  `structure=Blocks/Nested/Tree` raises `NotImplementedError` naming the
  grammar: those are win-race recursions with no ordered-prefix pass,
  and pricing them through a factor fit would answer a different
  question than the argument asks. Also from #66.
- `structures.Factor` now documents that its keyword names are `V` and
  `D`; `Factor(loadings=..., idio=...)` is the natural guess and raises
  `TypeError`. Also from #66.

- The verifier's documented-approximation envelope for
  `update_ranking` was passing on a seed count. At the shipped 25 seeds
  the failure base reads robust sd 1.55 and coverage 0.799, inside both
  bounds; at 100 seeds it reads 1.6058 and 0.7596, outside both, so a
  better-powered run of unchanged code would have failed. The envelope
  branch also returned before P6's power test, and that test measures
  against the 0.35 threshold rather than the envelope edge seven times
  closer, so the cell could report the cost as documented with no power
  to say otherwise. And the envelope's basis table lists five bases, none
  of which reaches it; the only cell that does is the failure base, which
  has no row there. The failure base now has its own envelope set four
  standard errors clear of the 100-seed measurement, the power test runs
  against the bound in force, an envelope verdict that cannot be resolved
  reports UNDERPOWERED, and every envelope verdict carries its margin.
- The verifier's P8 referee gates on `dm > mark + 4 se`, so what it
  enforces is the mark plus the referee's own Monte Carlo noise, and
  that allowance is budget-dependent while the report printed the
  nominal mark at every profile. Measured across six bases, the enforced
  threshold was 0.0182 at the fast draw count, 0.0116 at full and 0.0071
  at exhaustive, against a documented 0.005: the mark was the smaller
  term of its own threshold everywhere, and a reader of `marks.py` was
  wrong by 3.6x at the profile that gates CI. The report also paired the
  statistic `max(dm, dv)` with `dm`'s tolerance. No mark moves: `dm` and
  `dv` are now separate results, each statistic against its own bound;
  the reported tolerance is the enforced one, with the mark and the
  noise allowance in the detail line; and the full profile draws
  1,000,000 rather than 400,000, where the allowance falls to 0.0044 and
  the mark binds. Adjudication in
  `research/adjudications/ratings_verify.md`.
- `race_probabilities(..., temperature=tau)` convolved each base with
  the tau-scaled min-Gumbel kernel on the base's own asymmetric grid and
  took numpy's central slice, which aligns a kernel's middle sample with
  zero lag. The grid runs from -12 sd - 30 tau to 12 sd + 8 tau, so its
  midpoint is -11 tau and the convolved base came out shifted by that
  much: its mean read 8.16 where the exact value is -0.577. A common
  shift cancels in a race, which is why win probabilities stayed nearly
  right, but the shifted density is then truncated against a grid that
  no longer reaches it, and that does not cancel. The kernel now has its
  own zero-centred grid and the full convolution is sliced at the lag
  that matches. Against a 600,000-draw reference the worst error on the
  reported grid falls from 6.7e-2 to 5.9e-5, and every cell at base sd
  0.5 or below improves by between 26x and 1146x; unit scale was already
  at Monte Carlo noise and is unchanged. A base too narrow to resolve on
  the tempered grid now raises instead of returning NaN, naming
  `softmax_probabilities` as the closed form for that limit. Reported by
  the bandits session.
- `winning.probit` chose its own quadrature nodes and evaluated through
  `winning.factor.core` directly, so its three entry points missed both
  of the race layer's escalations and its window. A fixed Gauss-Hermite
  rule has no sharpness branch: at K = 8 with loadings 1.5 at rank 2
  `shares` carried total variation 1.2e-3 where the adaptive rule
  carries 2.8e-6. It has no node budget either, so the pruned tensor
  reached 24 s per forward pass at rank 6 against 55 ms capped. And the
  core lattice spans the abilities rather than the winner bulk, which
  cost 5x at rank 3 for the same answer. `shares`,
  `utilities_from_shares` and `removal_shares` now route through
  `race_probabilities` and `abilities_from_race`. Two tests asserted
  bit-exact agreement with a hand-built node set, which pinned the node
  rule rather than the reflection claim; they compare against the race
  entry point at two ulp, and the escalation and the cap have
  regression tests.
- `winning.ratings.tuning`: `select` returns a swept parameter's argmin
  together with whether the sweep did anything, separating INERT (the
  grid does not move the metric, so the choice is a tie-break and must
  not be reported as tuned), AT GRID EDGE, and edge-but-SATURATED (the
  curve has converged, benign). `select_grid` profiles each axis of a
  product grid separately and `require_live` raises where a fairness
  claim depends on the tuning being real. `sweep_offset_ridge` and
  `tune_block_rho` now report `inert` from it.
- The chess measurements are corrected. Glicko-2's `tau` was swept and
  cited as evidence of symmetric tuning, but it is inert over one month
  of games, and the parameters that do move its loss were never swept.
  With both sides tuned the factor form still beats Glicko-2 per time
  control on all three splits (0.008 to 0.012 nats, intervals excluding
  zero), the estimator is worth -0.0080 rather than -0.0199, the factor
  structure is unchanged at -0.0033, and stratification's value to
  Glicko-2 flips from +0.0074 to -0.0011, so it helps neither side. The
  module docstring, README and ratings page are corrected;
  `papers/chess_ratings` is marked under correction pending a rewrite.
- `julia/MvNormalCDFFast` is now `julia/FactorMvNormalCDF` (new UUID),
  with MvNormalCDF.jl as a hard dependency: every case outside the
  exact factor path (rank > 2, sharpness > 3, or a covariance that is
  not factor-plus-diagonal) is delegated to `MvNormalCDF.mvnormcdf`
  with `m` and `rng` forwarded, so every call is answered. The package
  exports its own names only; `mvnormcdf_factor` carries MvNormalCDF's
  signature. The name follows the General registry review of the first
  submission (#167315) and the arrangement agreed with the MvNormalCDF
  maintainer (MvNormalCDF.jl#20): companion package, own exports,
  delegation on refusal.
- `julia/winning` gains a test suite: `Pkg.test` runs the parity
  scenarios against `parity/vectors.json` plus intrinsic invariants,
  through `test/parity.jl`, which `parity/check.jl` now also calls. The
  Julia CI matrix had failed on `winning` since 2026-09-08 for want of a
  `test/runtests.jl`. A TagBot workflow with one `subdir` step per Julia
  package tags registered versions as `<Package>-v<version>`; the
  README lists the two packages now in General and the third pending.
- Block correlation on Formula 1, resolved (bandits exp34b-h): the term
  is sound (correctly specified on synthetic data it beats independence
  on ability recovery, winner and joint log-loss), the teammate
  correlation is real at matched noise (+29.2 nats), and the held-out
  loss comes from a rho that moves between seasons (same-team 1-2 rate
  0.632 in 2015, 0.045 in 2021), with the damage on the fit channel.
  Docs rewritten accordingly. New caution wherever rho is documented:
  under an order likelihood rho and beta2 trade off, because a shared
  component changes the ratio of within- to between-group difference
  scale whichever way it is normalised (an equal-loading global factor
  cancels entirely: independence at idiosyncratic 0.6 and a global
  factor at 0.6 return the same evidence to 4e-15), so a rho selected
  at fixed beta2 is a blended estimate. `tune_block_rho` gains
  `beta2_grid` for a joint sweep, returning the evidence matrix and the
  argmax pair; the single-axis default is unchanged.
- `winning.ratings.orders`: `order_from_positions`, `order_from_performance`,
  `order_from_times` and `positions_from_order` name the conversion into
  the best-first `order` every ranked update takes. A rank array
  (position of entrant i) is the inverse permutation, passes every
  runtime check, coincides with the order at K = 2 and is silently wrong
  at K >= 3, where it produces a plausible walk that learns much less
  (reported by the bandits session, hit twice). The ranked-update
  docstrings now say so and point at the module's self-test.
- Block-correlation docs (tracker docstring, README, ratings page) now
  record the measured Formula 1 verdict on the current engine in place
  of the provisional numbers: fitted and priced under one model, the
  blocked arm's held-out winner log-loss is worse by +0.0427 [+0.0089,
  +0.0769] against a 0.005 bound and its joint advantage -0.0224 spans
  zero (bandits exp34 rerun, main 62f80c0). The engine repairs moved the
  gap by about a fifth and left the independent arm bit-identical. The
  feature ships as a modelling option, not a measured improvement.
- `return_se` docstrings caution that the Laplace standard errors are
  for inference, not for tempering predictions: pricing at
  1 + Var(mu) measured worse on Lichess (+0.0015 [+0.0003, +0.0026],
  bandits exp39).
- The mixture engines behind the correlated and full-covariance updates
  recentre and rescale their scrambled-Sobol node cloud (rank >= 3) on
  the factor posterior after one pass at the prior nodes, with the
  importance correction in the weights. Under a diffuse dense belief the
  prior-centred cloud carried 13-35 percent effective weight and the
  order update's variances were 13 percent off at prior sd 10 (verifier
  baseline); recentred they are within a percent at the same node count,
  for about a tenth more work per update.
- The diagonal moment updates (`update_winner`, `update_ranking_exact`,
  the correlated mixture) now difference their curvature at steps
  relative to each coordinate's predictive sd, as the full-covariance
  path already did, so posterior variances are covariant under a
  common rescaling of means, prior sds and noise sds (verifier:
  2.8e-12, was 1.6e-4 at a tenth of unit scale). At unit scale this is
  the historical step; results move at the fourth decimal.
- Verifier marks set from the baseline run for the factor fitter's
  calibration and recovery checks.
- `Qf` was silently ignored by the correlated updates at factor rank
  >= 3 (`_factor_nodes` hard-coded 1024 Sobol nodes there), so it did
  nothing in exactly the regime a user would reach for it (found by the
  bandits session: Qf 2..7 bit-identical at r = 10). The node count at
  rank >= 3 is now `nodes_log2` (default 10, the historical count) on
  `update_winner_correlated`, `update_order_correlated`, `update_race`,
  `ranking_loglik_and_score`, `predictive_win_probabilities` and
  `AbilityTracker`; docstrings say which parameter applies at which
  rank, and the tracker's records the measured cost ceiling of block
  correlation at double-digit group counts (15-29 s per update for a
  20-entrant field with ten pairs).
- Factor ratings (`winning.ratings.factor_ratings`): an entity's
  ability as a vector over observed conditions, MAP through the exact
  ranking likelihood. `fit_factor_ratings(events, n_entities, n_cov,
  ridge=...)` takes `(subset, order, x)` events (full, partial or
  winner-only orders; contest-level or per-entrant covariates) and a
  ridge that is scalar, per-covariate or per-coefficient -- the
  per-covariate form ("levels free, offsets shrunk") is the measured
  mechanism, and a shared penalty is recorded as a confound.
  `fit_design_ratings(events, n_feat, ...)` is the general form over
  `(Z, order)` design rows, dense or sparse, with per-event recency
  `weights=` and `base=`. Likelihoods run batched by field size on the
  engine's lattice pass (closed form at K = 2 under the normal base).
  Also `factor_loglik` / `design_loglik` for validation scoring,
  `predict_factor`, `factor_design` for mixing entity blocks with
  shared columns, `sweep_offset_ridge` (tunes the offset penalty on a
  validation slice and flags the scalar limit) and
  `covariate_contrast_report` (the exogeneity check: observed spread
  of per-entity covariate shares against the no-choice null).
- Block correlation in `AbilityTracker`: `rho=` and per-contest
  `groups` give same-group entrants a shared performance component,
  variance-preserving (`block_loadings`), on every observer -- prices
  inverted under the blocked model, scores through the full-covariance
  conjugate node, orders and winners through the correlated moment
  updates -- and `predict(..., groups=)` prices the same model. The
  tracker now accumulates `evidence`, the sum of log P(observation)
  over everything it consumed (including the independent order path,
  which did not return it before); `tune_block_rho` selects `rho` by
  that marginal likelihood. `walk_forward` passes `groups` through and
  returns the evidence.
- `order_loglik`'s docstring said min-wins; the function is max-wins
  like the rest of the module, and now says so.
- `winning.ratings.verify`: the ratings layer's own verification suite,
  deterministic under a root seed, with smoke / fast / full / exhaustive
  profiles (`python -m winning.ratings.verify --profile full --workers 4
  --out reports/`). Exact identities every Bayesian moment update must
  satisfy (the martingale of the posterior mean, the law of total
  variance with and without the curvature clamp, normalisation),
  enumerated over every outcome and weighted by the engine's own
  probabilities; reductions between code paths, closed forms, coarsening
  of partial orders, gauge / permutation / scale / team invariances,
  predict-versus-evidence; simulation-based calibration of the filters
  on pairwise contrasts; Monte Carlo referees on fixed and seed-drawn
  configurations; and the bandits property audit (P1-P8) ported with
  fixed seeds (its legacy world reproduces the historical digits). Every
  tolerance lives in `marks.py` with provenance; verdicts distinguish
  UNDERPOWERED and documented EXPECTED_APPROX from ok; the fast profile
  gates CI and the full profile runs nightly (`ratings-verify.yml`).
  Adjudicated runs are recorded in `research/adjudications/ratings_verify.md`.
- `winning.ratings.simulate`: one home for synthetic worlds and base
  noise; every base factory carries an exact `.sample`.
- Laplace standard errors for the MAP factor ratings:
  `fit_factor_ratings(..., return_se=True)`, `fit_design_ratings(...,
  return_se=True)`, `factor_se`, `design_se`, from the Hessian of the
  penalised objective (analytic for two-player normal, central
  differences of the analytic gradient elsewhere); calibrated on the
  ridge prior (verifier `factor.se_calibration`).
- `python -m winning` (and the `winning` console script setup.py has
  declared since the start) now exists: it prints the installed version
  and runs `winning.contract.verify()`, exit status 1 on failure. The
  install smoke test exercises it as a subprocess.

- Fixed `winning.probit.fit_factor_model`, and so `shares(..., Sigma=,
  k=)` and `utilities_from_shares(..., Sigma=, k=)`: the contrast
  heuristic applied principal-factor analysis to P Sigma P although the
  idiosyncratic part in contrast space, P diag(D) P, is not diagonal,
  so an independent race (Sigma = I, k = 1) came back with an invented
  factor and shares off by 0.03-0.05. The wrapper now uses the
  projected fit (`factor_model_projected`), which reproduces the
  contrast covariance exactly; the issue's example agrees with
  independent quadrature to 3e-10. Found independently while
  evaluating Bernd Johannes Wuebben's gaussian-correlated-choice (#27).
- Ordered finishing prefixes: `ordered_probabilities(mu, k, ...)` prices
  every ordered k-prefix (exacta/trifecta-style permutations) from one
  shared field pass, with a Rust kernel (`ordered_prefixes`);
  `plackett_luce_prefix_logprob` and `plackett_luce_order_logprob` give
  the stagewise Plackett--Luce likelihood. Lives in
  `winning.factor.permutations`.
- Terminology, with deprecated aliases so nothing breaks: the
  ordered-prefix module is `winning.factor.permutations` (was
  `exotics`); `harville_*` are now `plackett_luce_*` (Harville 1973 is
  the Plackett--Luce model for ordered finishing); and
  `plackett_luce_topk_probabilities` replaces `place_probabilities`
  (win/place/show is US racing jargon that does not travel). The old
  names keep working with a deprecation intent.
- Rust parity and tooling: `test_rust_parity.py` now verifies the whole
  39-scenario parity contract instead of ~7 hand-written cases (top-k,
  loc_scale, win/second and the inversions were never checked against
  Rust); all match numpy to tolerance. `winning.use_rust()` now toggles
  all six compiled modules (it had omitted `topk` and `permutations`).
  `fastrace` bumped to 0.2.0 for the top-k and ordered-prefix kernels.

- Top-k calibration: `abilities_from_topk` inverts a top-k
  membership curve (any depth, logit residuals against the saturated
  favorites, factor rank <= 2); exact-rank targets are refused as
  standalone inputs (two-branched) with `abilities_from_rank_marginal`
  as the eyes-open branch-picking alternative.
- Two-parameter calibration: `loc_scale_from_topk_pair` and the
  market-facing `loc_scale_from_win_and_second` jointly identify per
  runner (location, scale) from two membership curves on the exact
  stacked (dq/dmu, dq/dsigma) Jacobians — square on the double gauge
  quotient (translation, joint rescaling), optional log-sigma ridge
  (`ridge=` multiplies the squared penalty) and warm start (`mu0=`).
- JS and R ports of the full top-k module (forward, both Jacobians,
  rank marginals, all three inversions), parity-locked: 15 new embedded
  scenarios match the python reference at ~1e-15 in both languages.
- `winning.factor.topk` now honors `WINNING_PURE` like races/blocks.
- fastrace kernels for the inversion hot passes: `top_k_slopes`,
  `top_k_jacobians` and `top_k_window` (the python bisection was ~2.6 ms
  of a ~5 ms small-field forward), with the rayon fan-out gated on a
  work estimate so small fields run serial. Measured at n = 9:
  loc_scale_from_win_and_second 48 -> 4.5 ms/race, abilities_from_topk
  13 -> 2.4 ms/race; kernels match numpy at 1e-12 on the shared window.
- loc/scale warm start runs at loose tolerance (the LM loop refines);
  mirrored in the JS and R ports so parity trajectories agree.
- `julia/GMRFExtremes`: the order-statistic layer for Gauss-Markov
  chains and tridiagonal-precision GMRFs -- argmax marginals, max-CDF,
  expected max, first passage, excursion probabilities -- by
  restricted transfer-operator passes (exact where Bolin-Lindgren's R
  `excursions` simulates). Fractional-occupancy boundary cells for
  O(dx^2); refusal contract on wider bandwidth and general sparsity;
  dispatch on GaussianMarkovRandomFields.jl types via extension.
  MC-refereed at 400k paths; reproduces the tridiagonal track's
  boundary-pile-up and discrete-arcsine laws.
- `julia/MvNormalCDFFast`: deterministic MVN rectangle probabilities
  for factor-structured covariance, the MvNormalCDF.jl companion (port
  of `winning.fastmvn`, fixture-pinned). Exact GH at rank <= 2 and
  sharpness <= 3 with a deterministic Laplace-recentered tail path
  (validated to ~1e-31); everything past that is REFUSED and routed to
  the genuine incumbent via a package extension rather than shipped on
  degraded nodes. Agreement with a 200k-point MvNormalCDF run: 8e-8.
- `julia/MultinomialProbit` gained inference and a machine-precision
  score referee: `vcov`/`stderror` in three flavors (observed
  information via central differences of the exact analytic score,
  OPG, sandwich from per-observation scores), a ForwardDiff package
  extension upgrading the Hessian to dual-mode exactness, and -- since
  the likelihood path is now type-generic -- the whole likelihood is
  AD-able by consumers. The analytic score is refereed by ForwardDiff
  duals at 1e-10 on both node branches, superseding step-tuned
  differences.
- `julia/MultinomialProbit`: the first multinomial probit for Julia
  (the ecosystem has logit families, binary and ordered probit, and no
  MNP at all). Two engines, one interface: the exact
  factor-conditional likelihood with analytic score (port of
  `winning.likelihood`/`winning.mnprobit`, pinned to python fixtures at
  1e-9) and common-random-numbers GHK (port of the rust core's
  simulator) for reference and head-to-heads. Dependency-free;
  self-contained BFGS; Halton escalation past sharpness 3 as in
  `r/mlogitfast`.
- Julia joins the parity lock: `julia/winning` (dependency-free but for
  stdlib LinearAlgebra) ports the factor races (forward, slopes,
  inversion, adaptive quadrature) and the complete top-k module; all 24
  in-scope scenarios of `parity/check.jl` match the python reference at
  machine precision. Blocks/nested/tree, polish and the classic lattice
  remain the Julia roadmap.
- fastrace rank-marginal kernels (`rank_marginals`,
  `rank_marginal_jacobian`); `abilities_from_rank_marginal` drops from
  14.5 to 2.7 ms/race at n = 9. The pinning test caught an r = n defect
  in every language: the Jacobian's P(N = n-1) term is identically zero
  but was computed as window-sensitive deconvolution junk; all four
  implementations now use the identity.
- `top_k_jacobians` accepts factor correlation (`V=`, rank <= 2) as an
  exact Gauss-Hermite mixture of independent Jacobians, in python and
  both ports; `loc_scale_from_topk_pair` REFUSES fixed loadings with
  the dimension count (no rescaling gauge means two curves carry
  2n - 2 numbers against 2n - 1 unknowns — a third depth would close
  it as overdetermined least squares).
- `winning.thurstone` renamed `winning.research` (honest labeling of
  research-grade machinery); the old name remained as a
  `DeprecationWarning` alias that also served submodule imports.
  (Superseded: the alias is removed by the entry at the top of this
  section.)

- Dense-covariance front door: `race_probabilities(mu, cov=Sigma)` and
  `winning.factor.core.fit_covariance(Sigma, k, m)` package the paper's
  dense pipeline (certified quotient factor fit, blocks and residual
  promotion on the projected residual, closing `(P∘P) d = diag(P R P)`
  diagonal solve). In-grammar inputs are returned undistorted.
- Grammar-wide inversion: `abilities_from_race` accepts `structure=` and
  `cov=`; blocks/nested/tree invert through the exact forward dispatch
  with a damped, variance-matched-preconditioner fixed point.
- `factor_model_projected` D-step collapsed to its n-dimensional normal
  equations (Gram is exactly `P∘P`): 67 s → 0.27 s at n=300, identical
  minimizer.
- The classic lattice API moved to `winning.classic`; the old top-level
  imports keep working as aliases that raise a `DeprecationWarning`.

## 1.2.0 (2026-08-27)

The structured-covariance engine.

- One race, five covariance grammars: `Independent`, `Factor`, `Blocks`,
  `Nested`, `Tree` dataclasses accepted as `structure=` by the front-door
  verbs; `Tree.from_linkage(Z)` builds the race whose implied correlation
  is exactly the (floored) cophenetic matrix of a hierarchical clustering.
- Block, nested and tree kernels with exact block/nested Jacobians, an
  (approximate-across-clusters) tree Jacobian, and hybrid fixed-point +
  Newton inversion (`abilities_from_block_race`).
- `polish_race`: the nearest race satisfying linear constraints on
  probabilities (concentration caps), with a finite-difference fallback
  when the analytic Jacobian is approximate.
- Winner-bulk lattice window: 3-4x narrower lattices at equal guarantee;
  default `points` lowered to 257. `window="span"` preserves old behavior.
- Sharpness-adaptive factor quadrature: the default Gauss-Hermite order
  now scales with max ||V_i||/sqrt(D_i) (a fixed 15-node rule silently
  lost up to 5% total variation on sharp fields).
- Sharp-field rescue in `core.win_probabilities_factor`: fields whose
  density spikes fall between span-window lattice points retry once
  through the bulk-window front door instead of raising.
- Compiled kernels: `pip install winning[fast]` pulls the `fastrace`
  abi3 wheels (pyo3 over the pure-rust `winning` crate); every python
  path keeps a numpy fallback that remains the spec. `WINNING_PURE=1`
  or `winning.use_rust(False)` forces pure python.
- Parity harness: `parity/vectors.json` embeds inputs and outputs of 22
  scenarios; Python (reference), R, Rust and JavaScript replay them, most
  at machine precision.
- Base-R package (`r/winning`, v0.3.0) and a zero-dependency browser
  port (`docs/js/winning`) mirror the full API.

## 1.1.1

- N=2 inversion closed form; damping 0.7 for general bases at N=2.
