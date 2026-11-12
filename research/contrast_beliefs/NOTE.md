# Beliefs in contrast space: skew factors, EP and log-odds matching

Research note, 2026-11-10. Draft for reading; the scripts and raw results are
in this folder.

## Summary

Race results only inform contrasts between competitors. The exact posterior is
a Gaussian prior times a product of finishing-order likelihoods, each a
function of k − 1 contrasts.

We tested a belief family that keeps that structure cheaply: **a Gaussian times
a few probit factors Φ(a·u + b) in contrast space**. The test was a 4-rider,
weekly-race schedule ("cycling") with an exact grid reference. Findings:

1. The exact posterior's non-Gaussianity is bounded and concentrates into one or
   two directions. With two factors the best family member is within KL
   0.001–0.003 of the exact posterior.
2. Filtering race by race, with a projection after each race, freezes in the
   error from the earliest races. Drift washes it out; without drift, revisiting
   every race (EP) is needed.
3. **How we project matters as much as which family we use.** Projection by
   moments or KL can misprice outsiders by 7–20× (log-odds error 2–3), even when
   the shape fit is good. Projecting by KL plus squared log-odds errors of win
   prices fixes this at little cost in shape.
4. **At n = 12 two or three factors still suffice** (§4.8), but the
   grid-free update breaks there under a vague prior: its importance sampler
   degenerates (§4.9). The family scales; the updating step needs a better
   sampler.

## 1. Where this came from

The nightly ratings check failed on `update_winner_full` / `update_order_full`
at K = 4. With the factor, the dense belief update is a 4-D integral on a fixed
2^10 Sobol cloud. Its variance error is 5–9% median across cloud orientations,
amplified by the prior-to-posterior variance ratio.

That is an accuracy limit of the method, not a regression. It is now documented
as an EXPECTED_APPROX band (PR #1037). It raised the broader question of what
family beliefs should live in and how they should be updated.

## 2. Exact structure

Write abilities s and contrasts u = Q′s, with Q an orthonormal basis of the
sum-zero space. A race's likelihood depends on s only through its runners'
contrasts, so:

- **The posterior lives in contrast space.** After races r = 1..R it is
  prior(u) × Π_r L_r(C_r u). The common mode is untouched.
- **Each race is a few probit-like factors.** A 2-runner race is exactly one
  probit factor Φ(c·u/√2). A k-runner order is a probit-like function of k − 1
  adjacent contrasts. For a single race, the precision over performances is
  exactly tridiagonal in finishing order.
- **The exact family is closed but grows.** Gaussian × probit factors is the
  unified skew-normal (SUN; Arellano-Valle & Azzalini 2006). Its latent
  dimension grows by k − 1 per race (cf. Durante 2019 for probit regression).
  The question was whether that growth is real in practice.

## 3. The belief family

q(u) ∝ N(u; m, P⁻¹) × Π_{j=1..r} Φ(a_j·u + b_j)

- **r = 0** is the Gaussian.
- **r = 1** is a skew-normal.
- **r = 2** gives two skew directions.

Parameters: the mean and precision plus r(n_contrasts + 1). Updating means
projecting (prior or cavity) × race likelihood back into the family.

## 4. Experiments

Common setup:

- **Schedule:** n = 4 riders. Each week each rider starts with probability ½;
  starters split into disjoint races of at most 3. Abilities follow a random
  walk with drift d.
- **Reference:** an exact posterior on a 96³ grid over the 3 contrast
  dimensions.
- **Runs:** 40 weeks (28–32 races), 3 seeds, prior sd 1 and 3.

Prior sd 1 is easy throughout: everything is within KL 0.02 and price errors
are a few percent. The tables are for prior sd 3, the hard case.

### 4.1 Non-Gaussianity stays bounded (`cycling_grid.py`)

- **Shape:** the exact posterior's KL to its own moment-matched Gaussian stays
  at 0.05–0.16 through week 40 instead of growing. Drift shrinks it.
- **Direction:** the share of the third cumulant held by one direction rises
  from about 0.4–0.6 to 0.67–0.93. Skew concentrates rather than spreading.
- **Gaussian filter:** the moment-matched filter drifts to KL 0.12–0.65 from
  the exact posterior, well beyond the 0.05–0.16 floor. Its worst relative
  win-probability error reaches 0.5 on outsiders.

### 4.2 Filtering in the family (`skew_filter.py`)

Projection by KL after each race and drift step. Week 40, drift 0 / 0.1 / 0.25:

| | r = 0 | r = 1 | r = 2 |
|---|---|---|---|
| filter KL from exact | 0.65 / 0.33 / 0.12 | 0.26 / 0.086 / 0.11 | 0.12 / 0.045 / 0.007 |
| best family member | 0.16 / 0.095 / 0.052 | 0.069 / 0.007 / 0.052 | 0.003 / 0.001 / 0.001 |

The family can hold the posterior; the one-pass filter loses most of that.

### 4.3 Fixed-lag re-projection (`fixed_lag.py`)

After each race, re-project from an anchor belief times the exact likelihoods
of the last W races. For r = 2, W = 8 moves week-40 KL only from
0.117 / 0.045 / 0.007 to 0.115 / 0.039 / 0.004.

The lost accuracy comes from the earliest races, when the posterior is most
non-Gaussian and gets folded into the anchor. Only drift erodes it.

### 4.4 EP (`ep_grid.py`, static abilities)

Each race keeps a site, the ratio of its projected update to the cavity. Sweep 1
is the filter; sweeps 2–6 are damped by ½. KL from exact, sweep 1 → 6, with the
best family member in brackets:

| seed | r = 0 | r = 1 | r = 2 |
|---|---|---|---|
| 1 | 0.65 → 0.17 (0.09) | 0.26 → 0.003 (0.003) | 0.019 → 0.001 (0.002) |
| 2 | 0.45 → 0.24 (0.16) | 0.18 → 0.097 (0.090) | 0.117 → 0.003 (0.003) |
| 3 | 0.79 → 0.33 (0.22) | 0.53 → 0.21 (0.14) | 0.196 → 0.115 (0.075) |

EP removes the frozen-in error, and with r = 2 usually reaches the floor. Seed
3 stalls, apparently in a local optimum of the fit.

The prices are another matter. The worst relative error of a 4-rider win price
after sweep 6:

| seed | r = 0 | r = 1 | r = 2 |
|---|---|---|---|
| 1 | 1.3 | 0.02 | 0.02 |
| 2 | 2.3 | 0.62 | 0.17 |
| 3 | 3.3 | 3.0 | 0.58 |

The one-pass filter had 0.4–0.6. **Gaussian EP improves KL while making
outsider prices worse.**

### 4.5 The projection objective (`logodds_fit.py`)

Fit the family directly to the exact posterior, by KL alone and by KL plus
Σ (log-odds error)² over all 28 sub-race win prices. Shown is the worst
log-odds error across those prices (KL of the fit):

| | KL fit | log-odds fit |
|---|---|---|
| r = 0 | 2.0–3.0 (0.09–0.21) | 0.03–0.22 (0.26–0.33) |
| r = 1 | 0.03–2.8 | 0.003–0.07 |
| r = 2 | 0.01–2.4 | 0.003–0.06 |

- **Gaussian:** even the KL-best Gaussian misprices some sub-race outsider by
  7–20×. The log-odds fit gives up some shape to get prices right.
- **r = 2:** the two objectives agree, except where the KL fit is stuck
  (seed 3, error 2.4).

### 4.6 EP with log-odds projection (`ep_logodds.py`)

Each site update fits KL plus log-odds of the tilted distribution's 28 prices.
The fits run on a stride-2 sub-grid and are scored on the full grid; the r = 0
sub-grid runs reproduce full-grid runs to three decimals. Sweep 1 → 6, with
the worst log-odds error over the 28 prices, then KL:

| seed | r = 0 | r = 1 | r = 2 |
|---|---|---|---|
| 1 | 1.36 → 0.08, KL 0.72 | 1.02 → 0.04, KL 0.003 | 0.46 → 0.02, KL 0.001 |
| 2 | 2.25 → 0.45, KL 0.59 | 1.46 → 0.20, KL 0.28 | 1.16 → 0.05, KL 0.004 |
| 3 | 2.36 → 0.99, KL 0.47 | 2.15 → 0.71, KL 0.39 | 1.07 → 0.39, KL 0.28 |

- **r = 2, seeds 1 and 2:** shape and prices are both right. KL is at the
  floor (0.001–0.004) and log-odds errors are 0.02–0.05, the same as fitting
  the exact posterior directly.
- **r = 0:** prices improve and the shape suffers. That is the trade a Gaussian
  can't avoid.
- **Seed 3:** stuck for every r. With r = 2 it ends at KL 0.28, worse than
  KL-EP (0.115). Its first sweep already lands somewhere other than the KL
  filter (0.35 vs 0.20). This is the same local-optimum problem as before, made
  worse by the extra objective: fitting needs better initialisation or
  multi-start.
- **Caveat on comparability:** the KL-EP runs (4.4) recorded only 4-rider
  prices, so the 28-price log-odds comparison against KL-EP is indirect.

### 4.7 Fixing the stall (`multistart.py`, `ep_logodds.py` with KL warm-up)

**Diagnosis.** Many-start fits of the exact posterior find the following floors.
Seeds 1 and 2 reach 0.0009 and 0.0025 with two factors. Seed 3:

| factors | best KL on seed 3 |
|---|---|
| 2 | 0.065 |
| 3 | 0.0017 |
| 4 | 0.0011 |

Seed 3's posterior needs three factors; nothing was oscillating or stuck in a
bad optimum. A start with the factor weights at exactly zero is a saddle and
never leaves the Gaussian.

**Fix.** Run 4 KL sweeps, then 6 log-odds sweeps, with enough factors.
Final KL / worst log-odds error / largest per-race parameter move in the last
sweep:

| seed | r = 2 | r = 3 |
|---|---|---|
| 1 | 0.001 / 0.01 / 0.01 | 0.000 / 0.00 / 0.06 |
| 2 | 0.003 / 0.02 / 0.04 | |
| 3 | 0.26 / 0.38 / 0.18 | 0.004 / 0.07 / 0.03 |

Convergence is clean: per-race movement falls from about 4 to 0.01–0.06. The
warm-up matters: log-odds sweeps from a cold start ended at 0.004–0.28 KL.

During KL-only sweeps the log-odds error can rise as KL falls (seed 3, r = 3:
0.07 → 0.36). The log-odds sweeps bring it back to 0.07.

**Consequence.** The number of factors should be chosen adaptively. Add one
when a race's local fit cannot absorb that race (a large drop in the local
objective with r + 1). Two factors suffice most of the time; some
histories need three.

### 4.8 Bigger fields: how many factors? (T1, `larger_n.py`)

n = 6, 8, 12 riders, 40 weekly races, 3 seeds, a Gibbs reference split into
train and test halves (the test/train price discrepancy is the Monte Carlo
floor). The family is fitted directly to the exact posterior, greedily in r.

- **Prior sd 1:** the Gaussian (r = 0) is already at the price floor; factors
  add held-out KL gains of only 0.002–0.010.
- **Prior sd 3:** two or three factors capture most of the gain (n = 12:
  0.111 at r = 2, 0.152 at r = 3, 0.165 at r = 5) and bring the KL+log-odds
  fit to the floor (max log-odds error 0.23 against a floor of 0.22).
- **Gate passed:** the number of factors needed does not grow like n.

### 4.9 Updating without a grid (T2, `t2_ep.py`, `summarise_t2.py`)

ADF then EP in the same family, with each race's tilted density represented
by importance points from a Gaussian proposal around the current belief.
Scored against T1's best member on held-out KL gain and price errors
(`results/t2_summary_2026-11-11.txt`).

- **Prior sd 1:** EP reaches T1's best member to within 0.0013 in KL gain at
  n ≤ 8, and gets a sixth to a half of the (small) gain at n = 12. Max
  log-odds price errors are 0.005–0.035, up to three times the floor.
- **Prior sd 3, n ≤ 8, healthy importance weights:** EP was slow, not wrong.
  With damping 0.8 and eight KL sweeps (`results/t2b/`) it gets close to T1:
  n = 8, r = 3: 0.110 against 0.117; n = 6, r = 3: 0.144 against 0.156
  (medians over seeds; at n = 8 one seed has degenerate weights, below).
  At r = 3 prices sit 1.2–1.4 times the floor (up to 2.2 at r = 2). The
  apparent price gap of ~0.27 is mostly the reference's own noise, which is
  0.13–0.25 at this prior width.
- **Prior sd 3, n = 12 (and n = 8, seed 1): the importance sampler fails.**
  In some races the tilted weights collapse to an effective sample size of
  one or two, and EP then wanders. Three runs crashed when the
  proposal covariance lost positive definiteness (tracebacks in
  `results/t2b_failed/`). Rerun with a fallback that keeps the last
  positive-definite covariance, they finished but diverged (final KL gain
  −1.4, −83, −267). Every n = 12 run, finished or not, had minimum ESS ≤ 4.
  An earlier diagnosis ("slow convergence, not sampling quality") held only
  where the weights were healthy.
- **A Metropolis fallback did not fix it** (2026-11-12, `MH=1` in `t2_ep.py`,
  off by default). It agrees with importance sampling where both work, but at
  n = 12 the fits blew up (KL gains to −1e21, five of nine runs crashed;
  `results/t2c_flawed/`). Normalising q on points that cover the Metropolis
  samples did not help either (−5.5e8 after ADF on seed 1, r = 1).
- **Diagnosis (`diag_cavity.py`, `results/t2_diag/cavity_12_1_1.jsonl`): not
  an improper cavity.** Every cavity at a low-ESS race is positive definite.
  The collapse starts at race 0, with no sites yet: under a prior of sd 3 in
  11 contrast dimensions, a five-runner finishing order puts its likelihood
  in a region a Gaussian proposal around the prior almost never reaches
  (ESS 1.1). The fit to one or two points then corrupts the belief. After
  race 1 its smallest precision is 0.004, a variance of 250 in some direction
  against the prior's 9, and each later race starts worse. Six of the 44
  races in the first sweep have ESS below 300, all among the first seven.
- **Next:** a proposal centred on the tilted density rather than the cavity
  (its mode, with Laplace curvature, or tempering from cavity to tilted), so
  that the first races of a vague-prior season are represented at all.
- **Cost:** 1–2 hours per run at n = 12 on one core, against minutes for the
  T1 fit. That is acceptable for a research test, not yet for production.

## 5. What this suggests for the network part

Tentative; n = 4 only.

- **Belief:** Gaussian × a few probit factors over contrasts (two usually,
  sometimes three; choose adaptively). It is intuitive, cheap and nearly closed
  in practice.
- **Sites:** each race contributes about k − 1 probit-like factors on adjacent
  contrasts. That is exact structure, not an approximation.
- **Updating by regime:**
  - With drift, a fixed-lag window is enough; old sites fold into the anchor.
  - With static or slow abilities, run EP sweeps over stored sites.
- **Projection:** KL sweeps first, then KL plus log-odds of win prices; never
  moments alone. For
  large fields, match the race's own sub-races plus a small fixed reference
  set.
- **Compression (untested):** merge sites whose factor directions align.
  Schur damping (γ) is the knob for how much cross-contrast coupling survives a
  merge.
- **When to stay Gaussian:** an informative prior relative to race noise (prior
  sd 1 here). The factors earn their keep under vague priors and for longshot
  prices.

## 6. Open questions

- **Scale:** answered for representation (§4.8: two or three factors at
  n = 12); open for updating (§4.9: the importance sampler breaks at n = 12
  under a vague prior).
- **Cost:** the grid-free EP of §4.9 works but is slow (hours at n = 12);
  SUN moments or quadrature along factor directions may be cheaper.
- **Adaptive r:** a rule for adding (and dropping) factors needs designing and
  testing; seed 3 needed three.
- **Evidence base:** 3 seeds, one schedule shape. The sd-3 grid is coarse late
  on (about 3 points per posterior sd).
- **EP with drift** (smoothing) was not tested.

## References

- R. B. Arellano-Valle and A. Azzalini (2006), On the unification of families
  of skew-normal distributions, *Scand. J. Stat.*
- D. Durante (2019), Conjugate Bayes for probit regression via unified
  skew-normal distributions, *Biometrika*.
- T. P. Minka (2001), Expectation propagation for approximate Bayesian inference,
  *UAI*.
