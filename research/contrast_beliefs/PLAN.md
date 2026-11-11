# Contrast beliefs: test programme

Started 2026-11-11. Belief family: q(u) ∝ N(u; m, P⁻¹) · Π_{j≤r} Φ(a_j·u + b_j)
over contrasts u = Q′s (d = n − 1). The 4-rider grid results are in NOTE.md.
Each stage gates the next. Results are committed the same day, append-only.

## T0. Grid-free machinery (prerequisite)

- **Reference:** a Gibbs sampler with latent performances. It gives exact
  posterior samples of s given finishing orders, for any n.
  - *Check:* match the 4-rider grid posterior (moments, prices) within Monte
    Carlo error.
  - *Check:* R-hat ≤ 1.01 on contrasts.
- **Fit:** in d dimensions, from posterior samples.
  - The objective is −mean log q̃(samples) + log Z.
  - Z and q-prices come from self-normalised importance weights on a fixed
    broad Gaussian proposal, so no grid is needed.
  - Optional log-odds price penalty.
  - *Checks:* analytic gradient against finite differences; the r = 1 Z against
    the closed form; reproduce the 4-rider grid floors.

## T1. How many factors do bigger fields need? (representation)

- **Setup:**
  - n = 6, 8, 12; static abilities; prior sd 1 and 3; 40 weeks.
  - Each rider starts with probability ½; starters split into races of at most
    8; 3 seeds.
- **Fits:** r = 0..5, greedy (the r fit starts from the best r − 1 fit plus a
  new factor on the best of several rider-pair directions), by KL and by
  KL + log-odds.
- **Report:**
  - held-out KL gain per added factor;
  - worst and median log-odds error over prices (full field plus random
    sub-races);
  - proposal ESS.
- **Decision:** if two or three factors reach the floor at n = 12, go on to T2.
  If the number needed grows roughly like n, the family needs rethinking
  (per-block factors) before T2.

## T2. Updating without a grid (algorithm)

- **Update:** ADF, then EP, with tilted samples from importance sampling off
  the current q (or a short Gibbs run when ESS is low).
- **Schedule:** KL sweeps, then log-odds sweeps.
- **Measure:** at n = 8, against the T0 reference over a season: KL gain
  shortfall versus the T1 best fit, and price errors.

## T3. Choosing r

- **Add:** a factor when it improves a race's local fit by more than a
  threshold.
- **Drop or merge:** factors that are aligned or faded.
- **Schur damping:** a γ that interpolates how much cross-coupling a merge
  keeps.
- **Measure:** whether the rule tracks the T1 floors at minimal r.

## T4. Real data

- **Data:** the benchmark datasets used for winning's earlier ratings
  benchmarks.
- **Compare:** against winning's diagonal and full-covariance Gaussian updates.
- **Metrics:** predictive log-loss, and price calibration split into
  favourites and longshots.

## T5. Stress and cost

- **Stress:** fields of 10–14 runners per race, very vague priors, drift with
  smoothing.
- **Cost:** time per update against `update_order_full`. No runtime
  explosions; nothing goes near the package until this is acceptable.
