# Predicting large polymer transitions with a correlated contest surrogate

Inspired by https://arxiv.org/abs/2612.30712. Preliminary numerical note, not a replication.

For a finite directed polymer, let Z_j be the minimum energy of paths ending at endpoint x_j. Under linear endpoint forcing f the winner minimizes Z_j-f x_j. Individual Gaussian path energies form an exact correlated Gaussian contest, with covariance determined by shared disorder. Endpoint minima, however, are not Gaussian. We approximate their conditional joint law by a Gaussian contest.

Given observations I, fit conditional means and residual covariance of the current forced endpoint energies E. For a forcing increment h, estimate P(|x_argmin(E-hx)-x_incumbent| >= L | I) by joint sampling. This is a sum of correlated winning probabilities, with the caveat that the incumbent and observed energies impose constraints; the clipping approximation used here is not exact truncated Gaussian conditioning.

## Pilot

10,000 independent site-Gaussian directed lattice polymers, 24 steps, 25 endpoints scaled to [-1,1], uniform forcing [-5,5]. Dynamic programming computes endpoint minima. Train on first 5,000, test on remaining 5,000. Both models see forcing, incumbent position and energy, and five equally spaced endpoint energies. Fit a linear conditional mean and full residual covariance once; use 256 Monte Carlo draws per test case and increment. Clip draws below the known incumbent energy and restore observed coordinates. Compare histogram gradient boosting trained separately on each event label. Large means endpoint displacement >= 0.5.

| Increment | Event rate | Contest AUC | Boost AUC | Contest Brier | Boost Brier |
|---|---:|---:|---:|---:|---:|
| 1 | .0522 | .9239 | .8849 | .03467 | .04409 |
| 3 | .1472 | .9315 | .9201 | .06413 | .06963 |
| 6 | .2818 | .9341 | .9258 | .08911 | .09535 |

The contest uses no event labels in fitting. Its main advantage is that the same conditional law can answer multiple counterfactual questions.

## Limitations and next steps

This is a simplified polymer, not the original paper's detector or protocol. Sparse endpoint energies may be costly to obtain; no speedup is established. The surrogate is fit to all 25 endpoint energies during training and is not yet a compressed contest. The pilot uses NumPy sampling, not the winning engine. Compare with independent residuals, exact conditional truncation, reduced-rank and tree covariance, matched-information original precursor, repeated seeds and uncertainty intervals. Endpoint displacement is not necessarily path rearrangement size.

The interesting question for the authors is whether a small conditional contest can preserve their large-avalanche precursor under the same information budget, even when it fails to reproduce microscopic avalanche statistics.

Reproduce with the accompanying Python script (NumPy and scikit-learn).

## Factor covariance ablation (executed follow-up)

The accompanying polymer_factor_surrogate.py uses the same split and observations, seed 123 for simulation, and a single set of draws across forcing increments. Approximate residual covariance by VV^T + diag(D), retaining the leading r eigenvectors and the remaining marginal variances. Rank zero is the independent control. Results below report AUC / Brier on 5,000 held-out environments.

| Rank | h=1 | h=3 | h=6 |
|---:|---:|---:|---:|
| 0 | .9226 / .03767 | .9294 / .06603 | .9313 / .09265 |
| 2 | .9238 / .03635 | .9329 / .06416 | .9337 / .08960 |
| 4 | .9227 / .03469 | .9316 / .06390 | .9346 / .08872 |
| 8 | .9251 / .03437 | .9319 / .06390 | .9347 / .08873 |
| 25 | .9210 / .03488 | .9314 / .06415 | .9348 / .08867 |
| Boosting | .8849 / .04409 | .9201 / .06963 | .9258 / .09535 |

Four factors essentially match full covariance in this pilot; independence costs modest Brier accuracy. This is covariance compression, not contestant compression. All 25 endpoints remain. Clipping introduces atoms and is not a Gaussian race; direct use of winning's Gaussian engine would require a different treatment of conditioning. No statistical equivalence claim is warranted from one split. The new script was executed locally with NumPy/scikit-learn. The earlier pilot table is historical; the table above is the independently rerun comparison with a different Monte Carlo stream.
