# Research index

Where each line of work lives, by theme. One line per folder; open the
folder's own README or NOTES for results. Manuscripts are indexed in
[`papers/README.md`](../papers/README.md). Strategy is in
[`PLANS.md`](PLANS.md) and [`IDEAS.md`](IDEAS.md); the application
scouting digest is [`applications/README.md`](applications/README.md).

Keep this file current: a new folder gets a line here in the same
commit.

## Argmax layers for neural networks

The Gaussian race as a network output layer, trained or fitted post hoc.

| Where | What |
|---|---|
| [`papers/argmax_layers/`](../papers/argmax_layers) | Draft, "Structured Gaussian Argmax Layers", with an index of its evidence |
| [`winning/torch/`](../winning/torch) | PyTorch heads: race log-probability with analytic backward, factor race, top-k |
| [`torch_heads/`](torch_heads) | Training demo and timing for the PyTorch heads |
| [`experiments/`](experiments) exp27, 28, 32, 34, 39 | Identities, operator benchmark, frozen-feature heads, temperature-softmax bias, simulated heteroscedastic head |
| [`recalibration/`](recalibration) | Post-hoc covariance fitted to a frozen classifier's winners |
| [`applications/probit_output_layer.md`](applications/probit_output_layer.md), [`applications/ml-systems.md`](applications/ml-systems.md) | The case for the layer, the throughput obstacle, the small-label-set test |
| [`watermark_races/`](watermark_races) | Queued: race likelihood for language-model watermark detection |

## The win node: argmax of a model that already exists

Probability that each variable is the largest, under a Gaussian model
whose covariance is given (a Bayes net, a posterior, a simulation).

| Where | What |
|---|---|
| [`papers/win_nodes/`](../papers/win_nodes) | "Sampling-Free Inference with Win Nodes in Bayes Nets and Correlated Bandits" |
| [`win_nodes/`](win_nodes) | Experiments for that paper: evidence types, F1 season, timing |
| [`rs_crn/`](rs_crn) | Ranking and selection under common random numbers; exact Thompson shares |
| [`lite/`](lite) | Head-to-head against the LITE probability-of-maximality approximation |
| [`qpo/`](qpo) | Probability of optimality over large molecule libraries |
| [`model_selection/`](model_selection), [`evalstats/`](evalstats) | Probability a model is best on shared evaluations |
| [`tridiagonal/`](tridiagonal) | Argmax laws on chains and bands (Gauss-Markov); feeds GMRFExtremes.jl |
| [`selection/`](selection), [`pqrace/`](pqrace) | Group selection under correlation; rerank depth in vector search |
| [`ssta/`](ssta), [`weakest_link/`](weakest_link) | Notes only: circuit timing criticality; weakest-link failure |

## The engine: pricing and inversion under correlation

| Where | What |
|---|---|
| [`papers/general_inversion/`](../papers/general_inversion), [`papers/factor-probit-transform/`](../papers/factor-probit-transform) | The two engine papers |
| [`experiments/`](experiments) exp13 to 38 | Experiments for the factor-probit paper |
| [`general_sigma/`](general_sigma), [`shifted_cv/`](shifted_cv), [`gumbel_cv/`](gumbel_cv), [`factor_ghk/`](factor_ghk) | Dense covariance: the estimator ladder and control variates |
| [`inversion_ablation/`](inversion_ablation) | Convergence of the inversion: batteries, step rules, small-field failures |
| [`tree_exactness/`](tree_exactness), [`factor_nodes/`](factor_nodes), [`lattice_window/`](lattice_window), [`fuzz/`](fuzz), [`alternatives/`](alternatives) | Numerical checks and comparators |
| [`mnp_estimation/`](mnp_estimation) | Multinomial probit estimation against simulated likelihood |
| [`completion/`](completion), [`ot_limit/`](ot_limit), [`cavity_calculus/`](cavity_calculus), [`orderstats/`](orderstats) | Theory notes: covariance completion, continuum limits, cavity calculus, rank likelihoods |

## Choice, preference and restriction

| Where | What |
|---|---|
| [`restriction/`](restriction) | Population shares when an alternative is withdrawn (`papers/thurstone_humans`) |
| [`polysemy_pilot/`](polysemy_pilot) | Language-model choice under menu restriction (`papers/machine_preference`) |
| [`preference_probit/`](preference_probit) | Correlated-probit reward likelihood for near-duplicate responses |
| [`fork_distillation/`](fork_distillation) | Controlled fork-distillation tests: calibrated Gaussian restrictions, rare-preference recovery, and conditional-share versus head-to-head targets |
| [`equilibrium/`](equilibrium), [`contest_design/`](contest_design), [`design/`](design) | Market clearing by inversion; contest and tournament design |
| [`trex_race/`](trex_race) | Variable selection as a race against reference runners |

## Ratings, markets and racing

| Where | What |
|---|---|
| [`chess/`](chess) | Lichess ratings (`papers/chess_ratings`) |
| [`adjudications/`](adjudications) | Recorded verdicts, including the ratings verifier runs |
| [`hrp_finish/`](hrp_finish) | Finishing hierarchical risk parity: how much, and with which matrix |
| top-level `f1_*.py`, `market_*.py`, `beat_the_market.py`, `win_place_*.py`, `skew_*.py`, others | Single-file studies on F1, market pooling and place pricing; each has a docstring |
| [`demos/`](demos), [`failure_density/`](failure_density) | Small demonstrations |

## In other repositories

| Where | What |
|---|---|
| [microprediction/kinetics](https://github.com/microprediction/kinetics) | Races in nature: first-passage physics, barrier crossing, the runner-up principle, the correction to Luce's axiom, and the rank-one cavity work on networks, defects and power grids |
| `microprediction/winning-private` | Venue choices, submission status and reviewer correspondence, under the same `papers/<project>/` paths |
