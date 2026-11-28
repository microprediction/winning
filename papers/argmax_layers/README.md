# Structured Gaussian Argmax Layers

Working draft (August 2026). The Gaussian member of the perturbed-max
family as a network output layer: winner probabilities, the perturbed-max
potential and gradients with respect to means, loadings and variances
from one shared-field pass, for low-rank-plus-diagonal covariance.

Moved here on 2026-11-28 from the kinetics repository
(`paper/gaussian-perturbed-max/`, commit `5d5cd3f`), so that the draft
sits beside the code and experiments it cites. Only the repository
references in the text were changed.

## What supports it

| Item | Where | Result |
|---|---|---|
| Identities (Table 1) | `research/experiments/exp27_perturbedmax_identities/` | every identity checked numerically |
| Operator benchmark | `research/experiments/exp28_operator_bench/` | at N = 1000: dominant for rank <= 2; two to four times Monte Carlo at rank 8 and 15 |
| Frozen-feature heads, CIFAR-10 | `research/experiments/exp32_neural_frozen/` | accuracy equal across heads (87.0 to 87.4%); sampled gradients are faster at ten classes |
| Temperature-softmax comparator | `research/experiments/exp34_softmax/` | bias of the tempered surrogate |
| Simulated heteroscedastic head, K = 1000 | `research/experiments/exp39_het_head/` | no temperature removes both bias and noise; one seed |
| PyTorch heads | `winning/torch/`, `research/torch_heads/` | race log-probability with analytic backward |
| Post-hoc covariance on frozen classifiers | `research/recalibration/` | identified on synthetic data; loses to temperature scaling on CIFAR-100 |

One gap: the committed `exp32_neural_frozen/results.csv` holds only the
two exact-likelihood rows. The other heads' figures quoted in the draft
are not in that file and need `train_heads.py` rerun to regenerate
(`extract_features.py` first; it downloads CIFAR-10 and needs torch).

The draft's Section 8 lists the experiments still to run. Its item VI,
the heteroscedastic classifier at scale, has not been run.

## Notes

`notes/neural-vision-notes.md` (the vision program and its falsification
test), `notes/softmax-thurstone-notes.md` (finite-temperature races),
`notes/simplex-transport-notes.md` (the transport and mirror-map
program). Related: `research/applications/probit_output_layer.md` and
`research/applications/ml-systems.md`.

## Build

`tectonic paper.tex` (inline bibliography, no bibtex).
