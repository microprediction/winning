# Calibrated fork distillation

Controlled, free-utility tests inspired by Song et al., *Fork Preference
Distillation*, [arXiv:2611.39843](https://arxiv.org/abs/2611.39843).
The experiment uses the existing `winning` forward, inverse and Jacobian
interfaces; it adds no package API and needs only NumPy and SciPy.

This tests a proposed Gaussian extension of the fork objective. It does not
train an LLM, reproduce the paper's benchmarks, or establish a practical
advantage for replacing an LLM's softmax head.

## The two fork events

Write `p(u) = race_probabilities(-u, ...)` for the max-wins choice map,
`q` for full-menu teacher probabilities, and `u_T` for their inverse under
the student's fixed race model. The base loss is `KL(p(u) || q)`.

The experiment compares these auxiliary Bernoulli KL losses:

| Method | Student event probability | Teacher target |
|---|---|---|
| `conditional_fork` | `p_a / (p_a + p_b)` | `q_a / (q_a + q_b)` |
| `calibrated_rerace` | `P(U_a > U_b)` with everyone else removed | The same binary race at `u_T` |
| `naive_rerace` (deliberately wrong control) | `P(U_a > U_b)` | `q_a / (q_a + q_b)` |

In an independent, unit-scale Gumbel race, all three coincide and the
student probability is `sigmoid(u_a - u_b)`. In a Gaussian race,

```math
P(U_a > U_b) = \Phi\!\left(
  \frac{u_a-u_b}{\sqrt{D_a+D_b+\|V_a-V_b\|^2}}\right).
```

Conditioning on the winner being in a pair and removing every other
candidate are different events. Both correctly matched losses vanish at
the original teacher distribution; added to the base KL, they preserve
its unique global minimum. This statement does not assert that gradient
descent always reaches that minimum or that there are no other stationary
points.

Two controls complete the comparison: `reverse_kl` without a fork, and
`forward_kl = KL(q || p(u))`. Every method receives the full teacher
vector, so forward KL is available here. Sampled-token distillation has
different access costs; these experiments do not measure them.

## Protocol

All values below are fixed; there is no per-method learning-rate search.

- Four and eight candidates; seeds 101–105; initial preferred-candidate
  probability `1e-4` or `1e-8`.
- Teacher candidate 0 gets a share uniformly in `[0.55, 0.65]`; the
  remaining mass is split with a symmetric Dirichlet(2) draw. It is
  therefore always the teacher's preferred candidate.
- A frozen foil has share 0.96 on candidate 1. The remaining initial
  mass is equal on candidates 2 onward. The fixed fork is `(0, 1)`.
- Every head is inverted to the same full-menu teacher vector and the
  same initial probabilities. The Gaussian covariance stays fixed.
- The heads are independent unit-scale Gumbel, independent unit-variance
  Gaussian, and rank-one Gaussian with loadings uniform on `[-0.75, 0.75]`
  and `D_i = 1 - V_i^2`. All Gaussian marginal variances are one.
- Full-gradient descent in free utilities: 240 steps, step size 0.2,
  auxiliary weight 1. Recovery means the preferred candidate reaches
  half its teacher share. Comparisons within a head share the same
  parameterization; iteration counts across different heads are not
  intrinsic efficiency comparisons.
- The lattice has 257 points and 41 Gauss–Hermite factor nodes. The
  derivative tests use 501 points and 61 nodes. Inversion must reprice
  its input with max absolute log-share residual below `1e-7` or the
  experiment raises, including for the rare initial candidate.

The held-out-menu experiment is separate from optimization. All heads
fit the same full-menu teacher shares, then predict restricted menus.
Outcomes come from 131,072 new factor-Gaussian performance replicates,
using an independent RNG. Oracle covariance is reported separately from
rank-one covariance fitted to panels of 64 and 512 other replicates.
The fitted idiosyncratic variances have a fixed floor of 20% of the
panel's mean marginal variance: unconstrained small-panel fits can put
one residual variance near zero. The rank is supplied, not selected.
The four menus are `(0,1)`, `(0,2)`, `(1,2,3)` and all candidates except
the last. They are distinct at both field sizes and fixed before scoring.

The data-generating process is Gaussian with the stipulated factor
structure, so its oracle head has the correct specification by
construction. The restriction study checks the mechanism and estimation
degradation under that assumption; it is not evidence that this model
fits language-model alternatives.

## Reproduce

From the repository root:

```bash
python research/fork_distillation/experiment.py
python research/fork_distillation/summarize.py --check
python -m pytest -q tests_experiments/test_fork_distillation.py
```

The script sets numerical thread counts to one before importing NumPy.
For a short smoke run, choose different output paths to preserve the
committed default-run results:

```bash
python research/fork_distillation/experiment.py \
  --sizes 4 --seeds 11 --epsilons 1e-8 --steps 120 \
  --draws 32768 --output /tmp/fork-smoke
```

`results/training.csv` contains all methods, including failures to
recover, and a wall-clock measurement for each training loop. Those
timings exclude initial and teacher inversions and are not used as a
speed benchmark. `traces.csv` records intermediate shares and losses;
`optima.csv` records gradients at the teacher and optimizer fits from
that point; `restrictions.csv` records exact KL and paired simulated
log-score gaps for each menu. `metadata.json` records arguments and
versions. Simulation standard errors are conditional on each generated
case; menus from one performance panel are not independent replicates.

The tests check analytic gradients against finite differences, the
Gumbel identity against the package engine, Gaussian binary removal
probabilities, teacher preservation, convergence from a perturbation,
rare-preference recovery, a zero-correlation control and independent
Monte Carlo evidence for restricted menus.

## Results

There are 20 optimization cases per head (two field sizes, five seeds,
two initial rarities), with every method retained:

| Head | Reverse KL | Conditional fork | Calibrated re-race | Forward KL |
|---|---:|---:|---:|---:|
| Gumbel | 0/20 | 14/20 | 14/20 | 20/20 |
| Independent Gaussian | 10/20 | 20/20 | 20/20 | 20/20 |
| Factor Gaussian | 9/20 | 20/20 | 20/20 | 20/20 |

Entries count recoveries within 240 steps. At initial share `1e-8`,
reverse KL recovers in none of the 30 cases. Both Gaussian fork losses
recover in all ten cases for each Gaussian head. Median recovery steps
for the calibrated re-race are 19 (independent) and 18 (factor); for the
conditional fork they are 11 and 11. Forward KL also recovers in all
cases. In this full-teacher setting, fork losses are not necessary to
solve the rare-preference problem.

The Gumbel fork recovers in only four of its ten `1e-8` cases. A fork can
correct the relative odds while its two candidates still have low total
mass; the base loss must learn that mass. The paper's binary escape
result does not imply universal recovery of a multiway winning share.
The success checks concern Gaussian recovery and explicitly retain
these Gumbel misses.

At the teacher, the largest gradient component across the correctly
matched losses is `5.29e-11`. Re-optimizing the deliberately mismatched
Gaussian loss shifts a winning share by up to `0.0142` (1.42 percentage
points); its gradient at the teacher reaches `0.0469`. A fast recovery
by that wrong-target control does not establish calibration.
The CSV retains optimizer termination flags: one wrong-target fit did
not report convergence; the maximum bias above comes from a converged fit.

The held-out restriction study has 40 menus across ten cases. Mean KL
from the oracle restricted distribution, in nats per menu:

| Model calibrated on the full menu | Exact KL | Simulated log-score gap |
|---|---:|---:|
| Gumbel / renormalized shares | 0.00485048 | 0.00494850 |
| Independent Gaussian | 0.00118172 | 0.00116726 |
| Oracle factor Gaussian | 0 | 0 |
| Factor fit from 64 replicates | 0.00164991 | 0.00164024 |
| Factor fit from 512 replicates | 0.000206245 | 0.000209735 |

Every model matches the full-menu shares. The oracle is exact by
construction; independent simulation checks its predicted restrictions.
The 512-replicate fit improves the restriction predictions over both
independent baselines. At 64 replicates, covariance estimation loses to
independent Gaussian. The amount of covariance information matters.

The result supports a research implementation of calibrated Gaussian
forks. The simpler conditional-share fork is a strong control and is
faster in these iterations. A practical claim about LLM post-training
would require neural models, estimated covariance for real alternatives,
matched teacher-query budgets, and held-out task scores.
