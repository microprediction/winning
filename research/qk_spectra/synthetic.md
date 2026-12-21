# Same attention scores, different fitted exponents

The test asks how much the fitted exponents of the query and key projections can change while their attention scores remain fixed. All examples are synthetic and untrained. There is no planted Pareto tail. This is a sensitivity check on interpreting a fitted exponent as a property of the attention function. It does not measure estimation error on a known power law or reproduce the 17-model study.

## What stays fixed

We use row vectors, ordinary dot-product attention, eight heads of width 64 and rotary position embeddings (RoPE), with no query or key normalization. For each two-dimensional rotary plane j draw one independent standard normal z_j. Use the same value for the two coordinates and hold it fixed across the sweep. Set d_j = exp(s z_j / 2), and let D be diagonal with the repeated d_j entries.

Replace W_Q by W_Q D and W_K by W_K D^(-1). Each rotary rotation commutes with D. Consequently every rotated dot product is unchanged for every input. For row vectors q and k and rotations R_t and R_u,

    (q D R_t) (k D^(-1) R_u)^T = q R_t R_u^T k^T.

This applies head by head. The same attention weights and unchanged values give the same output. Each matrix starts as an independent 512 by 512 Gaussian with entry variance 1/512. Log channel variances have standard deviation s in the generating distribution. Each seed uses 32 Gaussian input tokens to check the logits in float64. The largest absolute difference from the unscaled logits across both runs was below 7e-15.

## What moves

![Median fitted exponents across the rescaling sweep](QK_rescaling.png)

The exploratory run used seeds 0–31 and s from 0 to 3 in steps of 0.5. The median Sharp MP fit crossed 2 between s = 1 and 1.5. We then repeated that interval on 32 new pairs (seeds 1000–1031) in steps of 0.1. Each setting has 64 fits from 32 pairs. The observations share inputs across settings, and Q and K share the same multipliers in reciprocal form.

| s | Median MLE | Median Sharp MP | Sharp MP closer to 2 than MLE |
|---|---:|---:|---:|
| 1.0 | 3.369 | 2.565 | 61/64 |
| 1.1 | 3.141 | 2.408 | 61/64 |
| 1.2 | 2.912 | 2.241 | 62/64 |
| 1.3 | 2.701 | 2.103 | 61/64 |
| 1.4 | 2.552 | 1.989 | 56/64 |
| 1.5 | 2.418 | 1.871 | 46/64 |

The s = 1.4 example was selected because its median was closest to 2. The median ratio between largest and smallest diagonal scales was about 44 at that setting. All 384 fine-grid fits converged and none hit an exponent bound. The median conditional tail KS statistic at 1.4 was 0.132. Convergence alone does not establish that the spectrum follows a power law. The broad sweep CSV retains all results, including unconverged fits and cases with zero posterior-selected tail modes. No real-model eligibility filters were applied.

## A test on trained models

See the [eight-checkpoint follow-up](README.md). The toy model uses adjacent rotary pairs. The follow-up uses the split-half convention in the model implementation.

For compatible attention layers, compare exponents before and after balancing each rotary pair. For nonzero query and key blocks Q_j, K_j choose d_j = sqrt(||K_j||_F / ||Q_j||_F). This equalizes their Frobenius norms and removes reciprocal scale freedom without choosing a target exponent. Compare both estimates and the full distribution of fitted exponents on the same matrices. Verify unchanged logits first. Scale query and key biases with their corresponding outputs if present. Grouped-query attention needs a common scaling across queries sharing a key. Per-head Q/K normalization can invalidate this symmetry.

An optimizer may select a particular parameterization even among equivalent functions. Studying how close that choice is to the balanced one could help interpret a training effect.

## Reproduce

Use Python 3 with NumPy and SciPy. The plot also needs Matplotlib. The run used NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8. Run these commands from this research directory.

    set -eu
    work=$(mktemp -d)
    git clone https://github.com/CalculatedContent/WeightWatcher.git "$work/ww"
    git -C "$work/ww" checkout 8a82ea0e8c9e46c3f347499b74e16080ef19e474
    python qk_control.py --root "$work/ww" --workers 4 --out "$work/qk_results.csv"
    python qk_control.py --root "$work/ww" --workers 4 --zoom --out "$work/qk_zoom.csv"
    script="$PWD/plot_qk.py"
    (cd "$work" && python "$script")

Each sweep logs and flushes completed seeds to its own `*.raw.csv`. The ordered output CSV is created only after a successful sweep. Use a fresh output path for each run.

The script imports only WW_sharp_mp.py and WW_fit_backends.py from that checkout. It calls fit_sharp_mp on the complete squared singular values using the CPU backend, without trimming. This is the public Sharp MP survival-slope implementation. The exact analysis pipeline used in the post was unavailable. The comparator follows WWFit.fit_power_law_standard in WW_powerlaw.py, using the same spectrum with a KS-selected cutoff. The MLE was checked against the upstream class for the first two seeds of each sweep. The Sharp MP implementation also passed the upstream deterministic recovery examples at 1.6, 2.3 and 3.5.

Source links

- [Sharp MP](https://github.com/CalculatedContent/WeightWatcher/blob/8a82ea0e8c9e46c3f347499b74e16080ef19e474/weightwatcher/WW_sharp_mp.py)
- [MLE](https://github.com/CalculatedContent/WeightWatcher/blob/8a82ea0e8c9e46c3f347499b74e16080ef19e474/weightwatcher/WW_powerlaw.py)
- [Recovery examples](https://github.com/CalculatedContent/WeightWatcher/blob/8a82ea0e8c9e46c3f347499b74e16080ef19e474/tests/test_sharp_mp.py#L49-L60)
