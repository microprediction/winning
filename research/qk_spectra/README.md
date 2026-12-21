# Does balancing query and key norms explain the AdamW–Muon gap?

**The gap survives on the four 1B checkpoints in [Charles Martin’s survey](https://github.com/CalculatedContent/rg_optimizers/blob/16ac1b47a6fc12e233516c291e929dc1aa40593b/experiments/ww17_spectra/ORIGINAL_17.md).** For Transformer++, balancing moves the average Muon-minus-AdamW difference in the Slope MP exponent from −0.552 to −0.554. For gated linear attention (GLA) the difference has the opposite sign and moves from +1.549 to +1.580.

The distinction depends on both architecture and estimator. We also checked four smaller OpenTome checkpoints. At 340M the GLA difference persists, while Transformer++ has little consistent direction across layers.

## Same projections before and after

Each observation is a key or query projection at a particular layer. Keep the path only if both estimators qualify under both training recipes, before **and** after balancing. Average each path once. Positive gaps mean that Muon has the larger fitted exponent. Counts in the last column use Slope MP.

| Architecture | Common paths | Slope MP gap before → after | MLE gap before → after | Muon higher after |
|---|---:|---:|---:|---:|
| Transformer++ 1B | 38/48 | −0.552 → −0.554 | +1.268 → +1.231 | 2/38 |
| GLA 1B | 45/48 | +1.549 → +1.580 | +1.358 → +1.583 | 42/45 |
| Transformer++ 340M | 42/48 | −0.062 → −0.076 | +1.021 → +1.185 | 23/42 |
| GLA 340M | 48/48 | +0.824 → +0.850 | +0.859 → +0.889 | 46/48 |

![Per-projection Muon minus AdamW differences before and after balancing](balance.png)

At 1B the pooled Transformer++ result conceals a small offsetting movement. The key gap shrinks from −0.600 to −0.575 across 19 keys. The query gap widens from −0.505 to −0.532 across 19 queries. After balancing, Slope MP averages 1.574 for Muon and 2.127 for AdamW. The MLE averages 4.019 and 2.788 respectively. On the same upper-tail observations, MLE has lower in-sample log-survival RMSE on **all 38** Muon projections both before and after balancing. The two estimators disagree about even the direction, and in-sample error cannot determine the true exponent.

At 340M the median balanced Transformer++ gap is +0.067 despite the negative mean. The Muon estimates still vary more across projections, with sample SD 0.535 versus 0.300 for AdamW. At 1B those SDs are 0.331 and 0.326. [All means, medians of differences, SDs, layer IDs and counts](summary.csv) include the separate key and query results. Use `sample=common` to reproduce the table. The `raw` and `balanced` samples also show what happens if each phase selects its own eligible paths.

### What balancing does change

Within a single layer, the two fitted exponents can move closer together even as the difference **between training recipes** survives. Restrict this check further to layers with both K and Q eligible throughout. The entries are the mean absolute difference between K and Q Slope MP estimates.

| 1B architecture | Layers | Muon before → after | AdamW before → after |
|---|---:|---:|---:|
| Transformer++ | 18 | 0.098 → 0.055 | 0.086 → 0.087 |
| GLA | 21 | 0.279 → 0.155 | 0.062 → 0.037 |

See the [within-layer results](within_layer.csv) for medians and smaller checkpoints. The intervention changes individual spectra. It leaves most of the original between-recipe difference intact.

## What the intervention fixes

A [synthetic control](synthetic.md) shows that reciprocal rescaling can move a fitted exponent through 2 with exactly the same attention logits. For a reproducible comparison of trained weights, choose the positive rescaling that equalizes each corresponding group of output rows. Write $a_j$ and $b_j$ for the Frobenius norms of query and key group $j$. Apply

$$
d_j=\sqrt{b_j/a_j}, \qquad Q'_j=d_j Q_j, \qquad K'_j=K_j/d_j .
$$

The two resulting norms are $\sqrt{a_j b_j}$. Any earlier reciprocal rescaling by a positive scalar per group cancels. This is also the unique minimum of $d_j^2a_j^2+b_j^2/d_j^2$ over positive $d_j$. It uses no fitted exponent. The intervention removes one specific freedom in the parameterization.

* **Transformer++** uses 64-dimensional heads. Scale rows $j$ and $j+32$ together within each head. This diagonal scaling commutes with every split-half rotary rotation. Each query multiplier cancels its key reciprocal in the dot product, even at different token positions. The model configs have no Q/K normalization or bias. We used the [FLA attention implementation](https://github.com/fla-org/flash-linear-attention/blob/5aea42b7740f9968f6418c6c60b78ea785ce6140/fla/layers/attn.py#L73-L107) and its [default rotary layout](https://github.com/fla-org/flash-linear-attention/blob/5aea42b7740f9968f6418c6c60b78ea785ce6140/fla/modules/rotary.py#L337-L346) as the reference. The original training library revision was unavailable. The synthetic example uses an equivalent adjacent-pair convention in its own basis.
* **GLA** permits one scale per channel here. The configs use an independent key gate, no feature map and no short convolution. In the [diagonal recurrence](https://github.com/fla-org/flash-linear-attention/blob/5aea42b7740f9968f6418c6c60b78ea785ce6140/fla/ops/gla/naive.py#L24-L40), starting at zero, the corresponding state row scales inversely at every step. Multiplying by the query cancels it. Gate and value projections stay fixed.

For every layer we compared the original and balanced projections on the same 16 random hidden-state vectors. For Transformer++ we compared rotated logits. For GLA we used fixed random gates and values and compared recurrent outputs. The worst maximum absolute error divided by maximum absolute original output was below $2\times10^{-15}$ across all 192 layer pairs. The largest relative group-norm mismatch was below $4\times10^{-15}$. These are float64 checks on the attention operations. We did not run end-to-end language evaluation.

## Measurement and audit

The [manifest](models.json) pins the four 1B models to the [survey revisions](https://github.com/CalculatedContent/rg_optimizers/blob/16ac1b47a6fc12e233516c291e929dc1aa40593b/experiments/ww17_spectra/revisions.json) and adds the corresponding 340M checkpoints as a separate comparison. These are single training runs, with differing learning rates and optimizer settings. Layers share training history. Model size, shape and recipe vary, so the measurements do not identify a causal effect of the optimizer or size.

We downloaded only the Q/K float32 tensors by byte range. [1B layers](layers_1b.csv) and [340M layers](layers_340m.csv) retain every path, byte digest, scaling range, invariance check, fit status and error. For both phases we formed the smaller uncentered Gram matrix in float64 and took its full spectrum. We used [WeightWatcher’s CPU Sharp MP implementation](https://github.com/CalculatedContent/WeightWatcher/blob/8a82ea0e8c9e46c3f347499b74e16080ef19e474/weightwatcher/WW_sharp_mp.py), called Slope MP in the survey, and the same continuous MLE and KS cutoff search as [WWFit](https://github.com/CalculatedContent/WeightWatcher/blob/8a82ea0e8c9e46c3f347499b74e16080ef19e474/weightwatcher/WW_powerlaw.py). Both use a relative numerical threshold of $10^{-12}$. Following the [survey rule](https://github.com/CalculatedContent/rg_optimizers/blob/16ac1b47a6fc12e233516c291e929dc1aa40593b/experiments/ww17_spectra/fit.py), retain finite fits with Slope MP convergence, at least one posterior-selected mode and at least ten eigenvalues at or above the larger of the fitted onset and upper MP edge. For descriptive log-survival RMSE, also impose the MLE cutoff, require at least ten observations and use midpoint ranks without refitting.

### Reproducing the 1B estimates

[The audit](audit_1b.csv) compares all 192 original spectra with Martin’s archived arrays. The largest absolute eigenvalue difference divided by the largest eigenvalue of its matrix was $7.53\times10^{-15}$ or less. MLE exponents agreed within $1.16\times10^{-13}$. Small differences between spectra can produce much larger differences between Slope MP fits.

* **Slope estimates.** The median absolute difference was $1.06\times10^{-8}$. Six differences exceeded the existing replay threshold of 0.0001, all in Transformer++. The largest was 0.01358 on the Muon layer 4 query. Three of the six entered the matched comparison.
* **Eligibility.** Only the Muon layer 16 query changed eligibility. Its raw fit converged on the recomputed spectrum and failed on the archived spectrum. Using only the original weights, that changes the Transformer++ count from 41 matched projections in the archive to 42 locally. Its balanced fit failed. Requiring eligibility both before and after balancing therefore excludes Q16 in both comparisons and leaves the same 38 projections.
* **Replays.** Whenever eligibility changed or the slope difference exceeded 0.0001, we fit Slope MP twice, once on the spectrum recomputed from the weights and once on the archived eigenvalues. All six local replays reproduced the local estimates exactly. For example, the Muon layer 4 query gave 1.351487 on the recomputed spectrum and 1.365069 on the archived one. Each matched its respective saved fit. Five of the six archive replays matched the archived estimate within $1.35\times10^{-10}$. The AdamW layer 0 query still differed by 0.00178. Neither fit converged on that projection. The source of that residual discrepancy is unresolved. Blank replay fields denote projections for which the rule required no replay.

Substituting the archived raw Slope MP estimates and eligibility for all 192 rows leaves the same 38 Transformer++ and 45 GLA projections. The raw Muon-minus-AdamW gaps change from −0.552417 to −0.552163 and from +1.549052 to +1.549053 respectively. The balanced gaps stay fixed.

## Reproduce

Run from this folder. Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8 were used. Recompute the tables and charts directly from the committed rows with `python summary.py`, `python plot_balance.py` and `python plot_qk.py`. Run `python -m pytest -q tests_experiments/test_qk_spectra.py` from the repository root for the offline checks.

For a fresh run, allow about 3 GiB outside the repository for tensor slices. The downloader uses curl with HTTP range support. The downloader, fitter and audit each check the actual bytes they use against the committed slice digests. A separate checksum pins the filename-to-digest mapping for each size. The fitting script checks the two upstream CPU source files and needs no torch install.

Each fit, synthetic sweep and audit creates a fresh `*.raw.csv` log beside its output. Workers can finish out of order. The parent flushes each batch on arrival and creates a separate ordered CSV only after all workers succeed. Existing output tables are protected. Choose a new directory or a new `--out` filename for a rerun. By default the fitter and audit put their tables in the cache directory.

```sh
set -eu
work=$(mktemp -d)
git clone https://github.com/CalculatedContent/WeightWatcher.git "$work/ww"
git -C "$work/ww" checkout 8a82ea0e8c9e46c3f347499b74e16080ef19e474
for size in 1b 340m
do
    python download.py "$work/cache" --size "$size"
    python pretrained.py "$work/cache" --size "$size" --root "$work/ww" --out "$work/layers_$size.csv"
done
python summary.py --folder "$work"
```

To audit the fresh 1B rows against the original survey, use the same cache and a checkout of [rg_optimizers at 16ac1b4](https://github.com/CalculatedContent/rg_optimizers/tree/16ac1b47a6fc12e233516c291e929dc1aa40593b/experiments/ww17_spectra/results) with the published spectra present.

```sh
python audit.py "$work/cache" /path/to/rg_optimizers/experiments/ww17_spectra/results --root "$work/ww" \
    --layers "$work/layers_1b.csv" --out "$work/audit_1b.csv"
```

Omit `--layers` to audit the committed 1B table instead.
