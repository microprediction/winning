# Beliefs in contrast space

Exploratory scripts and raw results (2026-11-09) behind the network-part rethink.
Paths inside the scripts assume they are run from this directory.

- `diag_rv.py`, `diag_tmvn.py`, `sweep_tmvn.py`, `tmvn.py`: the nightly
  `referee.full_covariance` sd-3 failure. Fixed 2^10 Sobol error is 5-9%
  (median over loading orientations) on posterior variances. The exact Gaussian
  answer by truncated-normal moments of the k-1 contrasts (Tallis) matches an
  8M-draw reference within its noise.
- `chain_sites.py` -> `results/chain_sites.out`: EP with one Gaussian site per
  adjacent-place contrast against the exact truncated-normal posterior. One race:
  variances within 0.1-2%. Two or three overlapping races, diffuse prior: 3-12%.
- `cycling_grid.py` -> `results/s*_d*.json`: exact grid filter, 4 riders, weekly
  events, each rider in at most one race per event, random-walk drift. Compared
  with the best Gaussian (moment-matched) filter: non-Gaussianity of the exact
  posterior, its third-cumulant rank-1 share, win-probability errors and
  predictive log-likelihood.
- `skew_filter.py` -> `results/skew/` (summary: `summarise_skew.py`): the same
  schedule with beliefs held as Gaussian x r probit factors in contrast space,
  projected by KL after each race and drift step (r = 0 is the Gaussian filter).
  Prior sd 3, week 40, median of 3 seeds: filter KL from exact 0.65/0.33/0.12
  (r = 0) vs 0.12/0.045/0.007 (r = 2) at drift 0/0.1/0.25; the best r = 2 member
  is within 0.001-0.003 of the exact posterior. Worst-rider relative win error
  0.52/0.33/0.16 -> 0.26/0.21/0.12; absolute win errors (0.004-0.012) and
  predictive log-likelihood show no clear separation.
- `fixed_lag.py` -> `results/lag/`: the same r = 0, 1, 2 filters re-projected
  each race from an anchor belief times the exact likelihoods of the last W
  races (W = 4, 8; prior sd 3, same schedules and outcomes as skew_filter.py).
  Week 40, r = 2 filter KL at drift 0 / 0.1 / 0.25: W=0 0.117/0.045/0.007,
  W=8 0.115/0.039/0.004 (best member 0.003/0.001/0.001). The window barely
  helps without drift: the gap is error from the earliest races, frozen into
  the anchor, which only drift (or revisiting all sites, i.e. EP) removes.
