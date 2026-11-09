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
