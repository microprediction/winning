#!/bin/zsh
# Rerun the three n=12 sd-3 runs that crashed (proposal covariance not PD) with
# the fallback in gauss_points; same seeds and settings as overnight2.sh.
cd ${0:a:h}
PY=${PY:-/Users/petercotton/github/winning/.venv/bin/python}
export REF_CACHE=${REF_CACHE:-ref_cache} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DAMP=0.8 KL_SWEEPS=8 LO_SWEEPS=3
for a in "1 1" "1 3" "2 3"; do set -- ${=a}
  (f=results/t2b/n12_s3_seed$1_r$2; $PY t2_ep.py 12 3 $1 $2 > $f.json 2> $f.jsonl) &
done; wait; echo "rerun done $(date)" >> results/overnight2.log
