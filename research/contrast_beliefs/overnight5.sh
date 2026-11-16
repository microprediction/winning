#!/bin/zsh
# T2e: the six T2d configurations that crashed on a non-PD covariance,
# rerun with the Cholesky repair (_chol); otherwise T2d settings.
cd ${0:a:h}
PY=${PY:-/Users/petercotton/github/winning/.venv/bin/python}
export REF_CACHE=${REF_CACHE:-ref_cache} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DAMP=0.8 KL_SWEEPS=8 LO_SWEEPS=3 TILT=1 ESS_MIN=300
mkdir -p results/t2e
runs=("12 3 1 1" "12 3 1 2" "12 3 1 3" "12 3 2 2" "12 3 3 1" "12 3 3 2")
print -l $runs | xargs -P 6 -L 1 sh -c 'f=results/t2e/n$1_s$2_seed$3_r$4; [ -s $f.json ] || "$0" t2_ep.py $1 $2 $3 $4 > $f.json 2> $f.jsonl' "$PY"
echo "overnight5 done $(date)" >> results/t2e/done.txt
