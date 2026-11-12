#!/bin/zsh
# T2d: n=12, prior sd 3, with the tempered tilted-density proposal for
# low-ESS races (TILT=1, ESS_MIN=300); otherwise the t2b settings.
# Results to results/t2d/.
cd ${0:a:h}
PY=${PY:-/Users/petercotton/github/winning/.venv/bin/python}
export REF_CACHE=${REF_CACHE:-ref_cache} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DAMP=0.8 KL_SWEEPS=8 LO_SWEEPS=3 TILT=1 ESS_MIN=300
mkdir -p results/t2d
runs=(); for seed in 1 2 3; do for r in 1 2 3; do runs+="12 3 $seed $r"; done; done
print -l $runs | xargs -P 9 -L 1 sh -c 'f=results/t2d/n$1_s$2_seed$3_r$4; [ -s $f.json ] || "$0" t2_ep.py $1 $2 $3 $4 > $f.json 2> $f.jsonl' "$PY"
echo "overnight4 done $(date)" >> results/t2d/done.txt
