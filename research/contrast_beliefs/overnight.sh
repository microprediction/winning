#!/bin/zsh
# T2 overnight study: grid-free ADF/EP, n = 6, 8, 12 x prior sd 1, 3 x seeds 1-3 x r = 0-3.
# Phase 1 builds the exact references (cached, shared across r); phase 2 runs the EP fits.
# Each run streams JSON lines to results/t2/<cfg>.jsonl and its summary to <cfg>.json.
set -u
cd "$(dirname "$0")"
PY=${PY:-/Users/petercotton/github/winning/.venv/bin/python}
export REF_CACHE=${REF_CACHE:-ref_cache} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
P=${P:-24}
mkdir -p results/t2 "$REF_CACHE"
cfgs=(); for n in 6 8 12; do for s in 1 3; do for seed in 1 2 3; do cfgs+="$n $s $seed"; done; done; done
print -l $cfgs | xargs -P $P -L 1 sh -c '$0 -c "import t2_ep as t; t.reference($1, float($2), $3)"' "$PY"
runs=(); for c in $cfgs; do for r in 0 1 2 3; do runs+="$c $r"; done; done
print -l $runs | xargs -P $P -L 1 sh -c 'f=results/t2/n$1_s$2_seed$3_r$4; [ -s $f.json ] || "$0" t2_ep.py $1 $2 $3 $4 > $f.json 2> $f.jsonl' "$PY"
echo "overnight done $(date)"
