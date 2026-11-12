#!/bin/zsh
# T2 revision for the wide prior (sd 3): damping 0.8 and 8 KL sweeps before
# 3 log-odds sweeps, r = 1..3, all n and seeds. Waits for the first overnight
# study and for any quiet-window timing run to finish. Results to results/t2b/.
set -u
cd "$(dirname "$0")"
PY=${PY:-/Users/petercotton/github/winning/.venv/bin/python}
export REF_CACHE=${REF_CACHE:-ref_cache} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DAMP=0.8 KL_SWEEPS=8 LO_SWEEPS=3
P=${P:-12}
while pgrep -f "overnight.sh|quiet_run.sh|quiet_loop.sh" >/dev/null; do sleep 120; done
mkdir -p results/t2b
runs=(); for n in 6 8 12; do for seed in 1 2 3; do for r in 1 2 3; do runs+="$n 3 $seed $r"; done; done; done
print -l $runs | xargs -P $P -L 1 sh -c 'f=results/t2b/n$1_s$2_seed$3_r$4; [ -s $f.json ] || "$0" t2_ep.py $1 $2 $3 $4 > $f.json 2> $f.jsonl' "$PY"
echo "overnight2 done $(date)"
