"""Median over seeds of the skew-filter results (results/skew/*.jsonl)."""
import json, glob, collections, numpy as np
rows = collections.defaultdict(list)
for f in sorted(glob.glob("results/skew/*.jsonl")):
    cfg = f.split("/")[-1].rsplit("_seed", 1)[0]
    for line in open(f):
        d = json.loads(line); rows[(cfg, d["week"])].append(d)
for (cfg, wk), ds in sorted(rows.items(), key=lambda t: (t[0][0], t[0][1])):
    if wk not in (1, 5, 20, 40): continue
    cells = []
    for r in ("r0", "r1", "r2"):
        med = lambda k: np.median([d[r][k] for d in ds])
        cells.append(f"{r}: kl {med('kl_filter'):.3f}/{med('kl_best'):.3f} win {med('win_abs'):.4f} "
                     f"rel {med('win_rel'):.2f} dll {med('dll'):+.2f}")
    print(f"{cfg:8s} wk{wk:<3d} n={len(ds)} | " + " | ".join(cells))
