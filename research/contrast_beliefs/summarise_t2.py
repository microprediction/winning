"""Tabulate T2 (grid-free ADF/EP) against T1's best family member.

For each (n, sigma0, r): median over seeds of the held-out KL gain over the
moment-matched Gaussian and of the max / median log-odds price error, after
ADF, after the KL sweeps and at the end. T1's direct fit of the same family
(larger_n.py, KL then KL+log-odds) is the target. Usage:
    python summarise_t2.py results/t2 results/t2b
"""
import sys, json, glob, os, numpy as np
from collections import defaultdict

def t1_best():
    out = {}
    for f in glob.glob("results/larger_n/*.json"):
        if not os.path.getsize(f): continue
        d = json.load(open(f))
        for fit in d["fits"]:
            out[(d["n"], d["sigma0"], d["seed"], fit["r"])] = (fit["kl_gain"], fit["lo_lo"][0], d["floor_lo"][0])
    return out

def main(dirs):
    t1 = t1_best()
    for root in dirs:
        rows = defaultdict(list)
        for f in sorted(glob.glob(f"{root}/*.json")):
            if not os.path.getsize(f): continue
            d = json.load(open(f))
            st = {s["stage"]: s for s in d["stages"]}
            ref = t1.get((d["n"], d["sigma0"], d["seed"], d["r"]), (np.nan,) * 3)
            rows[(d["n"], d["sigma0"], d["r"])].append(
                [st[k]["kl_gain"] for k in ("adf", "ep_kl", "ep_lo")]
                + [st["ep_kl"]["lo"][0], st["ep_lo"]["lo"][0], ref[0], ref[1], ref[2], d["seconds"]])
        print(f"\n{root}: medians over seeds (count)")
        print(f"{'n':>3} {'sd':>3} {'r':>2} {'#':>2} | {'gain adf':>8} {'ep_kl':>7} {'ep_lo':>7} {'T1':>7} | "
              f"{'maxLO ep_kl':>11} {'ep_lo':>6} {'T1':>6} {'floor':>6} | {'sec':>6}")
        for k in sorted(rows):
            m = np.nanmedian(np.array(rows[k]), axis=0)
            print(f"{k[0]:>3} {k[1]:>3g} {k[2]:>2} {len(rows[k]):>2} | {m[0]:8.4f} {m[1]:7.4f} {m[2]:7.4f} {m[5]:7.4f} | "
                  f"{m[3]:11.3f} {m[4]:6.3f} {m[6]:6.3f} {m[7]:6.3f} | {m[8]:6.0f}")

if __name__ == "__main__":
    main(sys.argv[1:] or ["results/t2", "results/t2b"])
