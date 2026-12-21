"""Summarize only common layer paths. No refitting, network or model weights."""

from pathlib import Path
import argparse
import csv
from statistics import mean, median, stdev

HERE = Path(__file__).resolve().parent


def paired_rows(rows):
    """Each path needs both optimizers. Eligibility can change after balancing."""
    by_key = {(r["arch"], r["role"], int(r["layer"]), r["opt"]): r for r in rows}
    if len(by_key) != len(rows):
        raise ValueError("Duplicate layer")
    for arch in ("transformer", "gla"):
        for role in ("K", "Q", "KQ"):
            pairs = [
                (by_key[arch, side, i, "adamw"], by_key[arch, side, i, "muon"])
                for side in role
                for i in range(24)
            ]
            for sample, phases in [
                ("raw", ("raw",)),
                ("balanced", ("balanced",)),
                ("common", ("raw", "balanced")),
            ]:
                take = [
                    p
                    for p in pairs
                    if all(r[s + "_eligible"] == "True" for s in phases for r in p)
                ]
                for phase in phases:
                    for method in ("slope", "ww"):
                        col = phase + "_" + method
                        a = [float(p[0][col]) for p in take]
                        m = [float(p[1][col]) for p in take]
                        diffs = [y - x for x, y in zip(a, m)]
                        yield dict(
                            size=rows[0]["size"],
                            arch=arch,
                            role=role,
                            sample=sample,
                            phase=phase,
                            method=method,
                            n=len(a),
                            adamw=mean(a),
                            muon=mean(m),
                            gap=mean(diffs),
                            median_gap=median(diffs),
                            muon_above=sum(d > 0 for d in diffs),
                            sd_adamw=stdev(a),
                            sd_muon=stdev(m),
                            layers=" ".join(p[0]["role"] + p[0]["layer"] for p in take),
                            muon_scored=sum(bool(p[1][phase + "_slope_rmse"]) for p in take),
                            muon_slope_lower_error=sum(
                                bool(p[1][phase + "_slope_rmse"])
                                and float(p[1][phase + "_slope_rmse"])
                                < float(p[1][phase + "_ww_rmse"])
                                for p in take
                            ),
                        )


def within_layers(rows):
    """Keep whole layers with both K and Q available on both sides of the comparison."""
    for arch in ("transformer", "gla"):
        data = {(int(r["layer"]), r["opt"], r["role"]): r for r in rows if r["arch"] == arch}
        layers = [
            i
            for i in range(24)
            if all(
                data[i, opt, role][phase + "_eligible"] == "True"
                for opt in ("adamw", "muon")
                for role in ("K", "Q")
                for phase in ("raw", "balanced")
            )
        ]
        for opt in ("adamw", "muon"):
            for phase in ("raw", "balanced"):
                col = phase + "_slope"
                dist = [
                    abs(float(data[i, opt, "K"][col]) - float(data[i, opt, "Q"][col]))
                    for i in layers
                ]
                yield dict(
                    size=rows[0]["size"],
                    arch=arch,
                    opt=opt,
                    phase=phase,
                    n=len(dist),
                    mean_abs_kq=mean(dist),
                    median_abs_kq=median(dist),
                    layers=" ".join(map(str, layers)),
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=HERE)
    p.add_argument("--sizes", nargs="+", default=["1b", "340m"])
    args = p.parse_args()
    out = []
    within = []
    for size in args.sizes:
        with (args.folder / f"layers_{size}.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 192 or any(r["size"] != size for r in rows):
            raise ValueError(f"Expected 192 matrices for {size}")
        out.extend(paired_rows(rows))
        within.extend(within_layers(rows))
    with (args.folder / "within_layer.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=within[0], lineterminator="\n")
        w.writeheader()
        w.writerows(within)
    with (args.folder / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out[0], lineterminator="\n")
        w.writeheader()
        for row in out:
            w.writerow(
                {k: format(v, ".9g") if isinstance(v, float) else v for k, v in row.items()}
            )
            if row["sample"] == "common":
                print(
                    "{size:4} {arch:11} {role} {n:2} {method:5} {phase:8}  AdamW {adamw:.3f}  Muon {muon:.3f}  gap {gap:+.3f}  Muon above {muon_above:2}  SD {sd_adamw:.3f} {sd_muon:.3f}".format(
                        **row
                    )
                )


if __name__ == "__main__":
    main()
