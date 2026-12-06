"""Summarize the committed experiment CSVs; --check enforces its success criteria."""

import argparse
import csv
import json
from pathlib import Path
import statistics


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def summarize(directory, check=False):
    training = read(directory / "training.csv")
    optima = read(directory / "optima.csv")
    restrictions = read(directory / "restrictions.csv")
    methods = list(dict.fromkeys(row["method"] for row in training))
    families = list(dict.fromkeys(row["family"] for row in training))
    metadata = json.loads((directory / "metadata.json").read_text())
    budget = metadata["parameters"]["steps"]
    print(f"Recovery: preferred candidate reaches half its teacher share; {budget}-step budget.")
    print("| Head | Method | Recovered | Median steps among recovered | Mean final reverse KL |")
    print("|---|---|---:|---:|---:|")
    for family in families:
        for method in methods:
            rows = [row for row in training if row["family"] == family and row["method"] == method]
            steps = [int(row["recovery_step"]) for row in rows if row["recovery_step"]]
            median = f"{statistics.median(steps):g}" if steps else "—"
            risk = statistics.mean(float(row["reverse_kl"]) for row in rows)
            print(f"| {family} | {method} | {len(steps)}/{len(rows)} | {median} | {risk:.6g} |")
    print("\nTarget preservation:")
    for method in methods:
        rows = [row for row in optima if row["method"] == method]
        gradient = max(float(row["target_gradient"]) for row in rows)
        bias = max(float(row["fitted_share_error"]) for row in rows)
        print(f"{method}: max gradient at teacher {gradient:.3g}; max fitted-share error {bias:.3g}")
    print("\nHeld-out menus: mean exact KL from oracle restriction to fitted restriction.")
    print("| Model | Mean KL (nats/menu) | Mean simulated log-score gap |")
    print("|---|---:|---:|")
    risks = {}
    for family in dict.fromkeys(row["family"] for row in restrictions):
        rows = [row for row in restrictions if row["family"] == family]
        risks[family] = statistics.mean(float(row["restriction_kl"]) for row in rows)
        simulated = statistics.mean(float(row["sampled_log_score_gap"]) for row in rows)
        print(f"| {family} | {risks[family]:.6g} | {simulated:.6g} |")
    if not check:
        return
    # These criteria concern the controlled mechanism, not LLM performance.
    for row in optima:
        if row["method"] != "naive_rerace":
            assert float(row["target_gradient"]) < 1e-7, row
            assert float(row["fitted_share_error"]) < 1e-6, row
    for row in training:
        # Gumbel's multiway fork has retained misses; the recovery claim
        # checked here concerns the proposed Gaussian extensions only.
        gaussian_fork = (row["family"] != "gumbel"
                         and row["method"] in ("conditional_fork", "calibrated_rerace"))
        if gaussian_fork or row["method"] == "forward_kl":
            assert row["recovery_step"], row
        if row["method"] == "reverse_kl" and float(row["epsilon"]) <= 1e-8:
            assert not row["recovery_step"], row
    assert max(float(row["full_share_error"]) for row in restrictions) < 1e-7
    assert risks["factor_normal"] < 1e-10
    assert risks["estimated_factor_512"] < risks["gumbel"]
    print("\nPASS: Gaussian fork recovery, teacher preservation, and restriction checks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path(__file__).parent / "results")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    summarize(args.directory, args.check)
