"""Compare the four 1B checkpoint runs with the original WW17 archive."""

import csv
from pathlib import Path
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor


from pretrained import HERE, MODELS, estimator, spectrum
import numpy as np


def compare(args):
    folder, survey, root, local, original = args
    key = original["key"]
    layer = local["layer"]
    path = folder / f"{key}_{int(layer):02}_{local['role'].lower()}.f32"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != local["sha256"]:
        raise ValueError(f"Weight bytes changed in {path.name}")
    w = np.frombuffer(raw, dtype="<f4").reshape(-1, 2048).astype(float)
    with np.load(survey / original["group"] / "spectra.npz", allow_pickle=False) as archive:
        x = archive[original["spectrum"]]
    if hashlib.sha256(x.tobytes()).hexdigest() != original["spectrum_sha256"]:
        raise ValueError(f"Archive digest mismatch for {original['matrix']}")
    if MODELS[key]["revision"] != original["revision"] or MODELS[key]["repo"] != original["repo"]:
        raise ValueError(f"Mismatched checkpoint for {key}")
    spec = spectrum(w)
    slope_error = abs(float(local["raw_slope"]) - float(original["slope_alpha"]))
    changed = local["raw_eligible"] != original["paired"]
    replay = ""
    if changed or slope_error > 1e-4:
        f = estimator(root)(x, w.shape)
        replay = f["alpha"]
        print(
            key,
            layer,
            local["role"],
            original["slope_alpha"],
            replay,
            local["raw_slope"],
            original["slope_status"],
            f["converged"],
            local["raw_converged"],
            flush=True,
        )
    return dict(
        key=key,
        layer=layer,
        role=local["role"],
        spectrum_relative_max=np.max(abs(spec - x)) / x[-1],
        mle_abs_error=abs(float(local["raw_ww"]) - float(original["ww_alpha"])),
        slope_abs_error=slope_error,
        original_eligible=original["paired"],
        mismatch=changed,
        archive_replay=replay,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "survey", type=Path, help="ww17_spectra/results containing matrices.csv and shards/"
    )
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    with (HERE / "layers_1b.csv").open() as f:
        local = list(csv.DictReader(f))
    with (args.survey / "matrices.csv").open() as f:
        original = {
            (r["key"], r["matrix"]): r
            for r in csv.DictReader(f)
            if r["role"] in ("Q", "K") and r["key"] in MODELS
        }
    if len(original) != 192 or len(local) != 192:
        raise ValueError("Expected 192 raw Q/K projections")
    jobs = []
    for r in local:
        key = r["arch"] + "-" + r["opt"]
        name = f"model.layers.{r['layer']}.attn.{r['role'].lower()}_proj.weight"
        jobs.append((args.folder, args.survey / "shards", args.root, r, original[key, name]))
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(compare, jobs))
    for k in ("spectrum_relative_max", "mle_abs_error", "slope_abs_error"):
        print(k, "median", np.median([r[k] for r in rows]), "max", max(r[k] for r in rows))
    print("Eligibility mismatches", sum(r["mismatch"] for r in rows))
    with (HERE / "audit_1b.csv").open("w", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
