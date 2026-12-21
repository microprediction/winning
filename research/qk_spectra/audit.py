"""Compare the four 1B checkpoint runs with the original WW17 archive."""

import argparse
import csv
import hashlib
from pathlib import Path

if __package__:
    from .download import HERE, MODELS, verify_slice
    from .pretrained import estimator, spectrum
    from .run_log import run_batches
else:
    from download import HERE, MODELS, verify_slice
    from pretrained import estimator, spectrum
    from run_log import run_batches

import numpy as np

SLOPE_TOL = 1e-4


def compare(args):
    folder, survey, root, local, original = args
    key = original["key"]
    layer = local["layer"]
    path = folder / f"{key}_{int(layer):02}_{local['role'].lower()}.f32"
    raw = path.read_bytes()
    if verify_slice(path.name, raw, "1b") != local["sha256"]:
        raise ValueError(f"Weight bytes changed in {path.name}")
    w = np.frombuffer(raw, dtype="<f4").reshape(-1, 2048).astype(float)
    with np.load(survey / original["group"] / "spectra.npz", allow_pickle=False) as archive:
        x = archive[original["spectrum"]]
    if hashlib.sha256(x.tobytes()).hexdigest() != original["spectrum_sha256"]:
        raise ValueError(f"Archive digest mismatch for {original['matrix']}")
    if MODELS[key]["revision"] != original["revision"] or MODELS[key]["repo"] != original["repo"]:
        raise ValueError(f"Mismatched checkpoint for {key}")
    spec = spectrum(w)
    spec_error = np.max(abs(spec - x)) / x[-1]
    mle_error = abs(float(local["raw_ww"]) - float(original["ww_alpha"]))
    original_slope = float(original["slope_alpha"])
    slope_error = abs(float(local["raw_slope"]) - original_slope)
    if not np.isfinite([spec_error, mle_error, slope_error]).all():
        raise ValueError(f"Nonfinite audit comparison for {path.name}")
    changed = local["raw_eligible"] != original["paired"]
    slope_mismatch = slope_error > SLOPE_TOL
    replay = replay_error = replay_mismatch = ""
    if changed or slope_mismatch:
        f = estimator(root)(x, w.shape)
        replay = float(f["alpha"])
        replay_error = abs(replay - original_slope)
        if not np.isfinite(replay_error):
            raise ValueError(f"Nonfinite archive replay for {path.name}")
        replay_mismatch = replay_error > SLOPE_TOL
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
        spectrum_relative_max=spec_error,
        mle_abs_error=mle_error,
        original_slope=original_slope,
        slope_abs_error=slope_error,
        slope_mismatch=slope_mismatch,
        original_eligible=original["paired"],
        eligibility_mismatch=changed,
        archive_replay=replay,
        replay_abs_error=replay_error,
        replay_mismatch=replay_mismatch,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "survey", type=Path, help="ww17_spectra/results containing matrices.csv and shards/"
    )
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--layers", type=Path, default=HERE / "layers_1b.csv")
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    with args.layers.open() as f:
        local = list(csv.DictReader(f))
    with (args.survey / "matrices.csv").open() as f:
        original = {
            (r["key"], r["matrix"]): r
            for r in csv.DictReader(f)
            if r["role"] in ("Q", "K") and r["key"] in MODELS
        }
    keys = {(r["arch"], r["opt"], r["layer"], r["role"]) for r in local}
    if len(original) != 192 or len(local) != 192 or len(keys) != 192:
        raise ValueError("Expected 192 unique raw Q/K projections")
    jobs = []
    for r in local:
        key = r["arch"] + "-" + r["opt"]
        name = f"model.layers.{r['layer']}.attn.{r['role'].lower()}_proj.weight"
        jobs.append((args.folder, args.survey / "shards", args.root, r, original[key, name]))
    rows = run_batches(compare, jobs, args.out or args.folder / "audit_1b.csv", args.workers)
    for k in ("spectrum_relative_max", "mle_abs_error", "slope_abs_error"):
        print(k, "median", np.median([r[k] for r in rows]), "max", max(r[k] for r in rows))
    print("Eligibility mismatches", sum(r["eligibility_mismatch"] for r in rows))
    print(f"Slope errors above {SLOPE_TOL}", sum(r["slope_mismatch"] for r in rows))
    replays = [r for r in rows if r["archive_replay"] != ""]
    count = sum(r["replay_mismatch"] for r in replays)
    print(f"Replay errors above {SLOPE_TOL}", count, "of", len(replays))


if __name__ == "__main__":
    main()
