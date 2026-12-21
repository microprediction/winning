"""A function-preserving Q/K negative control for WeightWatcher's Sharp MP.

Run with Python 3, numpy, scipy, and a local checkout of
https://github.com/CalculatedContent/WeightWatcher at
8a82ea0e8c9e46c3f347499b74e16080ef19e474. Only the two CPU source files
weightwatcher/WW_sharp_mp.py and weightwatcher/WW_fit_backends.py are
needed under --root. No pretrained weights or training data are used.

python qk_control.py --root /path/to/WeightWatcher --workers 4
python qk_control.py --root /path/to/WeightWatcher --zoom --out qk_zoom.csv
"""

import os

import argparse
import csv
import sys
import types
import importlib
import hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

# Limit BLAS per worker for scripts, without changing a test runner's environment.
if not __package__:
    os.environ.update(
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        BLIS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )

import numpy as np  # noqa: E402


@lru_cache(None)
def estimator(root):
    package = types.ModuleType("ww_cpu")
    folder = Path(root).resolve() / "weightwatcher"
    expected = {
        "WW_sharp_mp.py": "f9a896e1c4d69fa76cea12cbcc9d87314914d0d5d19ee2e1d79b72b125e4bdc9",
        "WW_fit_backends.py": "0719907c56091f8ae3b1c0c77f21a8859ce9e85d4c26da95c2068e4f25ea432a",
    }
    for name, digest in expected.items():
        if (
            hashlib.sha256((folder / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            != digest
        ):
            raise ValueError(f"Use the pinned WeightWatcher source for {name}")
    package.__path__ = [str(folder)]
    sys.modules["ww_cpu"] = package
    return importlib.import_module("ww_cpu.WW_sharp_mp").fit_sharp_mp


def mle(x, with_cutoff=False):
    """Same continuous MLE and cutoff search as WWFit.fit_power_law_standard."""
    x = np.sort(x[x > 0])
    logs = np.log(x)
    best, ans, cutoff = np.inf, np.nan, np.nan
    for i, xmin in enumerate(x[:-1]):
        n = len(x) - i
        a = 1 + n / (logs[i:].sum() - n * logs[i])
        d = np.max(np.abs(1 - (x[i:] / xmin) ** (1 - a) - np.arange(n) / n))
        if d < best:
            best, ans, cutoff = d, a, xmin
    return (ans, cutoff) if with_cutoff else ans


def logits(X, wq, wk):
    # Standard attention, row-vector projections, 64 coordinates/head.
    # Apply RoPE with adjacent pairs. No Q/K normalization.
    pos = np.arange(len(X))
    angle = np.outer(pos, 10000.0 ** (-np.arange(0, 64, 2) / 64))
    co, si = np.cos(angle), np.sin(angle)

    def project(W):
        u = (X @ W).reshape(len(X), -1, 32, 2).transpose(1, 0, 2, 3)
        a, b = u[..., 0], u[..., 1]
        return np.stack((a * co - b * si, a * si + b * co), axis=-1).reshape(
            W.shape[1] // 64, len(X), 64
        )

    return project(wq) @ project(wk).swapaxes(-1, -2) / 8


def run_one(args):
    seed, n, root, zoom = args
    fit = estimator(root)
    rng = np.random.default_rng(seed)
    Q, K = [rng.standard_normal((n, n)) / np.sqrt(n) for _ in range(2)]
    z = np.repeat(rng.standard_normal(n // 2), 2)
    X = rng.standard_normal((32, n))
    base = logits(X, Q, K)
    rows = []
    grid = (1.0, 1.1, 1.2, 1.3, 1.4, 1.5) if zoom else (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
    for sd in grid:
        d = np.exp(sd * z / 2)  # sd is the log variance SD, not log scale SD
        q, k = Q * d, K / d
        err = np.max(np.abs(logits(X, q, k) - base))
        if not err < 1e-10:
            raise ArithmeticError(err)
        for name, W in [("Q", q), ("K", k)]:
            lam = np.linalg.svd(W, compute_uv=False) ** 2
            f = fit(lam, W.shape)
            rows.append(
                dict(
                    seed=seed,
                    n=n,
                    side=name,
                    logvar_sd=sd,
                    max_logit_error=err,
                    scale_condition=d.max() / d.min(),
                    mle=mle(lam),
                    **{
                        a: f[a]
                        for a in (
                            "alpha",
                            "converged",
                            "posterior_k",
                            "tail_ks",
                            "alpha_at_bound",
                            "q",
                            "tail_onset",
                            "cdf_rmse",
                            "score",
                        )
                    },
                )
            )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument(
        "--zoom",
        action="store_true",
        help="Use the finer grid and independent seeds starting at 1000",
    )
    p.add_argument("--out", default=None)
    args = p.parse_args()
    if args.n <= 0 or args.n % 64 != 0 or args.seeds < 1:
        p.error("Require a positive multiple of 64 and positive seed count")
    for file in ("WW_fit_backends.py", "WW_sharp_mp.py"):
        raw = (Path(args.root) / "weightwatcher" / file).read_bytes()
        print(file, hashlib.sha256(raw).hexdigest(), flush=True)
    jobs = [(i + 1000 * int(args.zoom), args.n, args.root, args.zoom) for i in range(args.seeds)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for sub in pool.map(run_one, jobs) for r in sub]
    with open(
        args.out or ("qk_zoom.csv" if args.zoom else "qk_results.csv"), "w", newline=""
    ) as h:
        writer = csv.DictWriter(h, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Largest absolute change in a logit", max(r["max_logit_error"] for r in rows))
    print(
        "sd  converged/all  median_alpha_all  median_alpha_converged  median_mle  closer_to_2/all  median_posterior_k  median_KS"
    )
    for sd in sorted(set(r["logvar_sd"] for r in rows)):
        sub = [r for r in rows if r["logvar_sd"] == sd]
        v = np.array([r["alpha"] for r in sub])
        old = np.array([r["mle"] for r in sub])
        ok = np.array([r["converged"] for r in sub])
        print(
            sd,
            f"{ok.sum()}/{len(sub)}",
            np.median(v),
            np.median(v[ok]) if ok.any() else None,
            np.median(old),
            np.mean(abs(v - 2) < abs(old - 2)),
            np.median([r["posterior_k"] for r in sub]),
            np.nanmedian([r["tail_ks"] for r in sub]),
        )


if __name__ == "__main__":
    main()
