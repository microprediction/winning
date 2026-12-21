"""Balance stored projections in memory and compare both fits on the same spectra."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __package__:
    from .qk_control import estimator, mle
else:
    from qk_control import estimator, mle

import numpy as np
from scipy.linalg import eigvalsh
from scipy.linalg.blas import dsyrk

HERE = Path(__file__).resolve().parent
MODELS = json.loads((HERE / "models.json").read_text())


def norms(w, arch):
    """Frobenius norm of each admissible group of output rows."""
    power = np.einsum("ij,ij->i", w, w)
    if arch == "transformer":
        # Each 64-d head is split into two 32-d halves, as in FLA.
        power = power.reshape(-1, 2, 32).sum(axis=1)
    elif arch != "gla":
        raise ValueError(arch)
    return np.sqrt(power)


def balance(q, k, arch):
    if q.shape != k.shape or q.ndim != 2:
        raise ValueError("Expected same-shape Q and K projections")
    a, b = norms(q, arch), norms(k, arch)
    if not (np.isfinite(a).all() and np.isfinite(b).all() and a.min() > 0 and b.min() > 0):
        raise ValueError("Non-finite or zero group norm")
    d = np.sqrt(b / a)
    if arch == "transformer":
        d = np.tile(d, (1, 2)).ravel()
    return q * d[:, None], k / d[:, None], d


def rotate(w, x):
    t = len(x)
    a, b = np.split((x @ w.T).reshape(t, -1, 64).transpose(1, 0, 2), 2, axis=-1)
    angles = np.outer(np.arange(t), 10000.0 ** (-np.arange(0, 64, 2) / 64))
    c, s = np.cos(angles), np.sin(angles)
    return np.concatenate([a * c - b * s, a * s + b * c], axis=-1)


def probe(q, k, arch, seed):
    """Random local inputs. GLA's gate and values are held fixed across the two runs."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((16, q.shape[1]))
    if arch == "transformer":
        return rotate(q, x) @ rotate(k, x).swapaxes(-1, -2) / 8
    if arch != "gla":
        raise ValueError(arch)
    z = (x @ q.T).reshape(len(x), 4, -1)
    keys = (x @ k.T).reshape(z.shape)
    gates = rng.uniform(0.6, 1.0, size=z.shape)
    values = rng.normal(size=(len(x), 4, 8))
    state = np.zeros((4, z.shape[-1], 8))
    out = []
    for qt, kt, g, v in zip(z, keys, gates, values):
        state = g[:, :, None] * state + kt[:, :, None] * v[:, None, :]
        out.append(np.einsum("hi,hij->hj", qt, state) / np.sqrt(z.shape[-1]))
    return np.array(out)


def spectrum(w):
    """The smaller Gram matrix in double precision, following the WW17 survey."""
    if w.shape[0] > w.shape[1]:
        w = w.T
    gram = dsyrk(1.0, w, lower=1)
    x = eigvalsh(gram, lower=True, driver="evd", overwrite_a=True)
    if x[0] < -1.0e-10 * x[-1] or x[-1] <= 0 or not np.isfinite(x).all():
        raise ValueError("Invalid Gram spectrum")
    return x.clip(min=0)


def fit_spectrum(w, fit):
    x = spectrum(w)
    y = x[x > x[-1] * 1.0e-12]
    if len(y) < 20:
        raise ValueError("This comparison requires WWFit's large-sample branch")
    a, xmin = mle(y, with_cutoff=True)
    f = fit(x, w.shape)
    b = f["alpha"]
    cutoff = max(f["tail_onset"], f["bulk_mean"] * (1 + np.sqrt(f["q"])) ** 2)
    h = int((y >= cutoff).sum())
    eligible = bool(
        np.isfinite([a, b]).all()
        and a > 1
        and b > 1
        and f["converged"]
        and f["posterior_k"] >= 1
        and h >= 10
    )
    # WW17 descriptive error on a common upper tail without refitting.
    c = max(cutoff, xmin)
    tail = y[y >= c]
    n = len(tail)

    def rmse(alpha):
        if n < 10 or not eligible:
            return None
        log_s = np.log((np.arange(n)[::-1] + 0.5) / n)
        return np.sqrt(np.mean(((1 - alpha) * np.log(tail / c) - log_s) ** 2))

    return dict(
        trace=x.sum(),
        largest=x[-1],
        rank=len(y),
        ww=a,
        slope=b,
        converged=f["converged"],
        at_bound=f["alpha_at_bound"],
        k=f["posterior_k"],
        h=h,
        eligible=eligible,
        common_n=n,
        ww_rmse=rmse(a),
        slope_rmse=rmse(b),
    )


def one_layer(args):
    folder, root, model, i = args
    arch, opt = model.split("-")[0], model.split("-")[-1]
    size = "340m" if "-340m-" in model else "1b"
    width = 1024 if size == "340m" else 2048
    rows = width if arch == "transformer" else width // 2
    fit = estimator(root)

    def read(side):
        path = folder / f"{model}_{i:02}_{side}.f32"
        buf = path.read_bytes()
        return (
            np.frombuffer(buf, dtype="<f4").reshape(rows, width).astype(np.float64),
            hashlib.sha256(buf).hexdigest(),
        )

    (q, qhash), (k, khash) = read("q"), read("k")
    qb, kb, d = balance(q, k, arch)
    diff = np.max(np.abs(norms(qb, arch) / norms(kb, arch) - 1))
    before = probe(q, k, arch, 10000 + i)
    after = probe(qb, kb, arch, 10000 + i)
    err = np.max(np.abs(before - after))
    rel = err / np.max(np.abs(before))
    if not (diff < 1e-11 and rel < 1e-11):
        raise ArithmeticError((model, i, diff, err, rel))
    result = []
    for side, raw, new, digest in [("K", k, kb, khash), ("Q", q, qb, qhash)]:
        row = dict(
            size=size,
            arch=arch,
            opt=opt,
            layer=i,
            role=side,
            sha256=digest,
            d_min=d.min(),
            d_max=d.max(),
            rms_log_d=np.sqrt(np.mean(np.log(d) ** 2)),
            norm_error=diff,
            probe_abs=err,
            probe_rel=rel,
        )
        for phase, mat in [("raw", raw), ("balanced", new)]:
            row.update({phase + "_" + key: value for key, value in fit_spectrum(mat, fit).items()})
        result.append(row)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", required=True, type=Path, help="WeightWatcher checkout")
    ap.add_argument("--size", choices=["340m", "1b"], default="1b")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    models = [m for m in MODELS if ("-340m-" in m) == (args.size == "340m")]
    jobs = [(args.folder, args.root, m, i) for i in range(24) for m in models]
    out = args.out or HERE / f"layers_{args.size}.csv"
    with ProcessPoolExecutor(args.workers) as pool, out.open("w", newline="") as h:
        for ix, rows in enumerate(pool.map(one_layer, jobs)):
            if ix == 0:
                writer = csv.DictWriter(h, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            h.flush()
            print(ix + 1, len(jobs), jobs[ix][2:], flush=True)


if __name__ == "__main__":
    main()
