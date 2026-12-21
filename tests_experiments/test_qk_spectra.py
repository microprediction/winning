"""Small falsification tests. No checkpoints, network, torch or WeightWatcher."""

import csv
from pathlib import Path

import numpy as np
import pytest

from research.qk_spectra import pretrained as qk
from research.qk_spectra.summary import paired_rows

DATA = Path(__file__).resolve().parents[1] / "research" / "qk_spectra"


@pytest.mark.parametrize("arch", ["transformer", "gla"])
def test_same_function_and_unique_positive_balance(arch):
    rng = np.random.default_rng(81)
    q, k = rng.normal(size=(2, 128, 192))
    d = np.exp(rng.normal(size=128))
    if arch == "transformer":
        d = np.tile(d[:64].reshape(2, 32), (1, 2)).ravel()
    # A deliberately unbalanced point on the same orbit.
    u, v = q * d[:, None], k / d[:, None]
    a, b, scale = qk.balance(u, v, arch)
    assert np.max(abs(scale - 1)) > 0.5
    np.testing.assert_allclose(qk.norms(a, arch), qk.norms(b, arch), rtol=1e-12)
    np.testing.assert_allclose(
        qk.probe(a, b, arch, 4), qk.probe(u, v, arch, 4), rtol=1e-11, atol=1e-10
    )
    c, e, _ = qk.balance(q, k, arch)
    np.testing.assert_allclose(a, c, rtol=1e-12)
    np.testing.assert_allclose(b, e, rtol=1e-12)
    np.testing.assert_allclose(qk.balance(a, b, arch)[2], 1.0, atol=1e-12)
    # Scaling only Q should be detected.
    assert np.max(abs(qk.probe(a, v, arch, 4) - qk.probe(u, v, arch, 4))) > 1e-3


def test_rotary_layout_matters():
    rng = np.random.default_rng(7)
    q, k = rng.normal(size=(2, 64, 67))
    d = np.repeat(np.exp(rng.normal(size=32)), 2)
    base = qk.probe(q, k, "transformer", 8)
    wrong = qk.probe(q * d[:, None], k / d[:, None], "transformer", 8)
    assert np.max(abs(wrong - base)) > 1e-3
    np.testing.assert_allclose(
        np.diagonal(wrong, axis1=-2, axis2=-1), np.diagonal(base, axis1=-2, axis2=-1), atol=1e-10
    )


def test_degenerate_groups_and_gram():
    x = np.random.default_rng(12).normal(size=(32, 48))
    y = x.copy()
    y[0] = 0
    with pytest.raises(ValueError):
        qk.balance(x, y, "gla")
    np.testing.assert_allclose(
        qk.spectrum(x), np.linalg.svd(x, compute_uv=False)[::-1] ** 2, rtol=1e-11
    )


def test_fitted_bulk_edge_and_convergence_filter():
    w = np.diag(np.arange(1.0, 33.0))

    def fits(edge, success=True, k=1):
        def mock(x, shape):
            return {
                "alpha": 2.0,
                "bulk_mean": edge / 4,
                "q": 1.0,
                "tail_onset": 1.0,
                "posterior_k": k,
                "converged": success,
                "alpha_at_bound": False,
            }

        return qk.fit_spectrum(w, mock)

    assert fits(23**2)["h"] == 10
    assert fits(23**2)["eligible"]
    assert not fits(24**2)["eligible"]
    assert not fits(23**2, False)["eligible"]
    assert not fits(23**2, k=0)["eligible"]


@pytest.mark.parametrize("size", ["1b", "340m"])
def test_committed_tables_use_identical_paths(size):
    with (DATA / f"layers_{size}.csv").open() as h:
        rows = list(csv.DictReader(h))
    assert len(rows) == len({r["sha256"] for r in rows}) == 192
    assert max(float(row["probe_rel"]) for row in rows) < 1e-11
    assert max(float(row["norm_error"]) for row in rows) < 1e-11
    computed = list(paired_rows(rows))
    with (DATA / "summary.csv").open() as h:
        expected = [r for r in csv.DictReader(h) if r["size"] == size]
    assert len(expected) == len(computed) == 48
    for r, saved in zip(computed, expected):
        for key, value in r.items():
            if isinstance(value, float):
                assert float(saved[key]) == pytest.approx(value, abs=1e-8)
            else:
                assert saved[key] == str(value)
        if r["sample"] == "common":
            valid = {side + str(i) for side in r["role"] for i in range(24)}
            for row in rows:
                if row["arch"] == r["arch"] and row["role"] in r["role"]:
                    if "False" in (row["raw_eligible"], row["balanced_eligible"]):
                        valid.discard(row["role"] + row["layer"])
            assert set(r["layers"].split()) == valid


def test_stricter_within_layer_sample():
    from research.qk_spectra.summary import within_layers

    with (DATA / "within_layer.csv").open() as h:
        stored = list(csv.DictReader(h))
    for size in ("1b", "340m"):
        with (DATA / f"layers_{size}.csv").open() as h:
            rows = list(csv.DictReader(h))
        actual = list(within_layers(rows))
        assert len(actual) == 8
        for row in actual:
            (expected,) = [
                r for r in stored if all(r[k] == row[k] for k in ("arch", "size", "opt", "phase"))
            ]
            assert int(expected["n"]) == row["n"]
            assert expected["layers"] == row["layers"]
            for col in ("mean_abs_kq", "median_abs_kq"):
                assert float(expected[col]) == pytest.approx(row[col])
