"""Small falsification tests. No checkpoints, network, torch or WeightWatcher."""

import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from research.qk_spectra import pretrained as qk
from research.qk_spectra import audit, download, run_log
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


@pytest.mark.parametrize("heads", [2, 16, 32])
def test_each_rotary_plane_gets_its_own_heads_scale(heads):
    # Give every pair a distinct known scale. No dependence on the norms helper.
    expected = np.arange(1, heads * 32 + 1, dtype=float).reshape(heads, 32)
    q = np.ones((heads * 64, 1))
    k = np.empty_like(q)
    for h in range(heads):
        for j in range(32):
            k[[64 * h + j, 64 * h + 32 + j]] = expected[h, j] ** 2
    _, _, d = qk.balance(q, k, "transformer")
    np.testing.assert_allclose(d.reshape(heads, 64)[:, :32], expected)
    np.testing.assert_allclose(d.reshape(heads, 64)[:, 32:], expected)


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


def test_bad_slice_rejected_by_downloader_and_fitter(tmp_path, monkeypatch):
    model = "gla-340m-adamw"
    name = f"{model}_00_q.f32"
    bad = bytes(512 * 1024 * 4)
    monkeypatch.setattr(download, "fetch", lambda *args: bad)
    with pytest.raises(ValueError, match="slice digest"):
        download.save_one((tmp_path, model, 0, "q", ("unused", 0, len(bad))))
    assert not (tmp_path / name).exists()
    (tmp_path / name).write_bytes(bad)
    with pytest.raises(ValueError, match="slice digest"):
        qk.one_layer((tmp_path, tmp_path, model, 0))


@pytest.mark.parametrize("size", ["1b", "340m"])
def test_reference_pinned_independently_of_layer_csv(tmp_path, monkeypatch, size):
    digests = download.pinned_digests(size)
    assert len(digests) == 192
    path = DATA / f"layers_{size}.csv"
    digest = next(iter(digests.values()))
    (tmp_path / path.name).write_text(path.read_text().replace(digest, "0" * 64))
    monkeypatch.setattr(download, "HERE", tmp_path)
    with pytest.raises(ValueError, match="digest reference"):
        download.pinned_digests.__wrapped__(size)


def test_run_log_survives_failure_and_rerun(tmp_path, monkeypatch):
    monkeypatch.setattr(run_log, "ProcessPoolExecutor", ThreadPoolExecutor)
    out = tmp_path / "layers.csv"

    def worker(i):
        if i == 1:
            raise ValueError("failed second batch")
        return [{"job": i, "role": role} for role in ("Q", "K")]

    with pytest.raises(ValueError, match="failed second"):
        run_log.run_batches(worker, [0, 1], out, 1)
    assert not out.exists()
    (log,) = tmp_path.glob("*.raw.csv")
    original = log.read_bytes()
    assert original == b"job,role\n0,Q\n0,K\n"
    run_log.run_batches(worker, [3, 2], out, 2)
    assert out.read_bytes() == b"job,role\n3,Q\n3,K\n2,Q\n2,K\n"
    assert len(list(tmp_path.glob("*.raw.csv"))) == 2
    assert log.read_bytes() == original
    with pytest.raises(FileExistsError):
        run_log.run_batches(worker, [0], out, 1)
    assert out.read_bytes().startswith(b"job,role\n3,Q\n")


def test_audit_separates_slope_eligibility_and_replay():
    with (DATA / "layers_1b.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (DATA / "audit_1b.csv").open() as f:
        checks = list(csv.DictReader(f))
    assert len(rows) == len(checks) == 192
    for row, check in zip(rows, checks):
        assert (row["arch"] + "-" + row["opt"], row["layer"], row["role"]) == (
            check["key"],
            check["layer"],
            check["role"],
        )
        slope = float(check["original_slope"])
        local_slope = float(row["raw_slope"])
        assert float(check["local_slope"]) == local_slope
        assert check["local_eligible"] == row["raw_eligible"]
        assert check["balanced_eligible"] == row["balanced_eligible"]
        delta = abs(local_slope - slope)
        change = row["raw_eligible"] != check["original_eligible"]
        assert float(check["slope_abs_error"]) == pytest.approx(delta, abs=1e-14)
        assert check["slope_mismatch"] == str(delta > audit.SLOPE_TOL)
        assert check["eligibility_mismatch"] == str(change)
        for col, prefix, ref in (
            ("archive_replay", "", slope),
            ("local_replay", "local_", local_slope),
        ):
            err_col = prefix + "replay_abs_error"
            mismatch = prefix + "replay_mismatch"
            if change or delta > audit.SLOPE_TOL:
                err = abs(float(check[col]) - ref)
                assert float(check[err_col]) == pytest.approx(err, abs=1e-14)
                assert check[mismatch] == str(err > audit.SLOPE_TOL)
            else:
                assert check[col] == check[err_col] == check[mismatch] == ""
    assert sum(r["slope_mismatch"] == "True" for r in checks) == 6
    assert sum(r["eligibility_mismatch"] == "True" for r in checks) == 1
    assert sum(r["replay_mismatch"] == "True" for r in checks) == 1
    assert sum(r["local_replay_mismatch"] == "True" for r in checks) == 0

    # Replacing the raw estimates and flags must preserve the headline comparison.
    archived = [
        dict(r, raw_slope=c["original_slope"], raw_eligible=c["original_eligible"])
        for r, c in zip(rows, checks)
    ]
    for local, archive in zip(paired_rows(rows), paired_rows(archived)):
        if (local["arch"], local["role"], local["method"]) == ("transformer", "KQ", "slope"):
            if local["sample"] == "raw":
                assert (local["n"], archive["n"]) == (42, 41)
                assert set(local["layers"].split()) - set(archive["layers"].split()) == {"Q16"}
            elif local["sample"] == "common":
                assert local["n"] == 38 and "Q16" not in local["layers"].split()
        if local["sample"] == "common" and local["role"] == "KQ" and local["method"] == "slope":
            assert local["layers"] == archive["layers"]
            assert round(local["gap"], 3) == round(archive["gap"], 3)
