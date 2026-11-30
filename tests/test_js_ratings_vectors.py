"""The browser ratings port (docs/js/winning/ratings.mjs) is checked against
js/ratings/test_vectors.json. Those vectors are only worth anything while
they still describe the python reference: regenerate them here and compare,
at a tolerance well inside the port's own, so a change to winning.ratings
that the port does not follow fails in python CI rather than going unseen
(CONTRIBUTING: a change to the reference is not finished until the ports
follow it or the divergence is recorded). Issue #1098."""
import importlib.util
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
GEN = ROOT / "js" / "ratings" / "gen_test_vectors.py"
VEC = ROOT / "js" / "ratings" / "test_vectors.json"


def _walk(a, b, path=""):
    if isinstance(a, dict):
        assert set(a) == set(b), f"{path}: keys {sorted(set(a) ^ set(b))}"
        for k in a:
            yield from _walk(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), f"{path}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            yield from _walk(x, y, f"{path}[{i}]")
    else:
        yield path, a, b


def test_committed_vectors_still_describe_the_reference():
    spec = importlib.util.spec_from_file_location("gen_js_ratings", GEN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fresh = json.loads(json.dumps(mod.build()))
    committed = json.loads(VEC.read_text())
    n = 0
    for path, a, b in _walk(fresh, committed):
        n += 1
        if isinstance(a, float) or isinstance(b, float):
            assert np.isclose(a, b, rtol=1e-9, atol=1e-12) or a == b, f"{path}: {a} != {b}"
        else:
            assert a == b, f"{path}: {a!r} != {b!r}"
    assert n > 1000
