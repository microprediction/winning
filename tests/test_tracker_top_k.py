"""AbilityTracker.top_k / top_stability: P(among the k best) from the
tracker's belief, and how settled the shown top k is (#1098 slice 4)."""
import numpy as np
import pytest

from winning.ratings.tracker import AbilityTracker


def _tracker(seed=3, n=12, contests=40):
    rng = np.random.default_rng(seed)
    true = rng.normal(size=n)
    trk = AbilityTracker()
    ids = [f"e{i}" for i in range(n)]
    for c in range(contests):
        field = rng.choice(n, size=6, replace=False)
        perf = true[field] + rng.normal(size=6)
        trk.observe([ids[j] for j in field], float(c), order=list(np.argsort(-perf)))
    return trk, ids


def test_memberships_sum_to_k_and_lie_in_unit_interval():
    trk, ids = _tracker()
    for k in (1, 3, 6, 11):
        q = trk.top_k(ids, k)
        assert q.sum() == pytest.approx(k, abs=1e-6)
        assert np.all(q >= -1e-12) and np.all(q <= 1 + 1e-12)


def test_matches_monte_carlo_of_the_belief():
    trk, ids = _tracker()
    # the beliefs at one common time: an entity last seen earlier carries
    # its drift up to it, which rating() does not include
    t = max(trk.state[i].last_time for i in ids)
    m, v = trk._gather(ids, t)
    sd = np.sqrt(v)
    rng = np.random.default_rng(0)
    draws = m + sd * rng.standard_normal((200_000, len(ids)))
    rank = np.argsort(np.argsort(-draws, axis=1), axis=1)
    mc = (rank < 3).mean(axis=0)
    assert np.max(np.abs(trk.top_k(ids, 3) - mc)) < 4e-3      # ~3.5 MC sd at p = 1/2


def test_k1_with_performance_noise_is_predict():
    trk, ids = _tracker()
    t = max(trk.state[i].last_time for i in ids)
    np.testing.assert_allclose(trk.top_k(ids, 1, performance=True, points=257),
                               trk.predict(ids, t, points=257), atol=1e-6)


def test_performance_noise_flattens_the_answer():
    trk, ids = _tracker()
    ability, perf = trk.top_k(ids, 3), trk.top_k(ids, 3, performance=True)
    assert ability.max() > perf.max() and ability.min() < perf.min()


def test_stability_rises_with_evidence_and_is_bounded():
    few, ids = _tracker(contests=3)
    many, _ = _tracker(contests=150)
    s_few, s_many = few.top_stability(ids, 3), many.top_stability(ids, 3)
    assert 3 / len(ids) - 1e-9 <= s_few["stability"] < s_many["stability"] <= 1.0
    assert len(s_many["shown"]) == 3 and len(set(s_many["shown"])) == 3
    means = {i: many.rating(i)[0] for i in ids}
    assert set(s_many["shown"]) == set(sorted(ids, key=lambda i: -means[i])[:3])


def test_unseen_entities_join_at_the_prior():
    trk, ids = _tracker()
    q = trk.top_k(ids + ["new"], 3)
    assert q.sum() == pytest.approx(3, abs=1e-6) and 0 < q[-1] < 1


def test_refusals():
    trk, ids = _tracker()
    for k in (0, len(ids) + 1):
        with pytest.raises(ValueError, match="k must lie"):
            trk.top_k(ids, k)
    with pytest.raises(ValueError, match="repeats"):
        trk.top_k(["e0", "e0"], 1)
    with pytest.raises(ValueError, match="older than"):
        trk.top_k(ids, 2, t=-1.0)
    assert np.all(trk.top_k(ids[:3], 3) == 1.0)
