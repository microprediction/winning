"""AbilityTracker per-event performance noise: observe(..., beta2=) and
predict(..., beta2=), the mechanism for weighing observations of different
reliability (judge classes) in one filter (#1098)."""
import numpy as np
import pytest

from winning.ratings.tracker import AbilityTracker, walk_forward


def _contests(seed=5, n=10, count=30, noisy_every=0, noise=4.0):
    rng = np.random.default_rng(seed)
    true = rng.normal(size=n)
    out = []
    for c in range(count):
        field = rng.choice(n, size=6, replace=False)
        b2 = noise if noisy_every and c % noisy_every == 0 else 1.0
        perf = true[field] + np.sqrt(b2) * rng.normal(size=6)
        rec = {"runners": [f"e{j}" for j in field], "t": float(c),
               "order": [int(i) for i in np.argsort(-perf)],
               "scores": [float(x) for x in perf.max() - perf]}
        if noisy_every:
            rec["beta2"] = b2
        out.append(rec)
    return out, true


def _state(trk):
    return {i: (s.mean, s.var, s.last_time) for i, s in trk.state.items()}


@pytest.mark.parametrize("kind", ["order", "scores"])
def test_omitted_or_equal_noise_is_the_unchanged_filter(kind):
    contests, _ = _contests()
    a, b, c = AbilityTracker(beta2=1.5), AbilityTracker(beta2=1.5), AbilityTracker(beta2=1.5)
    for x in contests:
        a.observe(x["runners"], x["t"], **{kind: x[kind]})
        b.observe(x["runners"], x["t"], beta2=None, **{kind: x[kind]})
        c.observe(x["runners"], x["t"], beta2=1.5, **{kind: x[kind]})
    assert _state(a) == _state(b) == _state(c)
    assert a.evidence == b.evidence == c.evidence


@pytest.mark.parametrize("kind", ["order", "scores"])
def test_event_noise_is_the_tracker_noise_for_that_event(kind):
    # one event at noise 3 equals a tracker built with beta2 = 3 for it,
    # from the same prior state: means, variances and evidence
    contests, _ = _contests()
    warm = contests[:10]
    a, b = AbilityTracker(), AbilityTracker(beta2=3.0)
    for x in warm:
        a.observe(x["runners"], x["t"], order=x["order"])
        b.observe(x["runners"], x["t"], order=x["order"], beta2=1.0)
    ea, eb = a.evidence, b.evidence
    x = contests[10]
    a.observe(x["runners"], x["t"], beta2=3.0, **{kind: x[kind]})
    b.observe(x["runners"], x["t"], **{kind: x[kind]})
    for i in x["runners"]:
        assert a.rating(i) == pytest.approx(b.rating(i), rel=1e-12, abs=1e-14)
    assert a.evidence - ea == pytest.approx(b.evidence - eb, rel=1e-12)


@pytest.mark.parametrize("kind", ["order", "scores"])
def test_larger_noise_moves_the_belief_less(kind):
    x = _contests()[0][0]
    moves = []
    for b2 in (0.5, 1.0, 2.0, 8.0):
        trk = AbilityTracker()
        trk.observe(x["runners"], 0.0, beta2=b2, **{kind: x[kind]})
        moves.append(sum(abs(trk.rating(i)[0]) for i in x["runners"]))
    assert all(p > q for p, q in zip(moves, moves[1:])), moves


def test_predict_prices_the_event_noise():
    contests, _ = _contests()
    a, b = AbilityTracker(), AbilityTracker(beta2=2.5)
    for x in contests:
        a.observe(x["runners"], x["t"], order=x["order"], beta2=2.5)
        b.observe(x["runners"], x["t"], order=x["order"])
    ids = contests[-1]["runners"]
    np.testing.assert_allclose(a.predict(ids, 40.0, beta2=2.5), b.predict(ids, 40.0), atol=1e-12)
    assert not np.allclose(a.predict(ids, 40.0), a.predict(ids, 40.0, beta2=2.5))


def test_the_true_class_noises_win_on_evidence():
    # two judge classes, one four times noisier: the filter told the truth
    # beats the filter given one shared noise, on its own marginal likelihood
    contests, _ = _contests(count=120, noisy_every=2)
    told, shared = AbilityTracker(), AbilityTracker(beta2=2.5)
    for x in contests:
        told.observe(x["runners"], x["t"], order=x["order"], beta2=x["beta2"])
        shared.observe(x["runners"], x["t"], order=x["order"])
    assert told.evidence > shared.evidence + 2.0


def test_walk_forward_reads_a_contest_beta2():
    contests, _ = _contests(count=40, noisy_every=2)
    with_noise = walk_forward(contests, warmup=10, market_arm=False)
    stripped = [{k: v for k, v in c.items() if k != "beta2"} for c in contests]
    without = walk_forward(stripped, warmup=10, market_arm=False)
    assert with_noise["evidence"] != without["evidence"]
    trk = AbilityTracker()
    for c in contests:
        trk.observe(c["runners"], c["t"], scores=c["scores"], beta2=c["beta2"])
    assert with_noise["evidence"] == pytest.approx(trk.evidence, rel=1e-12)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), [1.0, 2.0], True])
def test_bad_event_noise_is_refused_before_state_moves(bad):
    trk = AbilityTracker()
    with pytest.raises(ValueError, match="beta2 must be"):
        trk.observe(["a", "b"], 0.0, order=[0, 1], beta2=bad)
    assert trk.state == {} and trk.evidence == 0.0
    with pytest.raises(ValueError, match="beta2 must be"):
        trk.predict(["a", "b"], 0.0, beta2=bad)
