"""Numerical anchors for the fork-distillation research experiment."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import minimize
from scipy.special import expit

from winning import race_probabilities


PATH = (Path(__file__).resolve().parents[1]
        / "research/fork_distillation/experiment.py")
SPEC = importlib.util.spec_from_file_location("fork_distillation_experiment", PATH)
experiment = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(experiment)


@pytest.fixture
def case():
    p, initial, models = experiment.make_case(4, 11, 1e-8, points=501, nodes=61)
    return p, initial, models


@pytest.mark.parametrize("family_index", range(3))
@pytest.mark.parametrize("method", experiment.METHODS)
@pytest.mark.parametrize("rare", [False, True])
def test_objective_gradient_against_finite_differences(case, family_index, method, rare):
    p, initial, models = case
    model = models[family_index]
    teacher = experiment.Teacher(model, p)
    u = model.invert(initial) if rare else np.array([0.2, -0.4, 0.7, -0.5])
    _, grad, _ = experiment.objective(u, model, teacher, method)
    h = 2e-5
    finite = np.empty(4)
    for j in range(4):
        delta = np.eye(4)[j] * h
        upper = experiment.objective(u + delta, model, teacher, method)[0]
        lower = experiment.objective(u - delta, model, teacher, method)[0]
        finite[j] = (upper - lower) / (2.0 * h)
    assert_allclose(grad, finite, atol=2e-7, rtol=2e-5)


def test_gumbel_adapter_is_the_winning_race_at_unit_scale():
    model = experiment.RaceModel("gumbel", 4)
    u = np.array([-1.2, 0.3, 0.7, -0.8])
    actual = race_probabilities(-u, base="gumbel", D=np.full(4, np.pi ** 2 / 6))
    assert_allclose(model.shares(u), actual, atol=2e-12)
    assert_allclose(model.pair_probability(u, 0, 1), expit(u[0] - u[1]), atol=1e-15)


@pytest.mark.parametrize("family_index", [1, 2])
def test_gaussian_pair_is_the_engine_with_other_candidates_removed(case, family_index):
    _, _, models = case
    model = models[family_index]
    u = np.array([0.7, 0.3, -0.2, -0.8])
    idx = np.array([0, 2])
    pair = model.subset(idx)
    probability = race_probabilities(-u[idx], **pair.kwargs())[0]
    assert_allclose(probability, model.pair_probability(u, 0, 2), atol=2e-14)


@pytest.mark.parametrize("family_index", range(3))
def test_target_preservation_and_the_naive_rerace_control(case, family_index):
    p, _, models = case
    model = models[family_index]
    teacher = experiment.Teacher(model, p)
    assert teacher.roundtrip_error < 1e-8
    for method in experiment.METHODS:
        _, grad, _ = experiment.objective(teacher.u, model, teacher, method)
        if method == "naive_rerace" and family_index != 0:
            assert np.max(np.abs(grad)) > 1e-3
        else:
            assert np.max(np.abs(grad)) < 1e-8


@pytest.mark.parametrize("method", ["conditional_fork", "calibrated_rerace", "naive_rerace"])
def test_optimizing_from_a_perturbation_exposes_wrong_target(case, method):
    p, _, models = case
    model = models[-1]
    teacher = experiment.Teacher(model, p)
    def fun(u):
        value, grad, _ = experiment.objective(u, model, teacher, method)
        return value, grad
    fit = minimize(fun, teacher.u + np.array([0.5, -0.2, -0.1, -0.2]),
                   jac=True, method="L-BFGS-B",
                   options=dict(gtol=1e-9, ftol=1e-14, maxiter=100))
    assert fit.success
    error = np.max(np.abs(model.shares(fit.x) - p))
    if method == "naive_rerace":
        assert error > 1e-3
    else:
        assert error < 2e-6


def test_gumbel_forks_coincide_even_when_pair_mass_is_tiny(case):
    p, _, models = case
    model = models[0]
    teacher = experiment.Teacher(model, p)
    u = np.array([-15.0, -14.0, 0.0, 1.0])
    conditional = experiment.objective(u, model, teacher, "conditional_fork")
    rerace = experiment.objective(u, model, teacher, "calibrated_rerace")
    assert_allclose(conditional[0], rerace[0], atol=1e-14)
    assert_allclose(conditional[1], rerace[1], atol=1e-14)
    base_grad = experiment.objective(u, model, teacher, "reverse_kl")[1]
    assert np.max(np.abs(conditional[1] - base_grad)) > 0.1


@pytest.mark.parametrize("family_index", range(3))
def test_fork_recovers_a_rare_preference_while_reverse_kl_stalls(case, family_index):
    p, initial, models = case
    model = models[family_index]
    teacher = experiment.Teacher(model, p)
    base, _ = experiment.train(model, teacher, initial, "reverse_kl", steps=120)
    fork, _ = experiment.train(model, teacher, initial, "calibrated_rerace", steps=120)
    assert base["recovery_step"] is None
    assert base["preferred_p"] < 1e-6
    assert fork["recovery_step"] is not None
    assert fork["reverse_kl"] < base["reverse_kl"] / 5.0


def test_zero_correlation_is_an_independent_race(case):
    p, _, models = case
    independent = models[1]
    factor = experiment.RaceModel("factor_normal", 4, loadings=np.zeros(4),
                                  points=501, nodes=61)
    u = independent.invert(p)
    assert_allclose(factor.shares(u), independent.shares(u), atol=2e-12)
    assert_allclose(factor.subset([0, 2, 3]).shares(u[[0, 2, 3]]),
                    independent.subset([0, 2, 3]).shares(u[[0, 2, 3]]), atol=2e-12)


def test_held_out_restrictions_have_independent_simulation_evidence(case):
    p, _, models = case
    rows = experiment.restriction_check(models, p, 11, draws=32768)
    assert len(rows) == 20
    assert max(row["full_share_error"] for row in rows) < 1e-7
    assert max(row["mc_probability_error"] for row in rows) < 0.02
    by_family = {family: [row for row in rows if row["family"] == family]
                 for family in {row["family"] for row in rows}}
    assert max(row["restriction_kl"] for row in by_family["factor_normal"]) < 1e-12
    for family in ("gumbel", "independent_normal"):
        assert np.mean([row["restriction_kl"] for row in by_family[family]]) > 1e-3
    # The estimated models are separately reported, not labelled as oracle fits.
    assert {row["covariance_replicates"] for row in rows} == {0, 64, 512}
