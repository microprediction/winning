"""Controlled tests of calibrated fork losses, using winning's race engine.

Run from the repository root::

    python research/fork_distillation/experiment.py --output research/fork_distillation/results

This is a free-utility simulation, not language-model training. Full teacher
shares are supplied to every method. Training covariance is fixed and known;
the menu-restriction check also fits it from an independent sample. The
forward-KL control therefore gets information unavailable to sampled-token
OPD; its inclusion checks whether fork supervision is needed in this setting.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

# Direct scripts must prefer the repository over winning/research (#847).
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.special import expit, log_expit, log_ndtr, softmax  # noqa: E402

from winning import calibrate_abilities, race_jacobian, race_probabilities  # noqa: E402
from winning.factor.core import hermite_nodes  # noqa: E402
from winning.probit import fit_factor_model  # noqa: E402


METHODS = ("reverse_kl", "conditional_fork", "calibrated_rerace",
           "naive_rerace", "forward_kl")
FAMILIES = ("gumbel", "independent_normal", "factor_normal")


class RaceModel:
    """Max-wins research adapter; the package's front door is min-wins."""

    def __init__(self, family, n, *, loadings=None, idio=None, points=257, nodes=41):
        if family not in FAMILIES:
            raise ValueError(f"unknown family {family!r}")
        self.family = family
        self.n = n
        self.points = points
        self.nodes = nodes
        self.V = (np.asarray(loadings, float).reshape(n, 1)
                  if family == "factor_normal" else np.zeros((n, 0)))
        self.D = (1.0 - np.sum(self.V ** 2, axis=1) if idio is None
                  else np.asarray(idio, float))
        if np.any(self.D <= 0) or not np.isfinite(self.D).all():
            raise ValueError("loadings must leave positive idiosyncratic variance")
        self.F, self.W = hermite_nodes(self.V.shape[1], Q=nodes)

    def kwargs(self):
        return dict(V=self.V, D=self.D, F=self.F, W=self.W,
                    points=self.points)

    def shares(self, utilities):
        if self.family == "gumbel":
            # Unit Gumbel SCALE, not unit Gumbel VARIANCE.
            return softmax(utilities)
        return race_probabilities(-np.asarray(utilities), **self.kwargs())

    def shares_and_jacobian(self, utilities):
        p = self.shares(utilities)
        if self.family == "gumbel":
            return p, np.diag(p) - np.outer(p, p)
        return p, -race_jacobian(-np.asarray(utilities), **self.kwargs())

    def invert(self, probabilities):
        p = np.asarray(probabilities, float)
        if np.any(p <= 0) or not np.isclose(p.sum(), 1.0):
            raise ValueError("probabilities must be strictly positive and sum to one")
        if self.family == "gumbel":
            u = np.log(p)
            return u - u.mean()
        u = -calibrate_abilities(p, tol=1e-10, n_iter=300, **self.kwargs())
        residual = float(np.max(np.abs(np.log(self.shares(u)) - np.log(p))))
        if residual > 1e-7:
            raise RuntimeError(f"inverse log-share residual {residual:g}")
        return u

    def contrast_sd(self, a, b):
        return float(np.sqrt(self.D[a] + self.D[b]
                             + np.sum((self.V[a] - self.V[b]) ** 2)))

    def pair_probability(self, utilities, a, b):
        gap = utilities[a] - utilities[b]
        if self.family == "gumbel":
            return float(expit(gap))
        return float(np.exp(log_ndtr(gap / self.contrast_sd(a, b))))

    def pair_loss(self, utilities, a, b, target):
        """Bernoulli KL(target || head-to-head race), with a stable gradient."""
        gap = utilities[a] - utilities[b]
        if self.family == "gumbel":
            log_r, log_s = log_expit(gap), log_expit(-gap)
            slope = expit(gap) - target
        else:
            sd = self.contrast_sd(a, b)
            t = gap / sd
            log_r, log_s = log_ndtr(t), log_ndtr(-t)
            log_phi = -0.5 * t * t - 0.5 * np.log(2.0 * np.pi)
            slope = (-target * np.exp(log_phi - log_r)
                     + (1.0 - target) * np.exp(log_phi - log_s)) / sd
        value = (target * (np.log(target) - log_r)
                 + (1.0 - target) * (np.log1p(-target) - log_s))
        grad = np.zeros(self.n)
        grad[a], grad[b] = slope, -slope
        return float(value), grad

    def subset(self, indices):
        indices = np.asarray(indices)
        v = self.V[indices, 0] if self.family == "factor_normal" else None
        return RaceModel(self.family, len(indices), loadings=v, idio=self.D[indices],
                         points=self.points, nodes=self.nodes)


class Teacher:
    """Full-menu teacher shares and their calibrated binary restriction."""

    def __init__(self, model, probabilities, pair=(0, 1)):
        self.p = np.asarray(probabilities, float)
        self.log_p = np.log(self.p)
        self.u = model.invert(self.p)
        self.a, self.b = pair
        self.conditional = self.p[self.a] / (self.p[self.a] + self.p[self.b])
        self.rerace = model.pair_probability(self.u, self.a, self.b)
        self.roundtrip_error = float(np.max(np.abs(model.shares(self.u) - self.p)))
        if self.roundtrip_error > 1e-7:
            raise RuntimeError(f"teacher inversion residual {self.roundtrip_error:g}")


def objective(utilities, model, teacher, method, weight=1.0):
    """Exact full-menu KL plus one explicitly defined fork event.

    conditional_fork uses the paper's event, winner in {a,b}, for any
    head. calibrated_rerace instead removes all other candidates and
    calibrates that DIFFERENT event through the inverse race transform.
    naive_rerace deliberately mistakes the first target for the second.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    p, J = model.shares_and_jacobian(utilities)
    log_p = np.log(p)
    if method == "forward_kl":
        return (float(teacher.p @ (teacher.log_p - log_p)),
                -J.T @ (teacher.p / p), p)
    log_ratio = log_p - teacher.log_p
    value = float(p @ log_ratio)
    grad = J.T @ (log_ratio + 1.0)
    a, b = teacher.a, teacher.b
    if method == "conditional_fork":
        q = teacher.conditional
        log_mass = np.logaddexp(log_p[a], log_p[b])
        log_r, log_s = log_p[a] - log_mass, log_p[b] - log_mass
        extra = q * (np.log(q) - log_r) + (1.0 - q) * (np.log1p(-q) - log_s)
        correction = (np.exp(log_r) - q) * (J[a] / p[a] - J[b] / p[b])
    elif method in ("calibrated_rerace", "naive_rerace"):
        q = teacher.rerace if method == "calibrated_rerace" else teacher.conditional
        extra, correction = model.pair_loss(utilities, a, b, q)
    else:
        return value, grad, p
    return float(value + weight * extra), grad + weight * correction, p


def make_case(n, seed, epsilon, *, points=257, nodes=41):
    """Same full-menu teacher and initial probabilities for every head."""
    if n < 4 or not 0.0 < epsilon < 0.04:
        raise ValueError("use at least four candidates and 0 < epsilon < 0.04")
    rng = np.random.default_rng(seed)
    teacher_p = np.empty(n)
    teacher_p[0] = rng.uniform(0.55, 0.65)
    teacher_p[1:] = (1.0 - teacher_p[0]) * rng.dirichlet(np.full(n - 1, 2.0))
    initial_p = np.full(n, (0.04 - epsilon) / (n - 2))
    initial_p[0], initial_p[1] = epsilon, 0.96
    loadings = rng.uniform(-0.75, 0.75, n)
    models = [RaceModel(family, n, loadings=loadings, points=points, nodes=nodes)
              for family in FAMILIES]
    return teacher_p, initial_p, models


def train(model, teacher, initial_p, method, *, steps=240, rate=0.2, weight=1.0):
    """Fixed-step full-gradient descent in free utilities; no sampled rollouts."""
    u = model.invert(initial_p)
    initial_error = float(np.max(np.abs(model.shares(u) - initial_p)))
    if initial_error > 1e-7:
        raise RuntimeError(f"initial inversion residual {initial_error:g}")
    recovery = None
    trace = []
    start = time.perf_counter()
    for step in range(steps + 1):
        value, grad, p = objective(u, model, teacher, method, weight)
        if not np.isfinite(value) or not np.isfinite(grad).all():
            raise FloatingPointError(f"nonfinite objective: {model.family}, {method}, {step}")
        if recovery is None and p[teacher.a] >= teacher.p[teacher.a] / 2.0:
            recovery = step
        if step % 20 == 0 or step == steps:
            trace.append(dict(step=step, preferred_p=float(p[teacher.a]),
                              reverse_kl=float(p @ (np.log(p) - teacher.log_p)),
                              objective=value))
        if step < steps:
            u -= rate * grad
            u -= u.mean()
    return dict(recovery_step=recovery, preferred_p=float(p[teacher.a]),
                reverse_kl=float(p @ (np.log(p) - teacher.log_p)),
                max_share_error=float(np.max(np.abs(p - teacher.p))),
                seconds=time.perf_counter() - start,
                initial_roundtrip_error=initial_error), trace


def optimum_check(model, teacher, *, weight=1.0):
    """Check zero correction at the target and fit the deliberately wrong target."""
    rows = []
    for method in METHODS:
        value, grad, _ = objective(teacher.u, model, teacher, method, weight)
        def fun(u):
            v, g, _ = objective(u, model, teacher, method, weight)
            return v, g
        fit = minimize(fun, teacher.u, jac=True, method="L-BFGS-B",
                       options=dict(gtol=1e-10, ftol=1e-14, maxiter=300))
        p = model.shares(fit.x)
        rows.append(dict(family=model.family, method=method,
                         target_gradient=float(np.max(np.abs(grad))),
                         target_objective=value, fitted_share_error=float(np.max(np.abs(p - teacher.p))),
                         optimizer_success=bool(fit.success),
                         conditional_target=float(teacher.conditional),
                         rerace_target=float(teacher.rerace)))
    return rows


def restriction_check(models, teacher_p, seed, *, draws=131072):
    """Unseen menus, independently sampled outcomes under factor covariance.

    Every model fits the SAME full-menu shares. Oracle covariance and fits
    from 64/512 independent performance replicates are reported separately.
    A separate RNG supplies the evaluation outcomes. The rank is known;
    this checks controlled covariance estimation, not language-model data.
    """
    truth = models[-1]
    teacher_u = truth.invert(teacher_p)
    labelled_models = [(model.family, model, 0) for model in models]
    training_rng = np.random.default_rng(seed + 60000)
    panel = (training_rng.normal(size=(512, 1)) @ truth.V.T
             + training_rng.normal(size=(512, truth.n)) * np.sqrt(truth.D))
    for count in (64, 512):
        covariance = np.cov(panel[:count], rowvar=False)
        V, D = fit_factor_model(covariance, k=1)
        # Fixed before the evaluation: small-sample fits can put one idio
        # variance near zero. A 20%-of-mean-variance floor regularizes that
        # fitted model, rather than attempting unresolved near-deterministic
        # lattice races. This is not a covariance-estimation benchmark.
        D = np.maximum(D, 0.2 * np.trace(covariance) / truth.n)
        model = RaceModel("factor_normal", truth.n, loadings=V, idio=D,
                          points=truth.points, nodes=truth.nodes)
        labelled_models.append((f"estimated_factor_{count}", model, count))
    fitted = [(label, model, count, model.invert(teacher_p))
              for label, model, count in labelled_models]
    rng = np.random.default_rng(seed + 50000)
    noise = (rng.normal(size=(draws, 1)) @ truth.V.T
             + rng.normal(size=(draws, truth.n)) * np.sqrt(truth.D))
    performances = teacher_u + noise
    menus = ((0, 1), (0, 2), (1, 2, 3), tuple(range(truth.n - 1)))
    rows = []
    for menu_id, menu in enumerate(menus):
        idx = np.asarray(menu)
        winner = np.argmax(performances[:, idx], axis=1)
        exact = truth.subset(idx).shares(teacher_u[idx])
        reference_log_score = np.log(exact[winner])
        empirical = np.bincount(winner, minlength=len(idx)) / draws
        for label, model, count, fitted_u in fitted:
            full_error = float(np.max(np.abs(model.shares(fitted_u) - teacher_p)))
            pred = model.subset(idx).shares(fitted_u[idx])
            differences = reference_log_score - np.log(pred[winner])
            rows.append(dict(seed=seed, n=truth.n, menu=menu_id,
                             candidates=" ".join(map(str, menu)), family=label,
                             covariance_replicates=count,
                             full_share_error=full_error,
                             restriction_kl=float(exact @ (np.log(exact) - np.log(pred))),
                             sampled_log_score_gap=float(differences.mean()),
                             sampled_gap_se=float(differences.std(ddof=1) / np.sqrt(draws)),
                             mc_probability_error=float(np.max(np.abs(empirical - exact))),
                             draws=draws))
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    training, traces, optima, restrictions = [], [], [], []
    for n in args.sizes:
        for seed in args.seeds:
            for epsilon in args.epsilons:
                teacher_p, initial_p, models = make_case(
                    n, seed, epsilon, points=args.points, nodes=args.nodes)
                for model in models:
                    teacher = Teacher(model, teacher_p)
                    for method in METHODS:
                        result, trace = train(model, teacher, initial_p, method,
                                              steps=args.steps, rate=args.rate, weight=args.weight)
                        case = dict(n=n, seed=seed, epsilon=epsilon,
                                    family=model.family, method=method)
                        training.append(dict(**case, **result))
                        traces.extend(dict(**case, **row) for row in trace)
                    if epsilon == args.epsilons[0]:
                        optima.extend(dict(n=n, seed=seed, **row)
                                      for row in optimum_check(model, teacher, weight=args.weight))
                    print(f"n={n} seed={seed} epsilon={epsilon:g} {model.family}: "
                          + ", ".join(f"{row['method']}={row['recovery_step']}"
                                      for row in training[-len(METHODS):]), flush=True)
                if epsilon == args.epsilons[0]:
                    restrictions.extend(restriction_check(models, teacher_p, seed, draws=args.draws))
    for name, rows in (("training", training), ("traces", traces),
                       ("optima", optima), ("restrictions", restrictions)):
        write_csv(output / f"{name}.csv", rows)
    metadata = dict(parameters=vars(args), python=sys.version.split()[0], numpy=np.__version__)
    import scipy
    metadata["scipy"] = scipy.__version__
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="research/fork_distillation/results")
    parser.add_argument("--sizes", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104, 105])
    parser.add_argument("--epsilons", type=float, nargs="+", default=[1e-4, 1e-8])
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--rate", type=float, default=0.2)
    parser.add_argument("--weight", type=float, default=1.0)
    parser.add_argument("--points", type=int, default=257)
    parser.add_argument("--nodes", type=int, default=41)
    parser.add_argument("--draws", type=int, default=131072)
    run(parser.parse_args())
