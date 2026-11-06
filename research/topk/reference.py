"""Independent reference implementation of the top-k node for factor parents.

Max convention: X_i = m_i + b_i'z + sqrt(d_i) eps_i, z ~ N(0, I_r), r <= 2.
Gauss-Hermite over z (tensor rule), a uniform lattice in x, and direct
Poisson-binomial counts with no deconvolution, so it shares no code with
winning.factor.topk. O(n^2 k L Q): small n only. Used to check the package
(C15) and to supply the set and ordered-prefix likelihoods (E1, E2).
"""
import itertools

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import ndtr


def _nodes(r, Q):
    x, w = hermegauss(Q)
    w = w / w.sum()
    if r == 0:
        return np.zeros((1, 0)), np.ones(1)
    grids = np.meshgrid(*([x] * r), indexing="ij")
    ws = np.meshgrid(*([w] * r), indexing="ij")
    return (np.stack([g.ravel() for g in grids], 1),
            np.prod(np.stack([v.ravel() for v in ws], 1), 1))


def _lattice(m, B, d, L, Z):
    sd = np.sqrt(d)
    shift = Z @ B.T if B.shape[1] else np.zeros((len(Z), len(m)))
    lo = (m + shift.min(0) - 9 * sd).min()
    hi = (m + shift.max(0) + 9 * sd).max()
    x = np.linspace(lo, hi, L)
    return x, x[1] - x[0], shift, sd


def _fields(m, shift_q, sd, x, dx):
    """Conditional cell masses f (n, L) and cdfs F at cell centres."""
    loc = (m + shift_q)[:, None]
    edges = np.concatenate([x - dx / 2, [x[-1] + dx / 2]])
    Fe = ndtr((edges[None, :] - loc) / sd[:, None])
    f = np.diff(Fe, axis=1)
    F = (Fe[:, :-1] + Fe[:, 1:]) / 2          # value below at cell centre
    return f, F


def membership(m, B, d, k, L=1201, Q=24):
    m, d = np.asarray(m, float), np.asarray(d, float)
    B = np.zeros((len(m), 0)) if B is None else np.asarray(B, float)
    n = len(m)
    Z, W = _nodes(B.shape[1], Q)
    x, dx, shift, sd = _lattice(m, B, d, L, Z)
    q = np.zeros(n)
    for zq, wq in zip(shift, W):
        f, F = _fields(m, zq, sd, x, dx)
        for i in range(n):
            # P(at most k-1 of the others above x)
            C = np.zeros((k, L))
            C[0] = 1.0
            for j in range(n):
                if j == i:
                    continue
                up = 1 - F[j]
                for c in range(k - 1, 0, -1):
                    C[c] = C[c] * F[j] + C[c - 1] * up
                C[0] = C[0] * F[j]
            q[i] += wq * (f[i] * C.sum(0)).sum()
    return q


def set_likelihood(m, B, d, A, L=1201, Q=24):
    """P(the top-k set is exactly A): the lowest member of A sits at x,
    the rest of A above x, everyone else below x."""
    m, d = np.asarray(m, float), np.asarray(d, float)
    B = np.zeros((len(m), 0)) if B is None else np.asarray(B, float)
    n = len(m)
    A = list(A)
    out = set(range(n)) - set(A)
    Z, W = _nodes(B.shape[1], Q)
    x, dx, shift, sd = _lattice(m, B, d, L, Z)
    p = 0.0
    for zq, wq in zip(shift, W):
        f, F = _fields(m, zq, sd, x, dx)
        below = np.prod(F[list(out)], 0) if out else np.ones(L)
        for i in A:
            above = np.prod([1 - F[j] for j in A if j != i], 0) \
                if len(A) > 1 else np.ones(L)
            p += wq * (f[i] * above * below).sum()
    return p


def ordered_likelihood(m, B, d, order, L=2401, Q=24):
    """P(X_{o1} > X_{o2} > ... > X_{ok} > every other X)."""
    m, d = np.asarray(m, float), np.asarray(d, float)
    B = np.zeros((len(m), 0)) if B is None else np.asarray(B, float)
    n = len(m)
    order = list(order)
    out = [j for j in range(n) if j not in order]
    Z, W = _nodes(B.shape[1], Q)
    x, dx, shift, sd = _lattice(m, B, d, L, Z)
    p = 0.0
    for zq, wq in zip(shift, W):
        f, F = _fields(m, zq, sd, x, dx)
        below = np.prod(F[out], 0) if out else np.ones(L)
        # the last element sits at x; h_prev(x) = P(the earlier elements
        # are above x in order), built by h(x) = int_{y>x} f_j(y) h(y) dy
        last = order[-1]
        h_prev = 1 - F[order[0]]
        for j in order[1:-1]:
            g = f[j] * h_prev
            h_prev = np.cumsum(g[::-1])[::-1] - g / 2
        if len(order) == 1:
            p += wq * (f[last] * below).sum()
        else:
            p += wq * (f[last] * h_prev * below).sum()
    return p


def all_sets(n, k):
    return list(itertools.combinations(range(n), k))
