"""Top-k membership and the k-th order statistic on a Gaussian Markov chain.

    q_t = P(X_t among the k largest)
        = int f_t(u) P(N_<t(u) + N_>t(u) <= k-1 | X_t = u) du,

with N_<t(u), N_>t(u) the numbers of earlier and later values above u.
Given X_t = u the two sides are independent (Markov property), so the
membership is a convolution of two count distributions, each carried by
a restricted pass whose state is (lattice value, count so far), the
count capped at k (k means "k or more"). k = 1 is the argmax of
chain_argmax.py.

Lattice conventions follow chain_argmax.py: cell-integrated transitions,
a value in the threshold's own cell counts as above it with weight 1/2,
no renormalisation. All thresholds run at once, so q costs O(n k L^3).

The law of the k-th largest, P(X_(k) <= u) = P(N(u) <= k-1) with N(u)
the number of values above u, is one forward pass per threshold with
the same counted state: O(n k L^2) per threshold.
"""
import numpy as np
from scipy.special import ndtr

from chain_argmax import _cell_edges, _transition


def _setup(m1, s1, a, b, c, L, lo, hi):
    a, b, c = (np.asarray(v, float) for v in (a, b, c))
    n = len(a) + 1
    s = np.linspace(lo, hi, L)
    edges, _ = _cell_edges(s)
    pi1 = np.diff(ndtr((edges - m1) / s1))
    T = [_transition(s, edges, a[t], b[t], c[t]) for t in range(n - 1)]
    return n, s, pi1, T


def _step_counts(M, below):
    """Advance counted messages M[c, thr, x] after a new value has been
    placed in cell x: weight below[thr, x] keeps count c, the rest adds
    one (capped at the last slot)."""
    above = 1.0 - below
    out = M * below
    out[1:] += M[:-1] * above
    out[-1] += M[-1] * above
    return out


def observed_counts(values, k, L, lo, hi):
    """Count law over the lattice thresholds, (k+1, L), of values outside
    the chain (days already seen) above the chain value in each cell. The
    chain value is spread over its cell, so a fixed value v counts as
    above it with weight equal to the share of the cell below v."""
    s = np.linspace(lo, hi, L)
    ds = s[1] - s[0]
    P = np.zeros((k + 1, L))
    P[0] = 1.0
    for v in np.atleast_1d(values):
        above = np.clip((v - (s - ds / 2)) / ds, 0.0, 1.0)
        P = _step_counts(P, 1.0 - above)
    return P


def chain_topk(m1, s1, a, b, c, k, L=400, lo=None, hi=None, start=None):
    """start: optional (k+1, L) law of the count of values outside the
    chain above each lattice value (observed_counts); it is the starting
    count of the forward pass."""
    n, s, pi1, T = _setup(m1, s1, a, b, c, L, lo, hi)
    below = np.tril(np.ones((L, L)), -1) + 0.5 * np.eye(L)   # [thr, x]
    diag = np.arange(L)
    K = k + 1                       # counts 0..k-1 and "k or more"

    # forward: A[t, c, thr] = P(c of X_<t above u_thr, X_t in cell thr)
    P0 = np.eye(K, L)[:, :1].repeat(L, 1) if start is None else start
    A = np.zeros((n, K, L))
    A[0] = P0 * pi1
    M = P0[:, :, None] * pi1[None, None, :]
    M = _step_counts(M, below)                       # X_1 placed
    for t in range(1, n):
        nxt = M @ T[t - 1]                           # (K, thr, x)
        A[t] = nxt[:, diag, diag]
        M = _step_counts(nxt, below)
    # backward: B[t, c, thr] = P(c of X_>t above u_thr | X_t = u_thr)
    B = np.zeros((n, K, L))
    H = np.zeros((K, L, L))
    H[0] = 1.0                                       # nothing after X_n
    B[n - 1, 0] = 1.0
    for t in range(n - 2, -1, -1):
        # H_new[c](thr, x) = sum_y T(x, y) sum_c' P(step c'->c..) ...
        # carried as "c counted from X_{t+1} onward": place X_{t+1}
        G = np.empty_like(H)
        above = 1.0 - below
        G[0] = H[0] * below
        for cc in range(1, K):
            G[cc] = H[cc] * below + H[cc - 1] * above
        G[K - 1] += H[K - 1] * above
        H = G @ T[t].T
        B[t] = H[:, diag, diag]
    q = np.zeros(n)
    for c1 in range(k):
        for c2 in range(k - c1):
            q += (A[:, c1, :] * B[:, c2, :]).sum(axis=1)
    return q


def chain_kth_cdf(m1, s1, a, b, c, k, u, L=400, lo=None, hi=None):
    """P(k-th largest <= u) for each threshold in u (an array)."""
    n, s, pi1, T = _setup(m1, s1, a, b, c, L, lo, hi)
    edges, _ = _cell_edges(s)
    out = []
    for uu in np.atleast_1d(u):
        # fraction of each cell below uu (fractional boundary cell)
        lo_e, hi_e = edges[:-1], edges[1:]
        w = np.clip((uu - np.maximum(lo_e, s[0] - (s[1] - s[0]) / 2))
                    / (np.minimum(hi_e, s[-1] + (s[1] - s[0]) / 2)
                       - np.maximum(lo_e, s[0] - (s[1] - s[0]) / 2)),
                    0.0, 1.0)
        K = k + 1
        M = np.zeros((K, L))
        M[0] = pi1 * w
        M[1] = pi1 * (1 - w)
        for t in range(1, n):
            y = M @ T[t - 1]
            M = np.zeros((K, L))
            M[0] = y[0] * w
            for cc in range(1, K):
                M[cc] = y[cc] * w + y[cc - 1] * (1 - w)
            M[K - 1] += y[K - 1] * (1 - w)
        out.append(M[:k].sum())
    return np.array(out)


def ar1(phi, n, k, L=400, g=8.0):
    sd = np.sqrt(1 - phi ** 2)
    return chain_topk(0.0, 1.0, np.zeros(n - 1), np.full(n - 1, phi),
                      np.full(n - 1, sd), k, L=L, lo=-g, hi=g)
