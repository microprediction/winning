"""P(x_o1 > x_o2 > ... > x_ok | s) with x = s + N(0, 1), for many ability rows.

The constraint is a chain, so integrate forward on a fixed 1-D performance
grid: f_1(x) = phi(x - s_o1); f_t(x) = phi(x - s_ot) * int_{y > x} f_{t-1}(y) dy.
Cost O(k G) per row (cumulative sums); trapezoid error O(h^2): at G = 1600
the k = 2 case is within 5e-4 relative of Phi(d/sqrt 2) (1.4e-4 where L > 1e-3).
"""
import numpy as np

def order_lik(S, order, G=1600, pad=7.0):
    S = np.asarray(S, float)
    so = S[:, order]                                       # rows x k
    lo, hi = so.min() - pad, so.max() + pad
    x = np.linspace(lo, hi, G); h = x[1] - x[0]
    out = np.empty(len(S)); B = 2048
    for i in range(0, len(S), B):
        s = so[i:i + B]
        f = np.exp(-0.5 * (x[None, :] - s[:, :1]) ** 2) / np.sqrt(2 * np.pi)
        for t in range(1, s.shape[1]):
            tail = np.cumsum(f[:, ::-1], 1)[:, ::-1] * h - 0.5 * f * h   # int_{y > x} by trapezoid
            f = np.exp(-0.5 * (x[None, :] - s[:, t:t + 1]) ** 2) / np.sqrt(2 * np.pi) * tail
        out[i:i + B] = f.sum(1) * h
    return out
