"""Analytic prediction functions used in the simulations.

Linear, quadratic, sine and interaction terms have closed-form Gaussian
conditional expectations, avoiding Monte Carlo integration error.
"""
import numpy as np


class PolyTrig:
    def __init__(self, p, lin=None, quad=None, sin=None, inter=None, name=""):
        self.p = p
        self.b = np.zeros(p) if lin is None else np.asarray(lin, float)
        self.quad = quad or {}
        self.sin = sin or {}
        self.inter = inter or {}
        self.name = name

    def __call__(self, X):
        out = X @ self.b
        for j, a in self.quad.items():
            out = out + a * X[..., j] ** 2
        for j, s in self.sin.items():
            out = out + s * np.sin(X[..., j])
        for (j, k), c in self.inter.items():
            out = out + c * X[..., j] * X[..., k]
        return out

    def expect(self, m, C):
        """m: (n_eval, p) conditional means; C: (p, p) conditional covariance (same for all rows)."""
        out = m @ self.b
        for j, a in self.quad.items():
            out = out + a * (m[:, j] ** 2 + C[j, j])
        for j, s in self.sin.items():
            out = out + s * np.sin(m[:, j]) * np.exp(-C[j, j] / 2)
        for (j, k), c in self.inter.items():
            out = out + c * (m[:, j] * m[:, k] + C[j, k])
        return out


def make_function(name, p):
    b = np.zeros(p)
    if name == "linear":         # sparse linear: 4 active features, rest null
        b[:4] = [2.0, -1.5, 1.0, 0.5]
        return PolyTrig(p, lin=b, name=name)
    if name == "nonlinear":      # nonlinear additive
        b[0] = 1.5
        b[3] = -1.0
        return PolyTrig(p, lin=b, sin={1: 2.0}, quad={2: 0.5}, name=name)
    if name == "interaction":
        b[0] = 1.0
        inter = {(1, 2): 1.0, (3, 4): 0.5} if p >= 5 else {(1, 2): 1.0}
        return PolyTrig(p, lin=b, inter=inter, name=name)
    raise ValueError(name)
