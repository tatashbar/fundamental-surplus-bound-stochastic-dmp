"""Common functions for the discrete-time DMP model with stochastic productivity.

Notation as in the paper: beta discount factor, s separation probability, c vacancy cost,
phi worker bargaining weight, z home production, x = y - z fundamental surplus,
m = 1 - s, a = 1 - phi.  Free entry: theta = Theta(v), v = beta E J'.
Match value J = a x + G(v) with G(v) = m v - phi c Theta(v).

Two matching functions are used.
  Cobb-Douglas:    q(theta) = A theta^(-alpha), q0 = infinity,
                   Theta(v) = (A v / c)^(1/alpha) for v > 0, 0 otherwise.
  Telephone line:  q(theta) = 1 / (A + B theta), q0 = 1/A,
                   c Theta(v) = max(v - c A, 0) / B, eta = B theta/(A + B theta), f/eta = 1/B.
"""
import numpy as np


class CobbDouglas:
    def __init__(self, A, alpha, c):
        self.A, self.alpha, self.c = A, alpha, c
        self.q0 = np.inf

    def Theta(self, v):
        v = np.asarray(v, dtype=float)
        return np.where(v > 0, (self.A * np.maximum(v, 0) / self.c) ** (1.0 / self.alpha), 0.0)

    def f(self, theta):
        return self.A * np.asarray(theta, dtype=float) ** (1.0 - self.alpha)

    def eta(self, theta):
        return self.alpha + 0 * np.asarray(theta, dtype=float)

    def dTheta(self, v):
        # derivative of Theta in v, = f/(c eta)
        th = self.Theta(v)
        return np.where(np.asarray(v) > 0, self.f(th) / (self.c * self.alpha), 0.0)


class TelephoneLine:
    def __init__(self, A, B, c):
        self.A, self.B, self.c = A, B, c
        self.q0 = 1.0 / A

    def Theta(self, v):
        v = np.asarray(v, dtype=float)
        return np.maximum(v - self.c * self.A, 0.0) / (self.B * self.c)

    def f(self, theta):
        theta = np.asarray(theta, dtype=float)
        return theta / (self.A + self.B * theta)

    def eta(self, theta):
        theta = np.asarray(theta, dtype=float)
        return self.B * theta / (self.A + self.B * theta)

    def dTheta(self, v):
        v = np.asarray(v, dtype=float)
        return np.where(v > self.c * self.A, 1.0 / (self.B * self.c), 0.0)


def G(v, par, match):
    """Wage feedback G(v) = (1-s) v - phi c Theta(v)."""
    return (1.0 - par['s']) * np.asarray(v, dtype=float) - par['phi'] * par['c'] * match.Theta(v)


def steady_value(x, par, match, lo=None, hi=None):
    """Steady-state value at a constant surplus x: v = beta[(1-phi)x + G(v)].
    v - beta G(v) is strictly increasing (slope >= 1 - beta(1-s)), so bisection finds the unique root."""
    b, a = par['beta'], 1.0 - par['phi']
    if lo is None:
        lo = -abs(b * a * x) / (1 - b * (1 - par['s'])) - 1.0
    if hi is None:
        hi = abs(b * a * x) / (1 - b * (1 - par['s'])) + 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid - b * (a * x + G(mid, par, match)) > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def solve_chain(xs, P, par, match, tol=1e-14, maxit=200000, V0=None):
    """Value iteration V <- beta P[(1-phi) x + G(V)] on a finite chain.
    Returns V and the number of iterations.  Converges when T is a contraction (Theorem 1)."""
    b, a = par['beta'], 1.0 - par['phi']
    V = np.zeros(len(xs)) if V0 is None else np.array(V0, dtype=float)
    for it in range(maxit):
        Vn = b * P @ (a * xs + G(V, par, match))
        if np.max(np.abs(Vn - V)) < tol:
            return Vn, it
        V = Vn
    raise RuntimeError('value iteration did not converge')
