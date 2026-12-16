"""Numerical solution of the job-creation equation with log-AR(1) productivity,
    ln y' = mu + rho ln y + sigma eps,  eps ~ N(0,1),
    V(y) = beta E[(1-phi)(y' - z) + G(V(y'))],
on a grid in u = ln y with Gauss-Hermite quadrature and linear interpolation in u.

The grid [-L, L] is chosen with (1 - rho) L larger than |mu| plus the largest quadrature node times sigma,
so every next-period state used by the quadrature lies inside the grid and no clipping occurs.
This is a floating-point computation; it illustrates the theorems, it does not prove them.
"""
import numpy as np


def gh_normal(n):
    x, w = np.polynomial.hermite.hermgauss(n)
    return np.sqrt(2.0) * x, w / np.sqrt(np.pi)


def make_grid(mu, rho, sigma, n_nodes=60, n_grid=4001, margin=1.05, sd_width=None):
    """Grid in u = ln y.  Default: wide enough that no next-period node leaves the grid.
    With sd_width = k the grid is the mean of u plus or minus k stationary standard deviations and
    next-period nodes outside it are clipped to the ends (a truncation of the process far in the tails)."""
    eps, w = gh_normal(n_nodes)
    ubar = mu / (1.0 - rho)
    if sd_width is None:
        L = margin * (abs(mu) + sigma * np.max(np.abs(eps))) / (1.0 - rho)
        u = np.linspace(-L, L, n_grid)
    else:
        su = sigma / np.sqrt(1.0 - rho ** 2)
        u = np.linspace(ubar - sd_width * su, ubar + sd_width * su, n_grid)
    up = mu + rho * u[:, None] + sigma * eps[None, :]
    if sd_width is None:
        assert up.min() >= u[0] and up.max() <= u[-1]
    up = np.clip(up, u[0], u[-1])
    # linear interpolation weights, precomputed
    h = u[1] - u[0]
    k = np.clip(np.floor((up - u[0]) / h).astype(int), 0, n_grid - 2)
    t = (up - u[k]) / h
    return dict(u=u, y=np.exp(u), w=w, k=k, t=t, yp=np.exp(up))


def interp(F, grid):
    k, t = grid['k'], grid['t']
    return (1 - t) * F[k] + t * F[k + 1]


def solve(grid, beta, flow_coef, z, Gfun, tol=1e-13, maxit=200000, V0=None):
    """Iterate V <- beta E[flow_coef (y' - z) + G(V(y'))]."""
    w = grid['w']
    flow = flow_coef * (grid['yp'] - z) @ w
    V = np.zeros_like(grid['u']) if V0 is None else V0.copy()
    for it in range(maxit):
        Vn = beta * (flow + Gfun(interp(V, grid)) @ w)
        d = np.max(np.abs(Vn - V))
        V = Vn
        if d < tol:
            return V, it
    raise RuntimeError('no convergence')
