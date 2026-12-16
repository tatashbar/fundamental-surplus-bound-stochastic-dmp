"""Gaussian log-AR(1) productivity: Proposition 5, Theorem 3 and Theorem 4 of the paper, Tables 1 and 2, Figure 1.

ln y' = mu + rho ln y + sigma eps, eps ~ N(0,1).
Part A. Proposition 5 (exact part): R(1.19) < 0, with R(y) = sum_j beta^j (1-s)^(j-1) (E_y y_j - z),
        evaluated as a finite sum in 40-digit arithmetic plus an explicit bound on the tail; and the
        inequality c/q0 < beta (1-phi) rho e^(mu + sigma^2/2) (y1 - z) y1^(rho-1) at y1 = 1.19.
Part B. Numerical solution of the economy of Proposition 5 (floating point): entry threshold, the band of
        positive-entry states where the elasticity of V in the surplus exceeds one, concavity, and the
        inequality of Theorem 4.
Part C. Theorem 3 on a quarterly calibration where V*(z) >= 0: V*/(y - z) non-increasing above z.
Part D. Table 2: U~(z) for four log-AR(1) calibrations, two grids.
Part E. Table 1: a weekly process with telephone-line matching: V*(z) and the largest elasticity of V
        in the surplus on positive-entry states, two grids.
Run:  python3 -I gaussian.py     (writes ../results/gaussian.out and ../results/figure1.dat; about 5 minutes)
"""
import os
import sys
import numpy as np
import mpmath as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gauss_solver import make_grid, solve  # noqa: E402

OUT = []


def say(*args):
    line = ' '.join(str(a) for a in args)
    print(line)
    OUT.append(line)


# Economy of Proposition 5
EX = dict(mu=0.0, rho=0.9, sigma=0.05, beta=0.99, s=0.1, phi=0.5, z=1.1, A=1.0, B=1.0, c=0.03)


def part_A():
    mp.mp.dps = 40
    mu, rho, sig = mp.mpf(0), mp.mpf('0.9'), mp.mpf('0.05')
    beta, s, phi, z, c = mp.mpf('0.99'), mp.mpf('0.1'), mp.mpf('0.5'), mp.mpf('1.1'), mp.mpf('0.03')
    m, a = 1 - s, 1 - phi
    y1 = mp.mpf('1.19')

    def EY(j):
        return mp.exp(mu * (1 - rho ** j) / (1 - rho) + rho ** j * mp.log(y1)
                      + sig ** 2 * (1 - rho ** (2 * j)) / (2 * (1 - rho ** 2)))
    J = 400
    partial = mp.fsum(beta ** j * m ** (j - 1) * (EY(j) - z) for j in range(1, J + 1))
    # tail: |E Y_j - z| <= y1 * exp(sigma^2/(2(1-rho^2))) + z for every j (y1 >= 1, mu = 0)
    Cb = y1 * mp.exp(sig ** 2 / (2 * (1 - rho ** 2))) + z
    tail = Cb * beta ** (J + 1) * m ** J / (1 - beta * m)
    say('Part A: Proposition 5, exact part (40 digits)')
    say('  R(1.19) = %s  (first %d terms), tail bound %s' % (mp.nstr(partial, 12), J, mp.nstr(tail, 3)))
    assert partial + tail < 0
    k = beta * a * rho * mp.exp(mu + sig ** 2 / 2) * (y1 - z) * y1 ** (rho - 1)
    say('  beta(1-phi) rho e^(mu+sigma^2/2) (y1-z) y1^(rho-1) at y1 = 1.19: %s  > c/q0 = %s' % (mp.nstr(k, 10), mp.nstr(c, 4)))
    assert k > c
    v0 = -beta * a * z / (1 - beta * m)
    say('  v0 = -beta(1-phi)z/(1-beta(1-s)) = %s' % mp.nstr(v0, 10))


def part_B():
    e = EX
    m, a = 1 - e['s'], 1 - e['phi']
    say('')
    say('Part B: numerical solution of the economy of Proposition 5 (floating point)')
    for ng in (4001, 8001):
        g = make_grid(e['mu'], e['rho'], e['sigma'], n_grid=ng)   # no clipping
        y, u = g['y'], g['u']
        Gf = lambda v: m * v - e['phi'] * np.maximum(v - e['c'] * e['A'], 0) / e['B']  # noqa: E731
        V, it = solve(g, e['beta'], a, e['z'], Gf)
        i = int(np.argmax(V > e['c'] * e['A']))
        ye = float(np.interp(e['c'] * e['A'], V[i - 1:i + 1], y[i - 1:i + 1]))
        dV = np.gradient(V, y)
        el = (y - e['z']) * dV / V
        ent = (V > e['c'] * e['A'])
        band = ent & (el > 1)
        yb = y[band]
        su = e['sigma'] / np.sqrt(1 - e['rho'] ** 2)
        d2 = np.diff(np.diff(V) / np.diff(y))
        say('  grid %d points on ln y in [%.2f, %.2f], %d iterations' % (ng, u[0], u[-1], it))
        say('    V*(z) = %.6f ; entry threshold y_e = %.5f (ln y_e = %.2f stationary sd above the mean)'
            % (np.interp(e['z'], y, V), ye, np.log(ye) / su))
        say('    elasticity of V* in y - z just above y_e: %.3f ; > 1 on positive-entry states up to y = %.4f'
            % (float(el[i]), yb.max()))
        say('    stationary probability of that band: %.4f'
            % (float(0.5 * (mp.erf(np.log(yb.max()) / su / np.sqrt(2)) - mp.erf(np.log(ye) / su / np.sqrt(2))))))
        for yy in (1.5, 2.0, 5.0, 50.0):
            say('    y = %5.1f : V* = %.5f, elasticity of V* in y - z = %.4f' % (yy, np.interp(yy, y, V), np.interp(yy, y, el)))
        say('    largest second difference quotient of V* in y: %.2e (concavity: <= 0)' % d2.max())
        assert d2.max() <= 1e-10 and np.all(np.diff(V) > 0)
        # Theorem 4: (V(lam y) - v0) <= lam^rho (V(y) - v0)
        v0 = -e['beta'] * a * e['z'] / (1 - e['beta'] * m)
        worst = -np.inf
        for lam in (1.01, 1.1, 1.5, 2.0, 4.0, 10.0):
            Vl = np.interp(u + np.log(lam), u, V, right=np.nan)
            ok = ~np.isnan(Vl)
            worst = max(worst, np.max(((Vl[ok] - v0) - lam ** e['rho'] * (V[ok] - v0)) / (V[ok] - v0)))
        say('    Theorem 4: largest [V(lam y) - v0 - lam^rho (V(y) - v0)]/(V(y) - v0) over the grid and'
            ' lam in {1.01,...,10}: %.2e (<= 0)' % worst)
        assert worst < 1e-8
        r = (V - v0) / y ** e['rho']
        say('    (V* - v0)/y^rho: %.5f at y = 1, %.5f at y = 100, %.5f at y = %.0f (non-increasing, bounded below by %.5f)'
            % (np.interp(0.0, u, r), np.interp(np.log(100), u, r), r[-1], y[-1],
               e['beta'] * a * np.exp(e['mu'] + e['sigma'] ** 2 / 2)))
        assert np.all(np.diff(r) <= 1e-10)
        if ng == 8001:
            # coordinates of Figure 1: elasticity of V* in y - z and the bound of Theorem 4(4), y_e < y <= 3
            pts = np.concatenate([np.linspace(ye * 1.002, 1.4, 25), np.linspace(1.42, 3.0, 30)])
            here = os.path.dirname(os.path.abspath(__file__))
            with open(os.path.join(here, '..', 'results', 'figure1.dat'), 'w', encoding='utf-8', newline='\n') as fh:
                fh.write('# y  elasticity_of_V_in_y-z  bound_of_Theorem_4\n')
                for yy in pts:
                    Vy = float(np.interp(yy, y, V))
                    bd = e['rho'] * (1 - e['z'] / yy) * (Vy - v0) / Vy
                    fh.write('%.4f %.4f %.4f\n' % (yy, float(np.interp(yy, y, el)), bd))


def part_C():
    say('')
    say('Part C: Theorem 3 with V*(z) >= 0: quarterly calibration rho=0.95, sigma=0.007, z=0.9, beta=0.988,'
        ' s=0.1; telephone line A=B=1, phi=0.5, c=0.05')
    rho, sig, z, beta, s, phi, c = 0.95, 0.007, 0.9, 0.988, 0.1, 0.5, 0.05
    m, a = 1 - s, 1 - phi
    g = make_grid(0.0, rho, sig, n_grid=4001, sd_width=10)
    y = g['y']
    V, it = solve(g, beta, a, z, lambda v: m * v - phi * np.maximum(v - c, 0))
    Vz = float(np.interp(np.log(z), g['u'], V))
    above = y > z * 1.0005
    r = V[above] / (y[above] - z)
    say('  V*(z) = %.6f ; largest increase of V*/(y - z) between neighbouring grid points above z: %.2e'
        % (Vz, np.max(np.diff(r))))
    assert Vz > 0 and np.max(np.diff(r)) <= 1e-12
    d2 = np.diff(np.diff(V) / np.diff(y))
    su = sig / np.sqrt(1 - rho ** 2)
    inner = np.abs(g['u'][1:-1]) <= 8 * su      # away from the clipped ends of the grid
    say('  largest second difference quotient within 8 sd of the mean: %.2e (concavity: <= 0); at the clipped'
        ' grid ends: %.2e ; V* increasing: %s' % (d2[inner].max(), d2[~inner].max(), bool(np.all(np.diff(V) > 0))))
    assert d2[inner].max() <= 1e-10


CALS = [('Shimer-type quarterly', 0.878, 0.0165, 0.4, 0.988, 0.1),
        ('Quarterly, z = 0.9', 0.95, 0.007, 0.9, 0.988, 0.1),
        ('Monthly, z = 0.8', 0.983, 0.007, 0.8, 0.996, 0.034),
        ('Weekly, z = 0.95', 0.9895, 0.0034, 0.95, 0.99 ** (1 / 12), 0.0081)]


def part_D():
    say('')
    say('Part D: Table 2, U~(z): fixed point of U(y) = beta E[y\' - z + (1-s) min(U(y\'), 0)]')
    for (name, rho, sig, z, beta, s) in CALS:
        m = 1 - s
        su = sig / np.sqrt(1 - rho ** 2)
        vals = []
        for ng in (2001, 4001):
            if abs(np.log(z)) / su > 9:      # z far outside the bulk: use the wide grid without clipping
                g = make_grid(0.0, rho, sig, n_grid=ng)
            else:
                g = make_grid(0.0, rho, sig, n_grid=ng, sd_width=10)
            U, it = solve(g, beta, 1.0, z, lambda v: m * np.minimum(v, 0))
            vals.append(float(np.interp(np.log(z), g['u'], U)))
        say('  %-22s rho=%.4f sigma=%.4f z=%.2f  (ln z = %5.1f sd)  U~(z) = %.5f / %.5f (2001 / 4001 points)'
            % (name, rho, sig, z, np.log(z) / su, vals[0], vals[1]))


def part_E():
    say('')
    say('Part E: Table 1, weekly process, telephone line A=B=1, mean of ln y = 0')
    rho, sig, z, beta, s = 0.9895, 0.0034, 0.95, 0.99 ** (1 / 12), 0.0081
    m = 1 - s
    su = sig / np.sqrt(1 - rho ** 2)
    for phi, c in ((0.052, 0.01), (0.5, 0.01), (0.5, 0.2)):
        line = []
        for ng in (4001, 8001):
            g = make_grid(0.0, rho, sig, n_grid=ng, sd_width=10)
            y = g['y']
            V, it = solve(g, beta, 1 - phi, z, lambda v: m * v - phi * np.maximum(v - c, 0))
            Vz = float(np.interp(np.log(z), g['u'], V))
            ent = V > c
            i = int(np.argmax(ent))
            el = (y - z) * np.gradient(V, y) / V
            mx = float(np.max(el[ent]))
            line.append('V*(z)=%.5f y_e=%.4f (%.2f sd) max elasticity on entry=%.3f' % (Vz, y[i], np.log(y[i]) / su, mx))
        say('  phi=%.3f c=%.2f : %s | %s' % (phi, c, line[0], line[1]))


if __name__ == '__main__':
    part_A()
    part_B()
    part_C()
    part_D()
    part_E()
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, '..', 'results', 'gaussian.out'), 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(OUT) + '\n')
