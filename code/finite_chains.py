"""Checks on finite Markov chains: Theorems 1 and 2 and Propositions 1 to 4 of the paper.

Part A. Random chains that satisfy Assumption K exactly (a common-shock coupling on a random grid),
        random parameters that satisfy Assumption M-hat, Cobb-Douglas and telephone-line matching.
        Checks: V* >= 0, V* non-decreasing, V*(x)/x non-increasing, the arc bound on tightness.
Part B. The examples of Section 4, in 40-digit arithmetic (mpmath):
        Proposition 1 (phi = 0, the bound is attained), Proposition 2 (K dropped),
        Proposition 3 (M-hat dropped: three-state chain), and random two-state chains (Proposition 4).
Run:  python3 -I finite_chains.py     (writes ../results/finite_chains.out)
"""
import os
import sys
import numpy as np
import mpmath as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dmp import CobbDouglas, TelephoneLine, G, steady_value, solve_chain  # noqa: E402

OUT = []


def say(*args):
    line = ' '.join(str(a) for a in args)
    print(line)
    OUT.append(line)


def random_K_chain(rng, n, nshock):
    """Random grid xs and kernel P built from maps g_k (k = shock) with
    g_k non-decreasing and xs[g_k(i2)]/xs[g_k(i1)] <= xs[i2]/xs[i1] for i1 < i2.
    Coupling through the common shock gives K1 and K2 exactly."""
    xs = np.sort(rng.uniform(0.05, 1.0, n))
    xs[0] = rng.uniform(0.01, xs[0])
    xs = np.unique(xs)
    n = len(xs)
    probs = rng.dirichlet(np.ones(nshock))
    P = np.zeros((n, n))
    maps = []
    for k in range(nshock):
        g = [int(rng.integers(0, n))]
        for i in range(1, n):
            # largest admissible index: xs[j] <= xs[g(i')] * xs[i] / xs[i'] for all i' < i
            cap = min(xs[g[ip]] * xs[i] / xs[ip] for ip in range(i))
            allowed = [j for j in range(g[-1], n) if xs[j] <= cap * (1 + 1e-15)]
            g.append(int(rng.choice(allowed)))
        maps.append(g)
        for i in range(n):
            P[i, g[i]] += probs[k]
    return xs, P, maps


def check_K(xs, maps):
    n = len(xs)
    for g in maps:
        for i1 in range(n):
            for i2 in range(i1 + 1, n):
                assert g[i2] >= g[i1]
                assert xs[g[i2]] <= xs[i2] / xs[i1] * xs[g[i1]] * (1 + 1e-12)


def part_A(seed=20261217, ntrials=4000):
    rng = np.random.default_rng(seed)
    say('Part A: random chains with K exact and M-hat, %d trials (seed %d)' % (ntrials, seed))
    counts = {'CD': 0, 'TL': 0}
    rejected = 0
    worst_ratio = -np.inf   # max over pairs of (V2/x2)/(V1/x1) - 1 (must be <= 0)
    worst_arc = -np.inf     # max over pairs of log rise of theta minus bound (must be <= 0)
    min_Gslope_top = np.inf
    while counts['CD'] + counts['TL'] < ntrials:
        n = int(rng.integers(2, 9))
        xs, P, maps = random_K_chain(rng, n, int(rng.integers(1, 4)))
        check_K(xs, maps)
        par = dict(beta=rng.uniform(0.85, 0.995), s=rng.uniform(0.01, 0.6),
                   phi=rng.uniform(0.0, 0.95))
        kind = 'CD' if rng.random() < 0.5 else 'TL'
        if kind == 'CD':
            alpha = rng.uniform(0.3, 0.8)
            par['c'] = rng.uniform(0.005, 0.5)
            match = CobbDouglas(A=rng.uniform(0.1, 2.0), alpha=alpha, c=par['c'])
        else:
            par['c'] = rng.uniform(0.001, 0.3)
            match = TelephoneLine(A=rng.uniform(1.0, 3.0), B=rng.uniform(0.2, 3.0), c=par['c'])
        # M-hat: G non-decreasing on [0, Vhat]; G is concave for both matching functions,
        # so it suffices that the right slope at Vhat is >= 0.
        Vhat = steady_value(xs.max(), par, match)
        slope = (1 - par['s']) - par['phi'] * par['c'] * float(match.dTheta(Vhat * (1 + 1e-12)))
        if slope < 0:
            rejected += 1
            continue
        min_Gslope_top = min(min_Gslope_top, slope)
        counts[kind] += 1
        V, _ = solve_chain(xs, P, par, match)
        assert np.all(V >= -1e-13)
        assert np.all(V <= Vhat * (1 + 1e-9) + 1e-13)
        for i in range(n - 1):
            assert V[i + 1] >= V[i] - 1e-12
        th = match.Theta(V)
        for i1 in range(n):
            for i2 in range(i1 + 1, n):
                if V[i1] > 1e-10:
                    worst_ratio = max(worst_ratio, (V[i2] / xs[i2]) / (V[i1] / xs[i1]) - 1)
                if th[i1] > 1e-10:
                    # L12 = max of 1/eta on [theta1, theta2]; eta non-decreasing for both rules
                    L12 = 1.0 / float(match.eta(th[i1]))
                    worst_arc = max(worst_arc, np.log(th[i2] / th[i1]) - L12 * np.log(xs[i2] / xs[i1]))
    say('  chains solved: Cobb-Douglas %d, telephone line %d; draws rejected for M-hat: %d'
        % (counts['CD'], counts['TL'], rejected))
    say('  largest (V2/x2)/(V1/x1) - 1 over pairs x1 < x2:  %.3e  (Theorem 2: <= 0)' % worst_ratio)
    say('  largest log-rise of theta minus arc bound:        %.3e  (Theorem 2(1): <= 0)' % worst_arc)
    assert worst_ratio < 1e-9 and worst_arc < 1e-9
    say('  all checks passed')


def part_B():
    mp.mp.dps = 40
    say('')
    say('Part B: examples (40-digit arithmetic)')

    # Proposition 1: phi = 0, Cobb-Douglas, permanent productivity: V = beta x/(1 - beta(1-s)), linear.
    beta, s = mp.mpf('0.99'), mp.mpf('0.1')
    for Eeps in [mp.mpf(1), mp.mpf('1.005')]:
        k = beta * Eeps / (1 - beta * (1 - s) * Eeps)
        # value by summing the series sum_j beta^j (1-s)^(j-1) E[x_j] with E[x_j] = Eeps^j x
        x = mp.mpf('0.3')
        series = mp.nsum(lambda j: beta ** j * (1 - s) ** (j - 1) * Eeps ** j * x, [1, mp.inf])
        assert abs(series - k * x) < mp.mpf(10) ** -30
    say('  Proposition 1: V*(x) = beta E[eps] x/(1 - beta(1-s)E[eps]) confirmed by series; elasticity of V in x is 1')

    # Proposition 2: x' = x^2 on (0,1], phi = 0: V(x) = sum beta^k (1-s)^(k-1) x^(2^k).
    beta, s = mp.mpf('0.95'), mp.mpf('0.1')

    def V3(x):
        return mp.nsum(lambda k: beta ** k * (1 - s) ** (k - 1) * x ** (2 ** int(k)), [1, mp.inf])
    vals = []
    for x in ['0.3', '0.5', '0.7', '0.9']:
        x = mp.mpf(x)
        el = x * mp.diff(V3, x) / V3(x)
        vals.append((x, V3(x) / x, el))
    for (x, r, el) in vals:
        say('  Proposition 2 (beta=0.95, s=0.1): x = %s  V/x = %s  elasticity of V in x = %s'
            % (mp.nstr(x, 2), mp.nstr(r, 6), mp.nstr(el, 6)))
    assert all(vals[i][1] < vals[i + 1][1] for i in range(3))
    assert all(el > 1 for (_, _, el) in vals)

    # Proposition 3: deterministic chain x1 -> x2 -> x3 -> x3 with x2 = r x1, x3 = r x2 (K holds).
    # Cobb-Douglas matching. V3 = steady value at x3, V2 = beta[a x3 + G(V3)] = V3, V1 = beta[a x2 + G(V3)].
    par = dict(beta=mp.mpf('0.96'), s=mp.mpf('0.4'), phi=mp.mpf('0.9'), c=mp.mpf('0.1'))
    A, alpha = mp.mpf('0.5'), mp.mpf('0.5')
    x1, r = mp.mpf('1'), mp.mpf('2')
    x2, x3 = r * x1, r * r * x1
    a, m = 1 - par['phi'], 1 - par['s']

    def Theta(v):
        return (A * v / par['c']) ** (1 / alpha) if v > 0 else mp.mpf(0)

    def Gm(v):
        return m * v - par['phi'] * par['c'] * Theta(v)

    def fjob(th):
        return A * th ** (1 - alpha)
    Vh = mp.findroot(lambda v: v - par['beta'] * (a * x3 + Gm(v)), mp.mpf('0.3'))
    Vh2 = mp.findroot(lambda v: v - par['beta'] * (a * x3 + Gm(v)), mp.mpf('0.2'))
    assert abs(Vh - Vh2) < mp.mpf(10) ** -30
    # uniqueness of the steady state: v - beta G(v) has slope >= 1 - beta m > 0 (Lemma 1)
    V3v = Vh
    V2v = par['beta'] * (a * x3 + Gm(V3v))
    V1v = par['beta'] * (a * x2 + Gm(V3v))
    th = [Theta(V1v), Theta(V2v), Theta(V3v)]
    fj = [fjob(t) for t in th]
    say('  Proposition 3 (beta=0.96, s=0.4, phi=0.9, c=0.1, A=0.5, alpha=0.5, x=(1,2,4)):')
    say('    V* = (%s, %s, %s)' % tuple(mp.nstr(v, 10) for v in (V1v, V2v, V3v)))
    say('    job-finding probabilities f = (%s, %s, %s)' % tuple(mp.nstr(v, 6) for v in fj))
    say('    q (job filling) = (%s, %s, %s)' % tuple(mp.nstr(par['c'] / v, 6) for v in (V1v, V2v, V3v)))
    say('    phi f at top = %s  > 1 - s = %s ; G(V3) = %s < 0'
        % (mp.nstr(par['phi'] * fj[2], 6), mp.nstr(m, 3), mp.nstr(Gm(V3v), 8)))
    J = [a * x1 + Gm(V1v), a * x2 + Gm(V2v), a * x3 + Gm(V3v)]
    say('    match values J = (%s, %s, %s)' % tuple(mp.nstr(v, 8) for v in J))
    ratio = (th[1] / th[0]) / (x2 / x1) ** (1 / alpha)
    say('    theta2/theta1 = %s, bound (x2/x1)^(1/alpha) = %s, ratio = %s'
        % (mp.nstr(th[1] / th[0], 10), mp.nstr((x2 / x1) ** (1 / alpha), 10), mp.nstr(ratio, 10)))
    assert Gm(V3v) < 0 and V1v > 0 and ratio > 1 and all(j > 0 for j in J)
    assert all(0 < f < 1 for f in fj) and all(par['c'] / v < 1 for v in (V1v, V2v, V3v))
    # M-hat fails: G'(Vhat) < 0
    say('    G\'(Vhat) = %s (< 0, so M-hat fails)' % mp.nstr(mp.diff(Gm, V3v), 8))

    # Proposition 4: two-state chains, no wage condition.  Find every equilibrium on a fine
    # bracket grid and check the bound.  Floating point.
    rng = np.random.default_rng(7)
    nchk, nviol, neq = 0, 0, 0
    for trial in range(3000):
        b = rng.uniform(0.85, 0.995)
        s_ = rng.uniform(0.01, 0.6)
        phi = rng.uniform(0, 0.99)
        alpha_ = rng.uniform(0.3, 0.8)
        c = rng.uniform(0.01, 0.5)
        A_ = rng.uniform(0.2, 3)
        x1_, x2_ = sorted(rng.uniform(0.05, 2, 2))
        pa, pb = rng.uniform(0, 1, 2)
        if pa + pb > 1:
            continue
        match = CobbDouglas(A_, alpha_, c)
        par_ = dict(beta=b, s=s_, phi=phi, c=c)
        P = np.array([[1 - pa, pa], [pb, 1 - pb]])
        xs = np.array([x1_, x2_])

        # equilibrium: fixed point of the 2-dim map; solve V1 as a function of V2 by monotone
        # elimination is not available without M, so scan V2 and solve the 2x2 system by root finding.
        def resid(V):
            return V - b * P @ ((1 - phi) * xs + G(V, par_, match))
        from scipy.optimize import fsolve
        sols = []
        Vmax = b * (1 - phi) * x2_ / (1 - b * (1 - s_))
        for g1 in np.linspace(0, Vmax, 7):
            for g2 in np.linspace(0, Vmax, 7):
                sol, info, ier, _ = fsolve(resid, [g1, g2], full_output=True, xtol=1e-14)
                if ier == 1 and np.max(np.abs(resid(sol))) < 1e-12:
                    if not any(np.max(np.abs(sol - t)) < 1e-9 for t in sols):
                        sols.append(sol)
        for V in sols:
            neq += 1
            assert V[0] > 0 and V[1] >= V[0] - 1e-12
            if V[1] / x2_ > V[0] / x1_ * (1 + 1e-9):
                nviol += 1
        nchk += 1
    say('  Proposition 4: %d random two-state chains with K1, no wage condition; %d equilibria found; '
        '%d violate V2/x2 <= V1/x1' % (nchk, neq, nviol))
    assert nviol == 0


if __name__ == '__main__':
    part_A()
    part_B()
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, '..', 'results', 'finite_chains.out'), 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(OUT) + '\n')
