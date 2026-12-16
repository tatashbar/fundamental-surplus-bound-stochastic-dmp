# Programs for "The Fundamental-Surplus Bound with Stochastic Productivity"

Python 3.11.0 with NumPy, SciPy and mpmath (the saved outputs were produced with NumPy 2.4.2, SciPy 1.17.1 and
mpmath 1.3.0). Each program runs from any folder in isolated mode (`python3 -I code/<name>.py`, or the full path
to the program) and writes its printed output to `results/`. Assertions must be enabled (do not use `python -O`):
the programs stop if a checked statement fails. No data are read; the random generators have fixed seeds, so every
run gives the same output. Run times are wall times of one run on a desktop computer.

Theorems, propositions, tables and the figure are those of the paper.

| Program | Time | Output | What it gives |
|---|---|---|---|
| `dmp.py` | - | - | module: Cobb-Douglas and telephone-line matching, the wage feedback G, steady-state values, value iteration on finite chains |
| `gauss_solver.py` | - | - | module: the job-creation equation for log-autoregressive productivity on a grid in ln y (60-node Gauss-Hermite quadrature, linear interpolation) |
| `finite_chains.py` | 2.5 min | `results/finite_chains.out` | Theorems 1 and 2 on 4,000 random chains that satisfy Assumptions M and K exactly (V* >= 0, non-decreasing, V*(x)/x non-increasing, arc bound on tightness); Proposition 1 (series in 40 digits); Proposition 2 (values and elasticities in 40 digits); Proposition 3 (the three-state example in 40 digits); Proposition 4 (search for equilibria of random two-state chains and check of the bound) |
| `gaussian.py` | 5 min | `results/gaussian.out`, `results/figure1.dat` | Proposition 5: R(1.19) < 0 (400 terms in 40 digits plus a bound on the remainder) and the inequality at y = 1.19; the example solved on two grids (entry threshold, band where the bound fails, concavity, the inequality of Theorem 4); Theorem 3(3) on a quarterly calibration; Table 2 (U~(z) for four processes, two grids); Table 1 (weekly process, three cases, two grids); the coordinates of Figure 1 |

## Notes

- The checks of Theorems 1 to 4 on random chains and on grids are floating-point checks of proved statements;
  the tolerance in the assertions is 1e-9 in relative terms for the chains and 1e-8 to 1e-10 on the grids.
- The grid solutions are approximations. For the example of Proposition 5 the grid in ln y is wide enough that no
  quadrature node leaves it, so there is no truncation; for Tables 1 and 2 the grid covers ten stationary standard
  deviations on each side of the mean and nodes outside are clipped to the ends (a truncation far in the tails).
  Concavity is checked only away from the clipped ends, where the clipping itself bends the solution. The paper
  reports the values to the precision at which the two grids agree.
- The equilibria of Proposition 4 are found by a root finder from a grid of 49 starting points per chain; the check
  covers the equilibria found.
