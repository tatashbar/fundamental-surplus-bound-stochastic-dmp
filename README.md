# The Fundamental-Surplus Bound with Stochastic Productivity: When It Holds State by State and When It Fails

Tohid Atashbar. Version 1.0, 16 December 2026. Not yet peer reviewed.
DOI: https://doi.org/10.5281/zenodo.25306373 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.25306374

## What this is

A paper (`paper/fundamental_surplus_stochastic.pdf`, with its LaTeX source), the programs behind its checks, its
examples and its tables (`code/`), and their saved outputs (`results/`).

## Summary

Across steady states of the Diamond-Mortensen-Pissarides model, the elasticity of market tightness with respect to
productivity is at most (1/eta) y/(y - z), where eta is the matching elasticity and (y - z)/y the fundamental
surplus fraction (Ljungqvist and Sargent, 2017). The paper asks whether this bound holds state by state when
productivity is a Markov process, in the discrete-time model with Nash bargaining in every period, exogenous
separation and free entry.

- **When it holds.** The bound holds in every state, as an arc inequality, as an elasticity and as a bound on the
  standard deviation of log tightness, under two sufficient conditions: a wage condition, phi f(theta)/eta(theta)
  <= 1 - s up to the tightness of the best steady state, and a condition on the process, that the growth factor of
  the fundamental surplus is stochastically non-increasing in its level (Theorem 2).
- **The conditions matter.** The bound is attained at zero bargaining power; a process whose surplus grows faster in
  good states violates it everywhere; a three-state chain that violates the wage condition makes tightness rise 37
  percent more than the bound allows; two-state chains need no wage condition (Propositions 1 to 4).
- **Productivity below home production.** For autoregressions in productivity with a concave transition (in levels
  or in logs), the value of a new match is concave; the bound holds above z if that value is non-negative at y = z;
  otherwise V/(y - z) rises just above the zero of V, which is a failure of the bound when the job-filling
  probability is unbounded near zero tightness. A primitive sufficient condition for the bound involves neither
  bargaining power nor the matching function (Theorem 3). A Gaussian log-autoregression with telephone-line
  matching violates the bound on an interval of states with positive vacancy creation (Proposition 5).
- **A sharp replacement.** For the log-autoregression ln y' = rho ln y + epsilon, the value of a new match measured
  from its value v0 at zero productivity satisfies V(lambda y) - v0 <= lambda^rho (V(y) - v0); the exponent rho
  cannot be lowered (Theorem 4).

Limits. Nash bargaining in every period, a constant vacancy cost and exogenous separation: the failure with
productivity below home production uses matches that continue at a loss. The conditions of Theorem 2 are
sufficient, not necessary. Uncapped Cobb-Douglas matching with Gaussian shocks is not covered. The example of
Proposition 5 has home production above mean productivity; failures with home production below mean productivity
(Table 1) and the values in Table 2 are floating-point computations, not proofs. The closest earlier work is
Ljungqvist and Sargent (2017, 2021), who state the bound across steady states, Hornstein, Krusell and Violante
(2005), and Mortensen and Nagypal (2007), who relate the elasticity in a stochastic model to its steady-state
counterpart. The paper has a section on its limits, and its last section lists which statements are proved, which
are evaluated in 40-digit arithmetic and which are only computed.

## How to run

Python 3.11.0 with NumPy, SciPy and mpmath (`requirements.txt`; the outputs were produced with NumPy 2.4.2,
SciPy 1.17.1 and mpmath 1.3.0). From any folder:

    python3 -I code/finite_chains.py
    python3 -I code/gaussian.py

(On Windows, `py -3 -I` in place of `python3 -I`; give the path to the program.) The first checks Theorems 1 and 2
on random finite chains and Propositions 1 to 4, and writes `results/finite_chains.out` (about 2.5 minutes). The
second checks the exact part of Proposition 5, solves the Gaussian examples, checks Theorems 3 and 4 on the grid
solutions and computes Tables 1 and 2 and Figure 1; it writes `results/gaussian.out` and `results/figure1.dat`
(about 5 minutes). `code/README.md` gives the statements each program supports. To rebuild the paper:
`pdflatex fundamental_surplus_stochastic.tex`, three times, in `paper/`; the figure is drawn in the source with
TikZ, and the reference list is written out in the source, so no bibliography program is needed.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Astra 6.3 (OpenAI)
and Claude Fable 5.2 (Anthropic), under the author's direction and step-by-step guidance. The author chose the
problem, directed the work at each stage, decided which results to pursue and set the standards of verification.
Under that direction the AI systems were used to derive and check the proofs, to write the programs, to run the
computations and to draft the text. The author has read the statements of the results and followed the overall
structure of the proofs, but has not checked every argument line by line. The line-by-line verification was
delegated to a second AI system, Claude Fable 5.2, which checked the arguments separately and corrected them where
needed. The author is responsible for the content and for any errors. The results have not yet been peer reviewed.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive
Board, or IMF management.

## Licence

Paper, saved outputs and text: CC BY 4.0. Programs: MIT License. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *The Fundamental-Surplus Bound with Stochastic Productivity: When It Holds State by State and When It Fails.* Version 1.0, 16 December 2026. https://doi.org/10.5281/zenodo.25306373 (all versions); https://github.com/tatashbar/fundamental-surplus-bound-stochastic-dmp.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
