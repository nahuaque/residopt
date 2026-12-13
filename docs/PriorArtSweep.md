# Residual compilation and related work

Updated December 13, 2026 for residopt 0.3.0.

## What the compiler contributes

For each uncertain constraint, residopt records the scope and guarantee
of a proposed rewrite, then estimates whether to emit it or enforce the
constraint through an oracle. Certificate policy limits which rewrites the
cost rule may choose. At solve time the compiler checks the decision against
all original constraints, including those with emitted counterparts.

An exact label describes a mathematical rewrite. The strategy records
whether the compiler used it. The solve report records numerical feasibility
at a particular tolerance. These answer different questions.

## Closest precedents

- [JuMPeR's oracle interface](https://jumper.readthedocs.io/en/latest/jumper.html#oracles)
  lets a user associate an oracle with specific constraints. Oracles may
  reformulate constraints during setup and add cuts after the master solves.
  Mixing the two mechanisms in a shared master has a direct precedent.
- [ROmodel](https://arxiv.org/abs/2105.08598) supports reformulation and
  cutting-plane solvers for robust models in Pyomo. It also exposes custom
  uncertainty sets and reformulations.
- [Bertsimas, Dunning and Lubin](https://optimization-online.org/2014/04/4336/)
  compared both methods across problem classes and ran them in parallel.
  Their hybrid races two whole-problem methods. Here the compiler assigns
  an enforcement strategy to each atom before solving a shared master.

These precedents narrow the research question. How useful is it to combine
explicit rewrite guarantees with cost estimates at the point where each
constraint is compiled? The prototype makes the decision inspectable. It
claims no priority for hybrid solving, automatic robust counterparts or the
observation that performance depends on the instance.

## Mathematical and modeling context

The [paper](ResidualCompilation.tex) uses enriched residuation to organize
and compose rewrite guarantees. Classical minimax and duality results supply
exactness conditions. The ellipsoidal support and S-lemma templates use
established SOCP and SDP counterparts.

[YALMIP's robust optimization filters](https://yalmip.github.io/tutorial/robustoptimization/)
illustrate automatic robustification. ROME, RSOME and ROC++ provide related
modeling systems. [CVXPY reductions](https://arxiv.org/abs/1709.04494) and
[MathOptInterface bridges](https://arxiv.org/abs/2002.03447) put this work
in the broader context of optimization compilers.
[Disciplined saddle programming](https://arxiv.org/abs/2301.13427) is
particularly relevant to automated dualization. Cutting-set methods and
column-and-constraint generation supply precedents for iterative separation.

## What the benchmarks establish

The [July snapshot](benchmark_artifacts/README.md) compares whole strategies.
Some suite splits share base problems, and the timing omitted some cut setup.
The [December validation](benchmark_validation/README.md) separates base
problems and charges complete workload costs.

The [0.3.0 batching study](benchmark_validation/batching/README.md) measures
assembly cost with the spectral formulation held fixed and tests a local
timing profile on repeated fits. Its packaged selector and the default
rule made identical choices on the reserved quadratic comparisons.

The [0.2.0 mixed study](benchmark_validation/mixed/README.md) compares individual
atom decisions against full compilation, lazy cuts and a size rule, with
screening measured separately. Each of its 16 synthetic problems has exact
rewrites available throughout. The timings measure planning and enforcement
costs. Measuring the effect of certificate restrictions would require
different candidate rewrites, including ones the compiler must reject.

## Source Trail

- YALMIP robust optimization tutorial and filter description: <https://yalmip.github.io/tutorial/robustoptimization/>
- YALMIP citation for "Automatic robust convex programming": <https://yalmip.github.io/reference/lofberg2012/>
- YALMIP automatic dualization citation: <https://yalmip.github.io/reference/lofberg2009b/>
- ROME project page and citation: <https://robustopt.com/>
- RSOME project page and citations: <https://xiongpengnus.github.io/rsome/>
- ROmodel arXiv page: <https://arxiv.org/abs/2105.08598>
- ROC++ arXiv page: <https://arxiv.org/abs/2006.08741>
- JuMPeR repository: <https://github.com/IainNZ/JuMPeR.jl>
- Disciplined convex programming page: <https://web.stanford.edu/~boyd/papers/disc_cvx_prog.html>
- CVXPY rewriting system: <https://arxiv.org/abs/1709.04494>
- MathOptInterface paper: <https://arxiv.org/abs/2002.03447>
- Disciplined parametrized programming and differentiable convex layers: <https://arxiv.org/abs/1910.12430>
- Disciplined saddle programming: <https://arxiv.org/abs/2301.13427>
- Robust ERM in CVXPY: <https://arxiv.org/abs/2306.05649>
- Oracle-based robust optimization via online learning: <https://arxiv.org/abs/1402.6361>
- Frank-Wolfe oracle-based robust optimization: <https://arxiv.org/abs/2411.19848>
- Inexact column-and-constraint generation survey context: <https://arxiv.org/abs/2207.03291>
- Robust SOS-convex exact SDP relaxations: <https://arxiv.org/abs/1307.5386>

