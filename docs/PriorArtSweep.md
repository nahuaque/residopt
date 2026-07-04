# Prior Art Sweep: Residual Compilation

Date: 2026-07-04

Purpose: identify prior work that could make residual compilation look less novel, and state the clean positioning for the current prototype and paper.

## Bottom Line

There is substantial nearby work, but I did not find a single prior system that combines all of the following:

- per-atom robust-counterpart compilation with explicit exact, conservative, relaxed, and oracle certificates;
- a cost model that chooses compile versus oracle rather than treating reformulation as always preferable;
- empirical validation of crossover, activity dependence, tolerance coupling, and amortization;
- a screened hybrid path where compiled exact atoms and oracle atoms coexist with a soundness story.

The novelty should not be framed as "we discovered robust counterparts" or "we automate conic dualization." Those claims are already covered by robust optimization, YALMIP, ROME/RSOME/ROC++, ROmodel, CVXPY/DSP, and related modeling systems. The stronger claim is that this project adds a certificate-typed and empirically cost-aware compiler layer over known robust counterpart and oracle mechanisms.

## Closest Overlaps

| Area | Closest work | Why it is close | Difference to preserve |
| --- | --- | --- | --- |
| Automatic robust counterparts | YALMIP automatic robust convex programming | YALMIP recognizes robust structures and removes uncertainty with duality, enumeration, explicit norm maximization, and conservative relaxations. This is the most direct historical precedent for robust counterpart compilation. | The project should emphasize certificate propagation and cost-based compile-or-oracle decisions, not the existence of filters/templates. |
| Robust modeling systems | ROME, RSOME, ROC++ | These systems help users express robust or robust-stochastic models and generate tractable deterministic formulations. | They are primarily modeling languages/toolboxes, not an empirical decision rule for when to avoid compilation. |
| Reformulation plus cutting planes | ROmodel | ROmodel is the strongest systems comparator: it supports both robust reformulation and cutting-plane solvers, recognizes uncertainty set geometry, and is built as a Pyomo extension. | Our claim must be narrower and sharper: per-atom certificate labels, hybrid mixing, measured active-set/cost features, and a validated compile-vs-oracle rule. |
| Optimization compiler infrastructure | CVX/CVXPY, CVXPY reductions, MathOptInterface bridges, YALMIP dualization | These establish the compiler/rewrite view of optimization modeling and automatic conversion to solver-facing forms. | Residual compilation is robust-specific and carries soundness/cost metadata across exact, conservative, relaxed, and oracle atoms. |
| Saddle-point dualization | Juditsky-Nemirovski conic-representable saddle calculus and DSP | DSP is very close theoretically: it automates dualization of convex-concave saddle problems and robust ERM-like models. | The paper should state that it is not proposing a more general dualization grammar. The differentiator is typed certificate propagation plus cost-aware hybridization. |
| Oracle robust optimization | Mutapcic-Boyd cutting-set methods, Ben-Tal-Hazan-Koren-Mannor online learning, recent Frank-Wolfe oracle methods | These give the oracle side of the compile-or-oracle tradeoff. | The project composes oracle methods with compiled residuals and models the cost of choosing each per atom. |
| Decomposition for robust programs | Column-and-constraint generation for two-stage robust optimization | This is a mature master-subproblem/oracle tradition and makes "add violated scenarios/cuts" standard. | The current prototype is one-stage atom-level compilation with a certificate calculus; it can cite CCG as an algorithmic relative rather than a direct substitute. |
| Quadratic/S-lemma/SDP certificates | S-lemma, robust quadratic programs, robust SOS-convex exact SDP relaxations | The exact SDP/SOCP templates behind the quadratic benchmarks are known. | The contribution is not the S-lemma itself; it is showing where the exact SDP certificate loses to trust-region oracles and using that crossover in a decision rule. |

## What To Add To The Paper

1. Cite YALMIP automatic robust convex programming explicitly. This is too close to omit.

2. Name ROmodel as the strongest direct systems comparator because it exposes both reformulation and cutting-plane solvers.

3. Add a general optimization-compiler paragraph: DCP/CVX/CVXPY, CVXPY reductions, MathOptInterface bridges, and YALMIP dualization.

4. Keep DSP as the closest theoretical comparator, but phrase the distinction carefully: the paper is not trying to beat DSP as a saddle dualization language.

5. Cite column-and-constraint generation and recent oracle-based methods so the cutting-plane baseline is placed in the broader decomposition/oracle literature.

6. State explicitly that the SOCP and S-lemma templates are known robust optimization certificates; the paper contributes the certificate calculus, hybrid composition, and decision rule.

## Novelty Risks

High risk:

- A reviewer can say "YALMIP and ROmodel already automatically robustify models." The response should be: yes, and this paper contributes certificate-typed hybrid residual compilation plus a cost model that decides when not to robustify.

- A reviewer can say "DSP already automates min-max dualization." The response should be: yes, DSP is a core comparator; this paper is about certificate labels, hybrid soundness, and empirical compile-vs-oracle choice.

Medium risk:

- ROmodel already compares reformulation and cutting-plane approaches. The paper should avoid implying that this comparison is new in itself. The distinct element is per-atom selection and validation against measurable instance features.

- MathOptInterface bridges already perform automatic rewriting between equivalent constraint formulations. The paper should frame residual compilation as a robust-optimization instance of a broader compiler pattern.

Low risk:

- The enriched-categorical formalism appears unusual in this literature. The risk is not duplication, but overclaiming. It should be presented as an organizing calculus for certificate composition, not as a replacement for robust optimization duality.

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

