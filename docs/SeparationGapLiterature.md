# How novel is the separation gap?

Review of 15 December 2026 for the next revision of *Residual Compilation*.
The [proof and experiment](benchmark_validation/budget/separation_gap.md)
give **one candidate theorem and a corollary**. The strongest contribution
is an explicit pair of nested starting masters for the same continuous
robust LP. A standard separation rule finishes in two solves from the
weaker master and exhausts all $m$ available cuts from the stronger one.
I found no matching comparison in the sources below. Priority remains open.

## What is already known?

| Precedent | Overlap | What the comparison adds |
| --- | --- | --- |
| [Fischetti and Monaci (2012)](https://cris.unibo.it/handle/11585/542476) | Compact robust counterparts and projected robustness cuts, with computational comparisons. | Hold the robust LP fixed and measure the effect on separation of a different row. |
| [Bertsimas, Dunning and Lubin, working paper, pp. 8–9 and 19](https://optimization-online.org/wp-content/uploads/2014/04/4336.pdf) | Their polyhedral algorithm selects the largest deviations per row. At budget one and nonnegative decisions it gives our oracle. They explain finite termination and also race whole solution methods. | The counting upper bound is elementary. The construction attains the largest possible relative loss under that rule. |
| [JuMPeR, Oracles](https://jumper.readthedocs.io/en/latest/jumper.html#oracles) | Individual constraints can use different oracles for reformulation and cut generation within a master. | A quantitative limit on the benefit of changing one representation. |
| [Shapiro (2011), discussion on p. 71](https://bpb-us-e1.wpmucdn.com/sites.gatech.edu/dist/4/1470/files/2021/03/EJOR-2011.pdf#page=9) | Reports Nesterov's exponential worst case for Kelley’s method (pp. 158–160 of *Introductory Lectures on Convex Optimization*). | A long run alone establishes no novelty. Here a single intervention turns a short run into a long one with unchanged objective and oracle across arms. |
| [Hosseini and Turner, *Deepest Cuts for Benders Decomposition*](https://arxiv.org/abs/2110.08448) | Different separation criteria select different cuts at a given candidate. | The rule stays fixed. Promotion changes which point the oracle sees, with a unique maximizer for every violated row. |
| [Shah, Dey and Molinaro, *Non-Monotonicity of Branching Rules*](https://arxiv.org/abs/2402.05213) | One valid cut can improve the LP bound and cause exponential growth of a full strong branching tree. This is the closest conceptual precedent. | Continuous LPs, no branching, and an exact count of master optimizations. Their tree-size result rules out a broad claim about stronger relaxations increasing work. |
| [Zhang and Sandholm (2024)](https://arxiv.org/abs/2405.06797) | Exponential lower bounds for double oracle in games, with explicit attention to tie breaking. | Here only constraints are generated. Both paths have unique projected optima, so solver tie breaking cannot explain the difference. |

## Why the first result is worth including

The key distinction is between the size of a finite scenario family and
the order in which the algorithm discovers it. With $m$ possible remaining
cuts and no deletion, at most $m+1$ masters are needed. A robust optimum
of a weaker master survives strengthening. Under uniqueness, if the
weaker path finishes immediately so does the stronger one. These two
observations already give the ratio bound $(m+1)/2$. The content is
**attainment under restrictive assumptions**, including positive capacities,
strict feasibility relative to the equality, and unique oracle choices.

A useful simplification for exposition follows directly from the proof.
For the adverse update alone remove the $a_i$ variables. After the prefix
the only additional inequality obtained by projecting the promotion of A
is $z\le h$, where $h=\rho(1-w)$. The complete B row already implies
$z\le t\le h$. Thus **one inequality redundant for the final robust LP**
strictly improves the initial maximization bound from $C+m+1$ to $C+m$
and delays discovery of $t\le h$ from first to last. The smaller example
is a deduction from the proof. The saved experiments use the full family.

This also gives a way to challenge priority. With unit budgets the example
is ordinary finite LP constraint generation with inequalities grouped by
row. The adverse update can be studied without any repeated solve by
taking the two post-prefix masters as inputs. An earlier example in those
terms would count, even if it never mentioned robust optimization.
The repeated-solve contribution is that the two states are reachable
through a natural promotion decision after identical observations.

State the oracle precisely. At $e_{b_i}$ for $i<m$, both the individual
and aggregate inequalities are violated. Raw exposure ranks $2b_i$ above
$t$. An oracle returning all violated coordinate cuts would find $t$ at
once. After the first round the two masters need no longer be nested.
The claim concerns initial strengthening and subsequent master counts.
It implies no bound on elapsed time, prevalence, or arbitrary cut rules.

## Why the second result belongs as a corollary

[Ilias Mitrai and Prodromos Daoutidis on learning to initialize decomposition](https://www.sciencedirect.com/science/article/abs/pii/S0098135424001042)
study how many cuts to supply at the start of related optimization problems.
The relevant question here is what information a decision made before
an objective change can possibly use.

[Borodin and El-Yaniv](https://www.cs.toronto.edu/~bor/Papers/on-randomization-in-online-computation.pdf)
develop randomized competitive analysis through games. The [MIT notes on
Yao's principle](https://courses.csail.mit.edu/6.854/20/Notes/n25-online.html)
explicitly use a matrix of cost ratios. Normalize each total master count
by the better action for that future, including the three prefix solves.

| Future | Keep | Promote A |
| --- | ---: | ---: |
| Rewards A | $1+m/4$ | $1$ |
| Rewards B | $1$ | $1+(m-1)/5$ |

Equalizing expected ratios gives promotion probability $5m/(9m-4)$
and value $1+m(m-1)/(9m-4)$. As a cross-check, an oblivious adversary
assigning probability $4(m-1)/(9m-4)$ to the A future makes both pure
actions equally costly in normalized units. This is a standard two-by-two
game. The contribution is realizing its diverging payoffs with the same
two robust rows, history and robust optimum. The exact value applies to
this pair of inputs and the two frozen actions only.

Use **one decision before revelation, with both continuations frozen**.
Irreversibility of A alone is insufficient. Keeping A compiled and allowing
B to promote on its second violation costs four or six masters in total,
at most $6/5$ times the better frozen action on this pair. Even the B
promotion is irreversible. A blanket impossibility result for adaptive
compilers would therefore misstate the example. Also exclude portfolios
that can interleave competing executions, a distinct action space studied
by [Streeter, Golovin and Smith](https://www.cs.cmu.edu/afs/.cs.cmu.edu/Web/People/dgolovin/papers/aaai07a.pdf).

## Suggested wording for the paper

> We construct a continuous robust LP with two budget-one rows in which
> exact enforcement of one row increases the number of master solves on
> the next objective from two to $m+1$. This ratio is sharp for persistent
> separation with one remaining row, $m$ possible cuts, unique master
> solutions and one worst scenario per violated row. A second objective
> from the same history reverses the preferred decision. Consequently,
> choosing once between these frozen continuations before observing the
> update admits no uniform expected ratio to the better choice in hindsight.

Cite the robust separation algorithm before the theorem and contrast the
branching result in related work. Give the second result as a short
corollary followed immediately by the three-master adaptive control.

## Scope of the search

Targeted web and scholarly searches covered robust reformulation versus
cutting planes, worst cases for Kelley and constraint generation, stronger
cuts and initial pools in Benders decomposition, column generation and
warm starts, branching non-monotonicity, double-oracle lower bounds,
competitive algorithm selection and finite minimax games. Evidence ranges
from article summaries to specific proof and algorithm passages. The
Kelley example was checked through Shapiro's account. This is a focused
review without an exhaustive citation-index search. The highest-value
remaining check before a priority claim is backward and forward citation
search for nested initial pools in finite row generation and its LP dual,
restricted-master column generation with most-negative-reduced-cost pricing.
