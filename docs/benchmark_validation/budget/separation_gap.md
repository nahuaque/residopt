# An exact promotion can make separation arbitrarily worse

A candidate that violates two rows can reveal a cut that settles many
later violations at once. Enforcing the first row exactly can keep the
solver from ever trying that candidate. The second row then takes more
work, even if the exact formulation costs nothing to install.

## Result

Count one **master solve** per LP optimization, including the final one
that passes robust verification. A deferred row uses a separation oracle.
At each master optimum add **one maximally violated scenario per violated
deferred row**, simultaneously, then reoptimize. Keep all cuts. Promotion
replaces a row's cuts with its exact LP counterpart. Compare masters after
projecting away any auxiliary variables.

**Theorem.** For every integer $m\ge 2$ there is a bounded continuous LP
with two budget-one robust rows A and B and a single objective update
with the following properties.

* After the same first two master solutions, either keep separating A or
  promote it. Both choices finish the first objective in three masters.
  Promotion gives a strictly smaller master feasible set for the update.
* With further promotions disabled, the update takes **two masters** if
  A stayed deferred and **$m+1$ masters** if A was promoted. B has exactly
  $m$ possible single-coordinate scenario cuts. The ratio $(m+1)/2$ is
  sharp under the conditions below.
* Another update from the very same history reverses the preference.
  Keeping A takes $m+1$ masters and promoting it takes one.

All master optima in the original variables are unique. Every violated
row has a unique worst scenario. All three objectives have the **same
unique robust optimum**. The result holds with positive capacities and
a strictly feasible point, as well as in a simpler zero-capacity version.

## Construction

Use nonnegative variables $(p,q,z,a_1,\ldots,a_m,b_1,\ldots,b_m,s,t)$.
The deterministic constraints are

$$
w := p+q+z+\sum_{i=1}^m(a_i+b_i)+s \le 1,
\qquad t=z+\sum_{i=1}^m b_i .
$$

Write $e_j$ for putting one unit on simplex coordinate $j$ and setting
$t$ by the equality. In particular $t=1$ at $e_z$ and every $e_{b_i}$.
For capacity $\rho\in\{0,1\}$ impose

$$
\begin{aligned}
 A:\quad \rho w+\max\{p,q,z,a_1,\ldots,a_m\}&\le\rho,\\
 B:\quad \rho w+\max\{2b_1,\ldots,2b_{m-1},t\}&\le\rho.
\end{aligned}
$$

Each maximum is the support of $0\le u\le 1,\ \sum_i u_i\le1$ at the
listed nonnegative exposures. A single-coordinate cut bounds one exposure by
$h=\rho(1-w)$. The exact row bounds every exposure by $h$. In B the
last product $b_m$ appears only through $t$. This makes the aggregate
cut $t\le h$ the last of exactly $m$ possible cuts on the long path.

At $\rho=0$ the robust feasible set reduces to the segment from zero to
$e_s$. At $\rho=1$ every simplex coordinate can be strictly positive
with slack in both robust rows. For example, set them all to
$1/(4m+8)$ and set $t$ by the equality.

Let $C=1+\rho(m+1)(m+2)/2$ and $r_i=m+1-i$. Maximize the initial
objective $f_0$, then change only the objective to $f_B$ or $f_A$.

$$
\begin{aligned}
 f_0 &= (C+2)p+(C+1)q+Cs,\\
 f_B &= (C+m+1)z+\sum_{i=1}^m(C+r_i)b_i+Cs,\\
 f_A &= \sum_{i=1}^m(C+r_i)a_i+Cs.
\end{aligned}
$$

## Proof

**Which vertex wins?** Call a simplex coordinate blocked if its unit
vertex violates an installed scenario inequality, including those
implied by a compiled row. Each blocked coordinate satisfies $x_j\le h$.
This holds also for the aggregate cut, by nonnegativity and the equality
for $t$. Let $P$ be the highest objective coefficient among unblocked
coordinates. It is at least $C$ because $s$ is always available.

For any of the objectives, the sum of all positive premiums over $C$
is at most $D=(m+1)(m+2)/2$. Only blocked coordinates can earn more
than $P$. Thus every point in the master satisfies

$$
 f(x) \le Pw + Dh = Pw + \rho D(1-w).
$$

If $w<1$, this is strictly less than $P$ because $\rho D<C\le P$.
At $w=1$ all blocked coordinates vanish and the largest available
positive coefficient is unique. Its unit vertex attains $P$. This
proves the vertex rule even when partial allocations remain feasible.
With both rows enforced, only $s$ is unblocked, so the robust optimum
is $e_s$ with value $C$ in every case.

**Shared history.** Start with the deterministic constraints. Under
$f_0$ the first optimum is $e_p$. Only A is violated, so add $p\le h$.
At $e_q$ again only A is violated. Either add $q\le h$ (**keep**) or
install all of A and retire its first cut (**promote A**). Both paths
next return $e_s$. The promoted master implies both retained cuts and
also excludes $e_z$, which is feasible in the other master. The inclusion
is strict before the update.

**Update $f_B$.** With A deferred, the first optimum is $e_z$. This
violates both rows. A adds $z\le h$ and B adds $t\le h$. The latter
blocks every $b_i$ at once. The second optimum is $e_s$.

With A promoted, $z$ is already blocked. The master tries $e_{b_1}$.
Although $t=1$, the unique largest B exposure is $2b_1=2$. Its cut
blocks only $b_1$. Inductively the same comparison holds at each
$e_{b_i}$ for $i<m$. At $e_{b_m}$ the only positive B exposure is
$t$. Its cut finally leaves $e_s$ as the optimum. The path takes $m+1$
masters. In both paths every violated row has just one largest exposure.
Ties on satisfied rows never generate cuts.

**Sharpness.** Consider nested masters for the same robust LP, with a
unique initial optimum in the weaker master. Suppose the stronger master
has only B left to separate, the oracle returns one of $m$ fixed
inequalities on each violation, and cuts persist. Under exact solves
a violated inequality cannot already be installed. The stronger path
therefore takes at most $m+1$ masters.
If the weaker path finishes in one master, its unique optimum is robust
feasible and survives any exact strengthening. The stronger path then
finishes in one as well. Otherwise the denominator is at least two,
giving the claimed upper bound. The construction attains it. Counting
only reoptimizations after the initial master gives **$m$ versus one**.

The inclusion compares the masters at the start of the update. After
one round the weaker path has learned $t\le h$, which the other
master still lacks. The two paths need no longer be nested.

The gap for $f_B$ alone holds with just three uncertain coefficients
in the promoted row. Delete all $a_i$ variables and their exposures.
The paths for $f_0$ and $f_B$ are unchanged.

**Update $f_A$.** With A deferred the master visits the $m$ vertices
$e_{a_i}$ in order. Only A is violated each time, so each cut blocks
one coordinate. The next master returns $e_s$. Promoting A in the first
solve already blocks all these coordinates, so the first master returns
$e_s$. This completes the proof.

## A limit on deciding from history

Consider a policy that must choose between these two actions at $e_q$,
before seeing the update, with no later promotions. Compare total master
solves against the better of the same two choices in hindsight.

| Next objective | Keep | Promote A | Best total |
| --- | ---: | ---: | ---: |
| $f_A$ | $m+4$ | $4$ | $4$ |
| $f_B$ | $5$ | $m+4$ | $5$ |

Even a randomized policy that knows both possible objectives has no
constant worst-case ratio in this class. Let $\pi$ be its probability
of promoting A given the shared history. The expected total divided
by the best total is $1+(1-\pi)m/4$ on $f_A$ and
$1+\pi(m-1)/5$ on $f_B$. The larger ratio is smallest where they agree,
at $\pi=5m/(9m-4)$. Hence the best possible worst-case ratio is

$$
1+\frac{m(m-1)}{9m-4}.
$$

The future can be fixed before the random draw. The bound depends on
committing to one of the two actions. For instance, **allowing a second
promotion** after two violations of B limits the long $f_B$ path to
$e_{b_1},e_{b_2},e_s$ for every $m\ge2$. Adding all violated
single-coordinate cuts of B at once would also reveal the aggregate
cut at $e_{b_1}$.

## Reproduction

The [experiment](../../../benchmarks/separation_gap.py) solves each pair
of objectives on one persistent HiGHS master with ResidOpt budget rows.
It starts both rows deferred, retains cuts, and uses incremental LP
insertion for promotions. The third policy permits unlimited promotion
batches at the same two-violation threshold. Each run checks the two
original rows at tolerance $10^{-7}$, the analytical optimizer and value,
the promotion events, cuts and master counts. The [tests](../../../tests/test_separation_gap.py)
also inspect intermediate decisions and scenario pools at $m=4$.

From the repository root, reproduce the [saved counts](separation_gap.csv)
and compare them byte for byte.

~~~sh
uv run --locked python benchmarks/separation_gap.py | diff -u docs/benchmark_validation/budget/separation_gap.csv -
uv run --locked pytest -q tests/test_separation_gap.py
~~~

Both capacities gave the following update counts. The common first solve
cost three masters in every run.

| $m$ | $f_B$ keep | $f_B$ promote A | $f_B$ unlimited | $f_A$ keep | $f_A$ promote A or unlimited |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 2 | 3 | 3 | 3 | 1 |
| 5 | 2 | 6 | 3 | 6 | 1 |
| 20 | 2 | 21 | 3 | 21 | 1 |
| 100 | 2 | 101 | 3 | 101 | 1 |

The proof concerns master counts with the specified separation rule.
It gives no wall-time bound. It establishes a mechanism by which an
exact promotion can cost extra rounds. The [earlier replay](master_solves.md#did-a-specific-batch-save-master-solves)
measured six losses without establishing their causes.
