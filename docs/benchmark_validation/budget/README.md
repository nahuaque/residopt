# Budgeted production LPs

On twelve synthetic product mixes, batching reduced the elapsed time for
all twelve full LPs and all twelve screened plans. Screening with batching
finished close to a hand-vectorized CVXPY LP. Each was faster on some
instances. The [measurements](production.csv) are from one machine.

## Six consecutive solves

Median elapsed milliseconds across six seeds per case, including the first
build and all six solves. Each comparison uses HiGHS through CVXPY.

| Method | Few bottlenecks | Closely spaced limits |
| --- | ---: | ---: |
| General budget support, individual | 134.45 | 160.06 |
| Sparse coefficient rows, individual | 147.89 | 171.04 |
| Sparse coefficient rows, batched | 43.23 | 68.14 |
| Screened sparse rows, individual | 37.25 | 104.43 |
| Screened sparse rows, batched | 25.93 | 49.64 |
| Vectorized full CVXPY LP | 27.44 | 50.78 |

The general template uses a dense 12-by-48 exposure map per row. The
specialized atom stores 12 indexed deviations. Individual sparse rows
cost more time here than individual general rows. Packing the threshold
and slack variables into two vectors and grouping the verification work
reduced the full sparse model's median time by factors of 3.42 and 2.51.
The experiment measures their combined effect.

Screening selected three of 96 rows in every few-bottleneck case and
36–49 in the crowded cases. Both screened approaches checked every row
after each update. Each added one cut on crowded seeds 9101 and 9104 and
none on the other ten instances. This workload mainly tests the cost of
building and checking LP rows. It tells us little about repeated cut
generation.

The screened batched plan beat the vectorized LP on
four of six seeds in each case. The small differences in median time
provide little evidence of a general speed advantage over vectorization.
These comparisons do not measure a persistent solver backend or the
benefits of learning a strategy across workloads.

## Protocol

- Each LP maximizes margin on 48 product quantities between zero and one.
  Each of 96 resource rows has 12 uncertain coefficients. Positive changes
  range from 10% to 60% of the nominal coefficient. The uncertainty budget
  is 2.5. At any proposed decision, the audit sorts all deviations and
  adds the two largest positive exposures and half the next to nominal use.
- Three resources in the first case have 46%, 47% and 48% of full-volume
  capacity. Other capacities range from 65% to 85%. The second case uses
  45.5% to 48.5% throughout. Five margin updates vary by up to 2% from the
  initial margin. Generated inputs are shared across methods.
- After one untimed warmup per method, seeds 9100–9105 rotate the starting
  method once each. One trial per seed includes model and atom construction,
  any nominal solve and screening, all parameter updates, solver calls, cuts
  and verification. Input generation and CSV writing are outside the timer.
  Cold time ends after the first verified solve.
- Every arm includes nominal capacity constraints. The vectorized baseline
  uses the nonzero deviation indices and a sparse sum matrix. All six
  methods check original robust constraints, box bounds and objective values
  independently. Residopt also performs its own verification. All 432 timed
  solves passed at tolerance 1e-6. The maximum measured violation was below
  1e-12 and objective spreads were at most 1e-6 on every update.
- macOS arm64, Python 3.13.1, CVXPY 1.9.2, HiGHS 1.15.1, SciPy 1.18.0,
  NumPy 2.5.0. HiGHS used one thread and 1e-8 primal and dual feasibility
  tolerances.

Run the [benchmark](../../../benchmarks/budgeted_linear.py) from a source
checkout with a new output path.

```bash
uv run python benchmarks/budgeted_linear.py --csv tmp/benchmarks/budget-production.csv
```
