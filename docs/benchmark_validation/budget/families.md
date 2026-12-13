# Does cost-aware promotion beat unlimited incremental promotion?

**No consistent advantage emerged.** With both policies inserting LP
blocks in place, cost-aware promotion took **1.9% more time** across 192
sequences by paired geometric mean and won **80 of 192** comparisons.
The [initial sample](families.csv) gave 39 wins and a time ratio of 1.022.
A [replication](families_replication.csv) on fresh seeds gave 41 wins
and a ratio of 1.017. The policies and workload definitions stayed fixed.

For consistency we required both a ratio below one and wins on a majority
of inputs in every family and update size. Only routing met both criteria
in both samples. With large blending price changes, unlimited promotion
won 31 times out of 32.

## Time across both samples

Each time is the median in milliseconds across 32 sequences of 18 solves.
The ratio compares cost-aware time to unlimited time **within each
sequence** before taking the geometric mean. Values below one favor
cost-aware promotion. The last column counts cost-aware wins.

| Family | Updates | Unlimited | Cost-aware | Time ratio | 95% bootstrap interval | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blending | ±2% | 87.21 | 91.63 | 1.033 | 1.008–1.059 | 10/32 |
| Blending | ±30% | 220.09 | 247.74 | 1.113 | 1.092–1.135 | 1/32 |
| Routing | ±2% | 21.62 | 21.10 | 0.983 | 0.970–0.996 | 19/32 |
| Routing | ±30% | 27.86 | 27.15 | 0.976 | 0.955–0.998 | 21/32 |
| Staffing | ±2% | 39.66 | 39.67 | 0.996 | 0.985–1.006 | 17/32 |
| Staffing | ±30% | 69.34 | 69.94 | 1.021 | 1.007–1.036 | 12/32 |
| All | Both | 49.38 | 50.27 | **1.019** | **1.011–1.028** | **80/192** |

Summing per-sequence median times gives 15.78 seconds for cost-aware
promotion and 14.88 for unlimited promotion. This weights longer problems
more heavily. Both samples favored unlimited promotion overall even when
restricting the analysis to solves 2–18, with a ratio of 1.019 in each.
Splitting repetitions by which arm ran first also gave ratios above one
in both samples, ranging from 1.011 to 1.023.

Routing gains are small. In the replication, the ±2% and ±30% ratios
were 0.984 and 0.988, with intervals of 0.964–1.004 and 0.956–1.027.
Both include a tie. Treat routing as a candidate for further study. The
family, LP size, sparsity, and kind of parameter update vary together.
These measurements cannot isolate which feature explains the difference.

## What changed in the solves?

Across all repetitions, the cost-aware policy promoted 12.9% fewer
robust constraints in 38.6% fewer batches. It generated 48.7% more
cuts and solved 16.9% more masters. The balance varied by workload.

Mean counts per 18-solve sequence with ±30% changes, including every
repetition. Each pair shows unlimited → cost-aware.

| Family | Promoted constraints | Batches | Cuts | Master solves |
| --- | ---: | ---: | ---: | ---: |
| Blending | 34.1 → 29.6 | 10.1 → 6.1 | 35.3 → 71.3 | 30.9 → 44.8 |
| Routing | 6.1 → 4.0 | 3.9 → 2.3 | 6.8 → 10.9 | 24.0 → 25.6 |
| Staffing | 18.2 → 16.4 | 3.5 → 1.7 | 20.3 → 27.2 | 22.5 → 27.1 |

Large blending changes illustrate the risk of deferring a rewrite after
a second violation. The policy saved about four batches but paid for
nearly 14 extra master solves. In routing it saved about 1.7 batches
and paid for 1.6 extra master solves. These counts describe the observed
trajectories. They cannot establish whether a specific row was worth
promoting. The number of cost-aware promotions varied across repetitions
on 25 of the 192 sequences. The unlimited count was stable on all 192.

Use unlimited incremental promotion as a baseline for similar repeated
budget LPs. The next question is whether the policy can estimate the
additional separation rounds that a batch avoids, especially on mixed-width
blends. Keep these samples for diagnosis and test revisions on fresh inputs.

## Method and validation

All 27,648 timed solves and 3,456 reference solves passed at tolerance
1e-6. Across timed solutions the largest independently measured violation
was below 7.7e-9. The maximum objective spread including reference values
was below 2.2e-11. The tests cover these exact budget templates on one
machine. They do not measure other uncertainty sets or prove that either
policy beats full compilation or screening.

### Workloads and comparison

The [benchmark](../../../benchmarks/promotion_families.py) uses the policies
at revision `82d9c55` without retuning. Both start all eligible robust
rows on cuts. Both use batched budget LPs, persistent HiGHS, incremental
insertion, a second-violation threshold, unlimited batches and retained
cuts. Only `CostAwarePromotionPolicy` requires the estimated future
savings to cover expansion and a shared master update. Both receive
the true horizon of 18 solves. There is no nominal screening.

- **Blending** minimizes ingredient cost for a unit blend of 40 ingredients,
  each capped at 12%. The 36 minimum potency requirements alternate
  between 8 and 40 uncertain ingredients. Each minimum is 96–99% of
  the equal blend's worst-case potency. Ingredient prices change.
- **Routing** splits 20 commodities among eight parallel hubs with
  uncertain capacity consumption. Each hub has capacity 3.6. Paired
  transfers change commodity demands, keeping total flow at 20. Costs
  remain fixed. A tighter pilot capacity made nearly all hubs promote
  on solve one, so we allowed more slack before running the study.
- **Staffing** minimizes wages for fractional allocations to 72 shifts.
  Shifts of four, six or eight hours can start on any hour of a repeating
  day. The 24 hourly minimums have uncertain coverage from 18 shifts each.
  Wages change. This is a continuous LP without integer rostering rules.

In each sample, 16 starting LPs per family receive both small and large
changes. Each update uses the same random draws in both sizes, scaled to
±2% or ±30% of initial prices, wages or demands. The first LP is
identical across sizes. The robust row data stay fixed. All robust rows have a
budget of 2.5. The initial seeds are 12000–12015, 12100–12115 and
12200–12215 in the order above. The replication adds 1,000 to each seed
and reshuffles the case order. Development used other seeds.

### Timing and checks

Each sample has 96 sequences. Untimed warmups precede four paired
repetitions per sequence, twice in each order. Every run starts with
a fresh model. Timing starts before policy and model construction and
includes parameter updates, all 18 verified solves and saving the
solutions. It excludes data generation, the reference LP, independent
audits and analysis. The machine and solver settings match the
[six-solve study](README.md#six-consecutive-solves). These timings
exclude the external audit timed in the earlier product-mix experiment.

Take the median of four end-to-end times for each policy on each sequence.
Divide the cost-aware median by the unlimited median, then take the
geometric mean of these paired ratios. A win requires a strictly smaller
median. The 95% intervals are percentile ranges from 10,000 bootstrap
resamples of starting LPs within each family, keeping the two update sizes
together. Repetitions never count as additional instances. Intervals
describe variation across synthetic instances on this machine, with no
adjustment for multiple comparisons. Timing affects cost-aware decisions
and can also vary on unchanged inputs.

Both samples use one native LP build per run. Each solve checks for
optimal status, verification of every original row, consistent promotion
decisions and native row, column and cut counts. A separate CVXPY model
constructs the full robust counterpart directly and solves it with HiGHS.
Each solution is independently checked against the variable bounds,
equalities, objective and robust limits by sorting losses and adding
the two largest positive exposures and half the third. The benchmark
rejects an objective spread above 1e-6 at any step across all eight
timed runs and the reference solution.

### Reproduce

Run from the checkout with locked development dependencies. The first
three commands analyze the saved data. The last two time new runs and
require fresh output paths.

```bash
uv run --locked python benchmarks/promotion_families.py --summarize docs/benchmark_validation/budget/families.csv
uv run --locked python benchmarks/promotion_families.py --replication --summarize docs/benchmark_validation/budget/families_replication.csv
uv run --locked python benchmarks/promotion_families.py --pooled docs/benchmark_validation/budget/families.csv docs/benchmark_validation/budget/families_replication.csv
uv run --locked python benchmarks/promotion_families.py --csv tmp/benchmarks/families.csv
uv run --locked python benchmarks/promotion_families.py --replication --csv tmp/benchmarks/families_replication.csv
```
