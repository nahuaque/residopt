"""Check the mechanism of the separation gap as well as the round counts."""

from io import StringIO
from pathlib import Path

import numpy as np
import pytest

from benchmarks import separation_gap as gap
from residopt._highs import PersistentHighs


@pytest.mark.parametrize("capacity", [0, 1])
@pytest.mark.parametrize("future", ["A", "B"])
@pytest.mark.parametrize("policy", gap.POLICIES)
def test_master_path_and_scenarios(monkeypatch, capacity, future, policy):
    m = 4
    vertices = []
    pools = []
    solve = PersistentHighs.solve

    def trace(highs, problem, x, pool):
        value = solve(highs, problem, x, pool)
        vertices.append(x.value.copy())
        pools.append({cut.key() for cut in pool.values()})
        return value

    monkeypatch.setattr(PersistentHighs, "solve", trace)
    gap.run(m, capacity, future, policy)

    p, q, z = 0, 1, 2
    a = list(range(3, 3 + m))
    b = list(range(3 + m, 3 + 2 * m))
    s = 3 + 2 * m
    update = {
        ("A", "keep"): a,
        ("A", "promote_a"): [],
        ("A", "unlimited"): [],
        ("B", "keep"): [z],
        ("B", "promote_a"): b,
        ("B", "unlimited"): b[:2],
    }[future, policy]
    path = [p, q, s, *update, s]
    expected = np.eye(s + 2)[path]
    expected[:, -1] = [i == z or i in b for i in path]
    np.testing.assert_allclose(vertices, expected, atol=gap.TOLERANCE, rtol=0)

    # Scenario coordinates index only nonzero deviations of the given atom.
    def cut_a(i):
        return ("A", tuple(np.eye(m + 3)[i]))

    def cut_b(i):
        return ("B", tuple(np.eye(m)[i]))

    prefix = {cut_a(p), cut_a(q)} if policy == "keep" else set()
    assert pools[:4] == [set(), {cut_a(p)}, prefix, prefix]
    if future == "A":
        assert pools[-1] == prefix | {cut_a(i) for i in update}
    elif policy == "keep":
        # Both rows cut z in the same round. B's last coordinate is t.
        assert pools[-1] == prefix | {cut_a(z), cut_b(m - 1)}
    elif policy == "promote_a":
        # All m distinct B cuts, with the aggregate cut arriving last.
        for i in range(1, m + 1):
            assert pools[3 + i] == {cut_b(j) for j in range(i)}
    else:
        assert pools[-2:] == [{cut_b(0)}, set()]


def test_saved_counts_reproduce():
    saved = Path(__file__).resolve().parents[1] / "docs/benchmark_validation/budget"
    output = StringIO()
    gap.write_csv(gap.experiment(), output)
    assert output.getvalue() == (saved / "separation_gap.csv").read_text()


def test_minimum_width():
    with pytest.raises(ValueError, match="m >= 2"):
        gap.run(1, 1, "B", "promote_a")
