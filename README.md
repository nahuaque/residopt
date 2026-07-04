residopt
========

First-cut research prototype for residual compilation of robust optimization
atoms into solver-facing CVXPY models.

Implemented templates:

- Ellipsoidal linear support constraints as exact SOCP certificates.
- Budget-uncertainty support constraints as exact LP certificates.
- Single quadratic payloads over ellipsoids as exact S-lemma SDP certificates.
- Certificate labels and propagation: exact, upper envelope, relaxation, oracle.
- A simple compile-or-oracle cost rule for partial compilation.

Run the Section 7-style robust conic regression example:

```bash
uv run python examples/robust_regression.py
```

Run tests:

```bash
uv run python -m unittest discover -s tests
```

The prototype is intentionally small. It exposes the core research loop from
`docs/ResidualCompilation.pdf`: match robust atoms, emit deterministic conic
constraints with a certificate, and keep enough cost metadata to decide when an
atom should stay behind a pessimizing oracle instead of being compiled.
