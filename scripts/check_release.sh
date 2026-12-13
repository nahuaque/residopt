#!/usr/bin/env bash
# Run from a checkout. Choose a fresh output directory to avoid mixing releases.
set -euo pipefail

dist=${1:-dist}
version=$(uv version --short)
wheel="$dist/residopt-$version-py3-none-any.whl"
sdist="$dist/residopt-$version.tar.gz"

shopt -s nullglob
existing=("$dist"/*)
if (( ${#existing[@]} )); then
    echo "Choose an empty distribution directory. Found files in $dist." >&2
    exit 1
fi

uv sync --locked --group dev
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest -q

# The default build produces the wheel from the source distribution.
uv build --no-sources --out-dir "$dist"
artifacts=("$dist"/*)
if (( ${#artifacts[@]} != 2 )) || [[ ! -f "$wheel" || ! -f "$sdist" ]]; then
    echo "Expected only $wheel and $sdist." >&2
    exit 1
fi
uvx twine@7.0.0 check --strict "$wheel" "$sdist"

# Install each archive without the checkout, development group or benchmark extra.
for archive in "$wheel" "$sdist"; do
    echo "Testing $archive"
    uv run --no-project --isolated --with "$archive" python -I - "$version" <<'PY'
import importlib.metadata
import runpy
import sys

installed = importlib.metadata.version("residopt")
if installed != sys.argv[1]:
    raise SystemExit(f"Unexpected installed version {installed}")
runpy.run_path("examples/robust_hybrid.py", run_name="__main__")
runpy.run_path("examples/budgeted_production.py", run_name="__main__")
runpy.run_path("examples/adaptive_budget.py", run_name="__main__")
runpy.run_path("examples/lp_selector.py", run_name="__main__")
runpy.run_path("examples/repeated_spectral.py", run_name="__main__")
PY
done
