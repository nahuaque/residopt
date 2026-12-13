# Releasing residopt

## Check the candidate

1. Update the version in `pyproject.toml`, refresh `uv.lock` with `uv lock`,
   and document behavior changes and migrations in `CHANGELOG.md`.
   Replace the candidate's unreleased marker with the release date before tagging.
2. From the repository root, run the same checks as CI. Use a fresh output
   directory so old distributions cannot be uploaded by mistake.

   ```bash
   bash scripts/check_release.sh "$(mktemp -d)"
   ```

   The script checks the lockfile, lint, formatting and tests. It builds the
   wheel from the source archive, checks both with Twine and runs a verified
   hybrid solve from each installed archive without development dependencies.
   The production example checks sparse LP batching, a deferred capacity
   that binds after a margin change and persistent HiGHS reuse across
   three verified solves. The adaptive budget example checks that a second
   violation replaces a scenario cut with a permanent LP and that the next
   solve reuses it. The LP selector example checks that two active budget
   rows with different widths take different initial strategies, then
   verifies promotion on a margin change. The repeated spectral example checks
   batched compilation, retained cuts, objective agreement and local timing
   estimates. Which plan the example selects can vary by machine.
3. Check that the version is unused on [TestPyPI](https://test.pypi.org/project/residopt/)
   and [PyPI](https://pypi.org/project/residopt/). Review, commit and push the changes,
   then wait for the Python 3.13 and 3.14 jobs to pass on the release commit.

## Publish from the tag

1. Create and push an annotated tag named `v<version>` on that commit.
   The tag alone does not publish. Both workflow targets check the tag against
   the package version.
2. Run [Publish Python package](https://github.com/nahuaque/residopt/actions/workflows/publish.yml)
   manually on that tag with `target=testpypi`. For 0.3.0 use
   `gh workflow run publish.yml --ref v0.3.0 -f target=testpypi`.
3. Check the rendered project page and both files. Test the staged wheel in
   a temporary environment. Use TestPyPI only for the package itself and
   resolve its dependencies from PyPI.

   ```bash
   version=$(uv version --short)
   stage=$(mktemp -d)
   uvx pip download --no-deps --only-binary=:all: --dest "$stage" \
     --index-url https://test.pypi.org/simple/ "residopt==$version"
   uv run --no-project --isolated --with "$stage"/residopt-*.whl \
     python -I examples/robust_hybrid.py
   uv run --no-project --isolated --with "$stage"/residopt-*.whl \
     python -I examples/repeated_spectral.py
   ```

4. Dispatch the workflow again on the same tag with `target=pypi`. It builds
   and checks fresh archives. Review the commit and build results before
   approving the `pypi` environment. Confirm both files on PyPI and repeat
   the install check with `--with "residopt==$version"`.

Each index needs its own [Trusted Publisher](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)
for `nahuaque/residopt`, `publish.yml` and the matching environment
(`testpypi` or `pypi`). If an
upload fails, check which files reached the target before retrying. The
workflow treats an existing file as an error.
