# Contributing to Agronomy

Thank you for your interest in Agronomy! Contributions of all kinds are welcome:
bug reports, questions, documentation, configs and code.

Agronomy runs Hydra-configured train-and-grow experiments on top of
[GroMo](https://github.com/growingnet/gromo). If your change needs a change in GroMo
itself, see
[Developing against a development version of GroMo](#developing-against-a-development-version-of-gromo).

## Questions, bugs and ideas

- Bugs and feature requests: open an
  [issue](https://github.com/growingnet/agronomy/issues/new). For a bug, give the
  config and the command line that reproduce it, and the versions of agronomy,
  gromo, PyTorch and Python.
- Questions and ideas: open an issue as well.

For larger changes, open an issue first, so that we can agree on the approach before
you write the code.

## Development setup

1. Fork the repository on GitHub, clone your fork, replacing `$USER` with your
   GitHub username, and add the main repository as `upstream`:

   ```bash
   git clone git@github.com:$USER/agronomy.git --origin origin
   cd agronomy
   git remote add upstream git@github.com:growingnet/agronomy.git
   git remote set-url --push upstream no-pushing
   git fetch upstream
   git branch --set-upstream-to=upstream/main main
   ```

2. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), for
   example with `curl -LsSf https://astral.sh/uv/install.sh | sh`.

3. Install the package, its dependencies and the pre-commit hooks:

   ```bash
   uv sync                  # package + default group `dev` (pytest, pre-commit, ty)
   uv run pre-commit install
   ```

   Optional parts, to add to the `uv sync` command (they can be combined):

   | Option | Installs | Needed for |
   |---|---|---|
   | `--all-extras` | `wandb`, `slurm` extras | Weights & Biases tracker, SLURM launcher |
   | `--group doc` | Sphinx and its extensions | building the documentation |
   | `--group eeg` | `agronomy-eeg` | the EEG use case in `use_cases/eeg` (a uv workspace member) |

   For example: `uv sync --all-extras --group doc --group eeg`.

   The versions of all dependencies, including `ty`, are locked in `uv.lock`. By
   default gromo is installed from the `main` branch of its repository (the commit is
   locked in `uv.lock`).

## Making changes

1. Create a branch from an up-to-date `main`:

   ```bash
   git fetch upstream
   git switch -c <branch-name> upstream/main
   ```

2. Make your changes, with tests and documentation (details below).

3. Add an entry to the changelog, run the checks, push and open a pull request.

### Checks

The CI runs the following checks. Run them locally before pushing:

| Check | Command | CI workflow |
|---|---|---|
| ruff (check and format), pydoclint, codespell, generic hooks | `uv run pre-commit run --all-files` | `lint.yml` |
| Types ([ty](https://docs.astral.sh/ty/)) | `uv run ty check` | `ty.yml` |
| Tests | `uv run pytest` (add `--cov` for the coverage) | `tests.yml`, Python 3.11 to 3.13 |
| EEG use-case tests | `uv run --group eeg pytest use_cases/eeg/tests` | `tests.yml` |
| Documentation | `uv run make -C docs html SPHINXOPTS="-W --keep-going"` | `doc.yml` |

Notes:

- The pre-commit hooks run at each commit once installed. The versions of ruff,
  pydoclint and codespell are pinned in `.pre-commit-config.yaml` and updated monthly
  by Dependabot. The hook `no-commit-to-branch` forbids committing on `main`: work on
  a branch.
- `ty` is run from the project environment (it must resolve the imports of torch,
  gromo, ...), so its version is the one locked in `uv.lock`.
- The EEG tests and the documentation need the dependency groups `eeg` and `doc`
  (`uv sync --group eeg --group doc`). The documentation is built in
  `docs/build/html/`: open `docs/build/html/index.html`. Warnings are errors.
- Pull requests are checked on Python 3.11, 3.12 and 3.13.

### Code style

- Code is formatted and linted with [ruff](https://docs.astral.sh/ruff/) (line length
  90, rule set in `pyproject.toml`).
- Public functions and classes have type annotations and
  [numpydoc](https://numpydoc.readthedocs.io/en/latest/format.html)-style docstrings,
  checked by [pydoclint](https://jsh9.github.io/pydoclint/).

#### Lint and type debt of the moved code

Most of the code was moved from a previous internal repository and does not yet meet
the standards above. To keep the checks green without hiding new problems, the known
debt is listed explicitly:

- `pyproject.toml`, `[tool.ruff.lint.per-file-ignores]`: the ruff rules ignored for
  each moved file (missing docstrings, unused arguments, broad excepts, ...);
- `pyproject.toml`, `[[tool.ty.overrides]]`: the moved files for which some ty rules
  are ignored;
- `pydoclint-baseline.txt`: the pydoclint violations that already exist. Only new
  violations fail. Violations that are fixed disappear from this file the next time
  pydoclint runs on it (run `uv run pre-commit run pydoclint --all-files`, then commit
  the updated file).

The rule is:

- **New code must be fully clean**: no new file in these lists, no new `# noqa`,
  `# type: ignore` or baseline entry.
- **When you clean a moved file, remove it from these lists** in the same pull
  request, so that the file cannot regress.

### Tests

Tests use [pytest](https://docs.pytest.org/) and live in `tests/`:

```bash
uv run pytest                                    # all tests
uv run pytest tests/test_configs.py              # one module
uv run pytest tests/test_smoke.py                # tiny end-to-end CPU run (about 10 s)
uv run pytest --cov --cov-report=term-missing    # with the coverage
```

The use-case tests live next to their code (`use_cases/eeg/tests`) and need the
corresponding dependency group.

### Configs

The Hydra configs are packaged with agronomy, in `src/agronomy/configs/`: one
sub-folder per config group (`model/`, `optimizer/`, `growing/`, `schedule/`,
`tracker/`, ...) and top-level configs (`gradmax_wrn.yaml`, `eeg_growth.yaml`, ...)
that select one option per group and are run with `agronomy --config-name=<name>`.

To add a config:

1. Add the YAML file in the right group folder (a new option of a group), or a new
   top-level file in `src/agronomy/configs/` that composes groups through its
   `defaults:` list.
2. A top-level config is picked up automatically by the composition test in
   `tests/test_configs.py`, which composes it and resolves its interpolations. Add its
   name to the set in `test_expected_configs_are_shipped`, and add a specific test
   there if the config has a particular structure.
3. If it is a use case that reproduces a paper or needs its own code, document it
   as a page of `docs/source/reproducing/` (one page per paper, listed in its
   `index.md`) and in `use_cases/README.md`.

### Documentation

The documentation is built with Sphinx (MyST for Markdown pages, numpydoc for the
API) from `docs/source/`. It is published at
<https://growingnet.github.io/agronomy/> on each push to `main`. This page is
included from `CONTRIBUTING.md` at the root of the repository, so edit that file, not
`docs/source/contributing.md`.

### Changelog

Add an entry to [docs/source/whats_new.rst](docs/source/whats_new.rst), in the
"Develop branch" section, under "Enhancements", "Bugs" or "API changes" (for
backward-incompatible changes):

```rst
- Short description of the change (:gh:`123` by `Your Name`_)
```

where `123` is the number of your pull request, and your name is defined once at the
end of the file: `.. _Your Name: https://github.com/<your-username>`. A CI check
(`whats-new.yml`) requires this entry; maintainers can add the `no changelog` label to
pull requests that do not need one (documentation, CI, dependency updates, ...).

## Developing against a development version of GroMo

By default `pyproject.toml` installs gromo from its `main` branch:

```toml
[tool.uv.sources]
gromo = { git = "https://github.com/growingnet/gromo", branch = "main" }
```

and `uv.lock` records the exact commit. To develop agronomy together with a gromo
change that is not on `main` yet (a local branch, a pull request, an experiment),
check gromo out **in a parallel folder** and install it in editable mode:

```
<parent>/gromo       # git clone of growingnet/gromo, on any branch
<parent>/agronomy    # this repository
```

```bash
cd <parent>
git clone git@github.com:growingnet/gromo.git    # or your fork
cd agronomy
```

All commands below are run from the root of agronomy (`<parent>/agronomy`), so that
`../gromo` is the gromo checkout. In all cases, edits made in `../gromo` are seen
immediately by agronomy, without reinstalling, because gromo is installed in editable
mode: `gromo.__file__` points into `<parent>/gromo/src/gromo/`.

To check which gromo is used:

```bash
uv run python -c "import gromo; print(gromo.__file__, gromo.__version__)"
```

(with the options of the workflow you use, see below). With the default set-up, the
file is in `.venv/lib/python3.*/site-packages/gromo/`.

### A. One command at a time: `--with-editable` (recommended for occasional use)

```bash
uv run --with-editable ../gromo pytest tests/test_package.py tests/test_configs.py
uv run --with-editable ../gromo agronomy --config-name=<config> [overrides...]
uv run --with-editable ../gromo python -c "import gromo; print(gromo.__file__)"
```

uv overlays the editable gromo on top of the project environment for this command
only. Nothing is modified: neither `.venv`, nor `pyproject.toml`, nor `uv.lock`, and
nothing can be committed by mistake. The cost is to type the option each time (use a
shell alias, e.g. `alias uvg='uv run --with-editable ../gromo'`).

Pitfalls:

- The path is relative to the current directory: run from the agronomy root.
- It applies to one command: a plain `uv run ...` afterwards uses the locked git
  gromo again. In particular, `uv run pre-commit` is unaffected (fine: linting does
  not import gromo).
- `uv run --group eeg --with-editable ../gromo ...` works too (the EEG use case
  imports the editable gromo).
- We did not check that `uv run --with-editable ../gromo ty check` makes ty resolve
  the imports in `../gromo`.

### B. Persistent: `uv pip install -e` and `--no-sync` (recommended for sustained work)

```bash
uv sync                          # the usual environment (with the groups you need)
uv pip install -e ../gromo       # replaces the git gromo of .venv by the checkout
export UV_NO_SYNC=1              # or add `--no-sync` to each `uv run`
uv run pytest                    # now uses ../gromo
```

Without `UV_NO_SYNC=1`, write `uv run --no-sync pytest`. The installed gromo is the
editable checkout (`gromo.__file__` is in `../gromo/src/gromo/`) and the tests pass.

Pitfalls:

- **A plain `uv run` or `uv sync` reverts to the locked git gromo.** uv sees that
  the installed gromo does not match `uv.lock` and reinstalls the git version
  (`- gromo (from file:///.../gromo)`, `+ gromo (from git+https://...)`). This is
  also the case for `uv sync --inexact`. If you see that your changes in gromo have
  no effect, this is the reason: check `gromo.__file__`, and run
  `uv pip install -e ../gromo` again.
- Therefore keep `UV_NO_SYNC=1` exported in the shell where you work (and unset it
  when you want to sync again), and do not run `uv sync` before you finish.
- `--no-sync` also means that changes in `pyproject.toml` or `uv.lock` are not
  applied. When the dependencies of agronomy change, unset `UV_NO_SYNC`, run
  `uv sync`, then install gromo again.
- To go back to the locked gromo: `unset UV_NO_SYNC; uv sync`.
- If gromo adds a dependency, install it yourself (`uv pip install <package>`), or
  re-run `uv pip install -e ../gromo`, which also installs its dependencies.

### C. Switching the source in `pyproject.toml` (not recommended)

This is what the previous internal repository did. In `pyproject.toml`, replace the
source of gromo:

```toml
[tool.uv.sources]
gromo = { path = "../gromo", editable = true }
```

then `uv sync`. Every `uv run` and `uv sync` then keeps the editable gromo: there is
no revert, and the usual commands work unchanged (tested: `uv run pytest`).

Pitfalls:

- `uv.lock` is rewritten (`source = { editable = "../gromo" }` for gromo, in the
  `agronomy` package and in `agronomy-eeg`, which inherits the source from the
  workspace root; the locked commit and the gromo metadata change), together with
  `pyproject.toml`. **These changes must never be committed**: the locked
  dependency would point to a path that exists only on your machine.
- Revert before committing, and re-sync:

  ```bash
  git checkout pyproject.toml uv.lock
  uv sync
  ```

  Do not use `git add -A` or `git commit -a` while the change is in place. If you
  must change dependencies in the meantime, do it in a separate state of the working
  tree (`git stash`), or prefer the workflows A and B.
- `uv run --locked` and `uv sync --locked` pass only when the lock file matches
  `pyproject.toml`: both were consistent in our test, as long as `uv.lock` is the
  rewritten one.

### Summary

| Workflow | Modifies | Plain `uv run`/`uv sync` | Risk |
|---|---|---|---|
| A. `uv run --with-editable ../gromo` | nothing | uses the git gromo | none, but verbose |
| B. `uv pip install -e ../gromo` + `UV_NO_SYNC=1` | `.venv` only | **reverts to the git gromo** | silent revert if you forget `--no-sync` |
| C. source `path` in `pyproject.toml` | `pyproject.toml`, `uv.lock` | keeps the editable gromo | committing the lock by mistake |

When your agronomy change depends on a gromo change, merge the gromo change first
(agronomy follows the `main` branch of gromo), then update the locked commit with
`uv lock --upgrade-package gromo` in your pull request.

## Pull requests

- Push your branch to your fork and open a pull request to
  `growingnet/agronomy:main`. Draft pull requests are welcome to get early feedback.
- Pull requests are squash-merged: their title becomes the commit message on `main`.
  Write it in the [Conventional Commits](https://www.conventionalcommits.org/)
  format, for example `feat: ...`, `fix: ...`, `docs: ...`, `test: ...`,
  `refactor: ...`, `build: ...` or `ci: ...`.
- The CI runs the tests, the linters, the type checker and the documentation build,
  and requires a changelog entry (see above). A pull request needs the approval of a
  maintainer to be merged.
- Make sure that `pyproject.toml` and `uv.lock` do not contain a local gromo path.
- You remain responsible for the code you contribute, whatever tools you use to
  write it: make sure that you understand it, that it works, and that you have the
  right to contribute it.

## Licence

Contributions are accepted under the project licence,
[GPL-3.0-or-later](https://github.com/growingnet/agronomy/blob/main/LICENSE).

## Maintainers: releases

Dependency updates (pre-commit hooks, GitHub Actions, `uv.lock`) are proposed monthly
by Dependabot. To release:

1. Set the new version in `__version__` in `src/agronomy/__init__.py` (the single
   source of the package version), move the "Develop branch" entries of
   `docs/source/whats_new.rst` to a new section, and merge the pull request.
2. Optional dry run: run the workflow "Publish to PyPI" manually from the Actions
   tab. A manual run uploads to TestPyPI.
3. Publish a GitHub release whose tag is `v<version>` (e.g. `v0.1.0`). The workflow
   `publish.yml` builds the sdist and the wheel (`uv build --no-sources`, i.e. as PyPI
   users get them, without `[tool.uv.sources]`), checks that the tag matches
   `__version__`, and uploads to PyPI with
   [trusted publishing](https://docs.pypi.org/trusted-publishers/) (no token stored),
   after approval of the `pypi` environment.
