# CLAUDE.md — striker (branch isaac-dev)

How to work on this fork of striker, a ray-striking radiative transfer code for 3D GCMs.

- Goals and what counts as success and failure: `oracle.md`. Read it before planning work.
- Methods tried and their results: `notes.md`. Search it before trying a method.
- Open work: `todo.md`.

## Layout

- This repository is a clone of https://github.com/elizakempton/striker (remote `origin`), pushed to the fork
  https://github.com/imalsky/striker (remote `fork`). The work is on branch `isaac-dev`. The local branch
  `python-jax` follows upstream.
- The checkout sits in a workspace folder, one level up, that is not in git. notes.md and todo.md cite paths
  there:
  - `data/`: the opacity tables built for striker, one folder per table. notes.md, "What data/ holds", lists them.
  - `checks/`: the proofs that a clean-up changes no result. `checks/golden/run.sh <commit>` compares six saved
    output sets (795 arrays) bit for bit on CPU; `checks/kernels/run.sh <old> <new>` compares the CUDA and Pallas
    kernels' outputs between two commits on a GPU. The golden scripts import the test helpers by module name: keep
    them, or update the script in the same change. `checks/suites/` runs the full CPU suite or the GPU test files
    on an export of one commit; `checks/ast/astdiff.py OLD NEW` compares two commits' code, ignoring comments and
    line numbers.
  - `runs/<topic>/`: the scripts and logs notes.md cites, one folder per topic. A script there is a record of its
    run: it names the paths and the commit of that time.
  - `figures/` and `scratch/` (throwaway).
- The workspace has its own CLAUDE.md, not in git, with the machines, the paths and how the copies are kept in
  step.

## Setup and commands

The workspace's env `.venv` (Python 3.12, made with `uv venv`) holds striker installed editable with its `test`,
`tables` and `docs` extras. Run from this folder:

```bash
uv pip install --python ../.venv/bin/python -e ".[test,tables,docs]"   # rebuild the env
JAX_PLATFORMS=cpu STRIKER_COMPILATION_CACHE=0 ../.venv/bin/python -m pytest -q
```

- On Apple silicon keep `JAX_PLATFORMS=cpu`: JAX's Metal backend has no float64.
- Importing striker turns on a JAX compile cache in `~/.cache/striker_jax`; `STRIKER_COMPILATION_CACHE=0` turns
  it off.
- The tutorials and 55 tests need `tutorials/tutorial_data/` (~56 MB), which is not in the repository and not yet
  published (the download script holds placeholders). Without it those tests skip.
- Build the docs with the same Python: `-m sphinx -b html --keep-going docs <output folder>`. The four notebooks
  need pandoc. Without it add `-D exclude_patterns=_build,tutorials/*.ipynb`, which leaves 4 warnings for the
  missing pages.

## Rules

- striker is not the maintainer's repository. Push to `fork` (`isaac-dev`) at natural points. Never push to
  `origin` unless asked; changes reach it through a pull request.
- `CLAUDE.md`, `oracle.md`, `notes.md` and `todo.md` are this fork's working files. Leave them out of a pull
  request to the maintainer.
- The repository is public: these four files hold technical facts only (no private paths, host names or personal
  names).
