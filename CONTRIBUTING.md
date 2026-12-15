# Contributing

Issues and pull requests are welcome.

## Setup

```bash
bash setup.sh
source .venv/bin/activate
```

## Before opening a pull request

```bash
ruff check .
pytest
```

- Keep `constants.py` free of imports from the rest of the package, and keep controllers independent of MuJoCo; see [docs/architecture.md](docs/architecture.md).
- A change that affects the simulation or the reward changes the benchmark. Say so in the pull request, and re-run `python scripts/evaluate.py --episodes 300` so that the numbers in the README stay true.
- New behaviour needs a test in `tests/`.
