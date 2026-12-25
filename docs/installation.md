# Installation

## Requirements

Python ≥ 3.9 with:

- numpy ≥ 1.21
- scipy ≥ 1.7
- pandas ≥ 1.3
- matplotlib ≥ 3.4
- networkx ≥ 2.6

## Install from source

From the cloned repository root (or an extracted source release), run:

```bash
python -m pip install .
```

For the development toolchain (tests, coverage, linting):

```bash
pip install -e ".[dev]"
```

## Verify the installation

```python
import ordinal_pnm as op
print(op.__version__)            # 0.1.1
m = op.OrdinalPNM(["a", "b"], 5)
print(op.exact_distribution(m).sum())   # 1.0
```

Run the test suite:

```bash
pytest
```

## Optional: reproducible environments

The exact dependency versions used for the validation study reported in the
accompanying manuscripts were frozen with `pip freeze` from a Python 3.12
environment (numpy 2.1, scipy 1.14, pandas 2.2, matplotlib 3.9,
networkx 3.6). Any recent versions satisfying the constraints above are
expected to reproduce the same results when the same seeds are used.
