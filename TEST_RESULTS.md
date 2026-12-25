# Test and Validation Results — Ordinal PNM 0.1.1

## Automated tests (verified 24 December 2026)

- Source-tree test suite: **80/80 passed** on Python 3.13.5 (25.99 s).
- Freshly built wheel `ordinal_pnm-0.1.1-py3-none-any.whl` installed into an isolated target directory: **80/80 passed** (29.38 s).
- The test suite was run with the package imported from the source `src/` directory for the source run and from the isolated installation target for the wheel run.
- The test suite covers model specification, exact probabilities, simulation, preprocessing, estimation, diagnostics, and validation regressions.

Commands:
```bash
PYTHONPATH=src python -m pytest -q -o addopts= tests
python -m pip wheel --no-build-isolation --no-deps -w dist .
python -m pip install --no-deps --target /tmp/ordinal-pnm-wheel dist/ordinal_pnm-0.1.1-py3-none-any.whl
PYTHONPATH=/tmp/ordinal-pnm-wheel python -m pytest -q -o addopts= tests
```

## Example execution

- `examples/act_of_god_example.py`: completed successfully after the 0.1.1 label correction; generated the conditional-probability, synthetic-data, fitted-edge, external-field, and alignment outputs.
- `examples/simulated_ordinal_data.py`: completed successfully and generated `simulated_model.json` and `simulated_ordinal_data.csv`.
- `examples/fit_ordinal_pnm.py`: successfully completed in the preceding 0.1.0 verification run; the script itself was unchanged in 0.1.1. A separate 0.1.1 six-node simulation/MPLE/held-out-score excerpt was executed successfully and is included in the manuscript.
- The end-to-end `paper/tools/run_validation.py` was not rerun in this environment because its run exceeded the interactive execution time limit. Its archived JSON and figures are retained as the source of the manuscript's validation values; those archived values are not represented as a fresh 0.1.1 rerun.

## Numerical validation retained from the archived study

- Sampler stationarity across three small models: configuration-level TV distances .008–.031; marginal TV distances ≤ .011.
- Ridge MPLE edge RMSE: .136 at n = 250, decreasing to .037 at n = 4,000; one synthetic dataset per sample size.
- Exact MLE versus MPLE: maximum absolute edge difference ≤ .000241 in three tested small-network simulations.
- Bayesian pseudo-posterior: edge RMSE .067; maximum split-R-hat approximately 1.001; minimum ESS approximately 3,778.
- Hysteresis was **not demonstrated** in the explored synthetic regimes (maximum reported gap approximately .001).
- Interval counts are descriptive counts from single synthetic datasets at each sample size, not repeated-sampling coverage estimates.

## Scope caveats

- The Bayesian method targets a conditional pseudo-posterior, not a posterior from the full joint likelihood.
- No repeated-sampling confidence-interval coverage study is claimed.
- Testing was performed in the available Python 3.13.5 environment; cross-version public CI has not been independently observed.
- No public repository, Zenodo DOI, or PyPI release is claimed in this package.
