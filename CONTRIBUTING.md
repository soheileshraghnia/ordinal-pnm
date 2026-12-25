# Contributing to ordinal-pnm

Thank you for considering a contribution.

## Development setup

Extract the supplied `ordinal-pnm-0.1.1` source archive, enter its project
root, then run:

```bash
python -m pip install -e ".[dev]"
pytest
```

A public source repository has not yet been created for this release.

## Ground rules

1. **Mathematical fidelity first.** Every change to `models.py`,
   `probabilities.py`, or `estimation.py` must preserve the documented
   correspondence between the code and the equations in
   `docs/mathematical_background.md`. If you change an equation's
   implementation, update the documentation and the tests together.
2. **Tests are not optional.** New features require tests; bug fixes require
   a regression test that fails on the old code.
3. **Derivative checks.** Any change to likelihood/gradients/Hessians must
   keep `test_pseudo_gradient_matches_numerical` and
   `test_pseudo_hessian_matches_numerical` passing.
4. **No silent model changes.** The Ordinal PNM is *not* the Blume-Capel
   PNM: do not introduce BC-specific terms (quadratic costs, zero-zero
   coordination) without an explicit, documented modeling decision.
5. **Documentation.** Public API changes require matching updates to
   `docs/api_reference.md` and, where relevant, `docs/limitations.md`.

## Workflow

- Fork, create a feature branch, open a pull request.
- Keep pull requests focused; describe the change and its rationale.
- CI (pytest + flake8) must pass before review.

## Reporting issues

Please include a minimal reproducible example, package version, Python
version, and (for numerical issues) the random seed.
