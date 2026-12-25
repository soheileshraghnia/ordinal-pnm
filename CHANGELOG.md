## [0.1.1] — 2026-12-24

- Corrected the printed `awareness_of_God` node label in the synthetic R/S example.
- No mathematical, estimator, sampler, or public-API behavior changed.
- Re-ran the 80-test automated suite against the source tree on Python 3.13.5.

# Changelog

All notable changes to this project are documented in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the
project adheres to [Semantic Versioning](https://semver.org/).

## [0.1.0] — 2026-10-18

### Corrected before submission review (2026-10-19)
- Corrected Bayesian independence-Metropolis proposals to include the
  Hastings proposal-density ratio q(current)/q(proposed); added a detailed-
  balance regression test.
- Replaced the prohibitively slow restricted-subproblem LASSO path with monotone
  accelerated proximal gradient, backtracking, and proximal-KKT convergence checks;
  made the ESS calculation FFT-based to avoid excessive runtime.
- Clarified that interval-cover counts from one simulated dataset per sample
  size are descriptive and are not repeated-sampling coverage estimates.
- Corrected tutorial wording on category coding and proposal invariance.

### Added
- `OrdinalPNM` model: per-element ordered categories, symmetric interaction
  matrix, category thresholds, alignment weight beta, interaction multiplier
  J, raw and centered codings, edge masks, JSON serialization.
- Exact computations: partition function, joint distribution, marginals,
  pairwise expectations, GPCM view of the conditionals.
- Equilibrium samplers: Glauber (single-site Gibbs) and Metropolis-Hastings;
  context-field response and up/down sweeps; alignment sweeps over beta and h.
- Estimation: penalized maximum pseudo-likelihood (ridge; lasso with
  EBIC-selected lambda path using accelerated proximal gradient);
  exact maximum likelihood for small networks; Bayesian pseudo-posterior
  with Cauchy priors and Laplace-preconditioned Metropolis-Hastings.
- Diagnostics: split-R-hat, effective sample size, total-variation distance,
  bootstrap edge stability, held-out conditional log-score, pseudo-likelihood
  AIC/BIC.
- Preprocessing: `OrdinalData` container with validation, sparse-category
  checks, monotone harmonization, reverse coding, complete-case handling.
- Visualization: network, thresholds, category probabilities, traces,
  recovery, alignment heatmap, field-response and sweep plots.
- Test suite (80 tests) covering analytic derivatives, sampler stationarity,
  GPCM equivalence, parameter recovery, and data validation.
- Examples (synthetic data, full fitting workflow, Act of God case study).
