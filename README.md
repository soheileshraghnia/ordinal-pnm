# ordinal-pnm

**Ordinal Probabilistic Network Models (Ordinal PNMs) for psychological and behavioral research.**

`ordinal-pnm` is an open-source Python package for specifying, simulating,
estimating, and validating networks of **ordered categorical** variables —
Likert-type items, graded ratings, ordered intensity codings. It implements
the *Ordinal Model* of the nine-model taxonomy of probabilistic network
models (PNMs) proposed by Finnemann, Waldorp, Borsboom, Marsman, and van der
Maas (2026, *Psychological Methods*), following the ordinal formulation of
Marsman, van den Bergh, and Haslbeck (2025, *Psychometrika*).

The package is **general purpose**: it applies to any set of ordinal
variables — symptoms, attitudes, emotions, coping behavior, quality-of-life
ratings, or momentary religious/spiritual states. The *Act of God* research
program on momentary spirituality/religiosity (see `examples/act_of_god_example.py`)
is one application, not a restriction.

## The model in one minute

Each element `i` of a network of `N` elements carries an ordered state

```text
x_i ∈ {1, ..., h_i}          (ordered categories, distances undefined)
```

The energy function (Hamiltonian) is

```text
H(x) = -J Σ_{i<j} ω_ij v(x_i) v(x_j)  -  Σ_i Σ_{c=1}^{h_i} α_ic I(x_i = c)
        └── Ising-like interaction ──┘   └── Potts-like category thresholds ─┘
```

and configurations follow the Boltzmann distribution

```text
P(X = x) = exp(-β H(x)) / Z ,     Z = Σ_x exp(-β H(x))
```

with the alignment weight `β`. The conditional distribution of one element
given the rest is of the **generalized partial credit** form with a
*network score* `s_i = Σ_j ω_ij v(x_j)` replacing the person ability — the
psychometric bridge documented by Marsman et al. (2025).

`v(c)` is the numeric coding of the ordered categories (default: the raw
codes `1..h`; alternatively the centered coding `-1..1` that Finnemann et
al. (2026) use for ordinal dynamics — important when interactions of
opposite sign are theoretically meaningful).

This is **not** the Blume–Capel PNM: there is no quadratic cost term, no
distinguished zero state, and no zero–zero coordination term.

## Installation

```bash
# Extract the supplied ordinal-pnm-0.1.1 source archive and enter its root.
python -m pip install .
# For development and tests:
python -m pip install ".[dev]"
pytest
```

A public repository URL and archival DOI have not yet been assigned to this
release. Until those are created by the maintainers, cite the version and
license from this source archive and do not use a guessed repository URL.

Requires Python ≥ 3.9 with NumPy, SciPy, pandas, NetworkX, and Matplotlib.

## Quick start

```python
import numpy as np
import ordinal_pnm as op

# a model of three ordinal states (5-point scales), centered coding
model = op.OrdinalPNM(
    ["worry", "sleep_quality", "mood"], n_categories=5,
    omega=np.array([[0, -0.35, 0.30],
                    [-0.35, 0, 0.45],
                    [0.30, 0.45, 0]]),
    thresholds=[0.3, 0.15, 0.0, -0.15, -0.3] * 3,
    coding="centered",
)

# exact joint distribution (125 configurations)
probs = op.exact_distribution(model)
print(op.exact_marginals(model))

# simulate equilibrium data (Glauber/Gibbs sampler)
X = op.simulate_data(model, n_obs=1000, seed=1)

# fit: penalized maximum pseudo-likelihood with standard errors
fit = op.fit_mple(X, node_names=["worry", "sleep_quality", "mood"],
                  n_categories=5, penalty="ridge", lambda_=1.0,
                  coding="centered")
print(fit.edge_table())          # estimates, SEs, z-values

# or: lasso with an EBIC-selected penalty (edge selection)
fit2 = op.fit_mple(X, penalty="lasso", lambda_=None, coding="centered")

# or: Bayesian pseudo-posterior (Cauchy priors on edges)
bayes = op.fit_bayes(X, n_iter=2500, burn_in=1000, coding="centered")
print(bayes.summary())

# visualize
op.plot_network(fit2.model)
```

## Features

* **Specification**: `OrdinalPNM` models with per-element category counts,
  symmetric interaction matrix, category thresholds, alignment weight `β`,
  interaction multiplier `J`, and raw or centered codings; `edge_mask` for
  prespecified structures; JSON (de)serialization.
* **Exact computations**: partition function, joint distribution, marginals,
  pairwise expectations, and a `gpcm_view` that exposes the
  generalized-partial-credit parameterization of every conditional.
* **Simulation**: Glauber (single-site Gibbs) and Metropolis–Hastings
  equilibrium samplers; context-field response curves; up/down field sweeps;
  alignment sweeps over `β` and `h`.
* **Estimation**:
  * `fit_mple` — penalized maximum pseudo-likelihood (ridge or lasso with an
    EBIC-selected λ path), trust-region Newton with an analytic Hessian,
    analytic standard errors;
  * `fit_exact_mle` — exact maximum likelihood for small networks;
  * `fit_bayes` — Bayesian pseudo-posterior with Cauchy priors on edges and
    Laplace-preconditioned Metropolis–Hastings, split-R-hat and ESS.
* **Diagnostics**: data validation (`OrdinalData`), sparse-category checks,
  monotone category harmonization, reverse coding, bootstrap edge stability,
  held-out conditional log-scores, pseudo-likelihood AIC/BIC.
* **Visualization**: network plots, threshold profiles, category
  probabilities, MCMC traces, parameter recovery, alignment heatmaps,
  field-response and sweep plots.

## Identification (read this before interpreting parameters)

1. **Thresholds**: only within-element differences `α_ic − α_id` are
   identified; estimators use the mean-zero convention `Σ_c α_ic = 0`.
2. **Scale**: `β`, `J` and the parameter scale are jointly confounded;
   estimation fixes `β = J = 1` and absorbs scale into `(ω, α)`.
3. **Coding**: with the raw coding `v(c) = c`, a negative `ω_ij` pulls both
   elements toward *low* categories — it does **not** mean "opposite
   extremes". Use the centered coding when opposing relations are
   theoretically meaningful (see `docs/limitations.md`).
4. **Sparsity**: thresholds of rarely observed categories are weakly
   identified; `OrdinalData.sparse_categories()` flags them.

## Documentation

* [Installation](docs/installation.md)
* [Mathematical background](docs/mathematical_background.md)
* [Model specification and API mapping](docs/model_specification.md)
* [Tutorial](docs/tutorial.md)
* [API reference](docs/api_reference.md)
* [Limitations](docs/limitations.md)

## Testing and reproducibility

The test suite (80 tests) verifies the analytic gradient and Hessian against
numerical differentiation, the samplers against exact enumeration, the
conditional distribution against the generalized-partial-credit form, and
parameter recovery on simulated data. See `paper/results/validation_results.json`
for the full simulation-based validation protocol used in the accompanying
manuscripts.

## References

Finnemann, A., Waldorp, L., Borsboom, D., Marsman, M., & van der Maas,
H. L. J. (2026). A theory-construction methodology for network theories in
psychology. *Psychological Methods*. Advance online publication.
https://doi.org/10.1037/met0000829

Marsman, M., van den Bergh, D., & Haslbeck, J. M. B. (2025). Bayesian
analysis of the ordinal Markov random field. *Psychometrika, 90*(1),
146–182. https://doi.org/10.1017/psy.2024.4

Besag, J. (1975). Statistical analysis of non-lattice data. *Journal of the
Royal Statistical Society: Series D, 24*(3), 179–195.

Muraki, E. (1992). A generalized partial credit model: Application of an EM
algorithm. *Applied Psychological Measurement, 16*(2), 159–176.

## License

MIT — see [LICENSE](LICENSE).

## Citation

See [CITATION.cff](CITATION.cff).
