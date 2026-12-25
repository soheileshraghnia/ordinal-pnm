# API reference

## Models — `ordinal_pnm.models`

### `OrdinalPNM(node_names, n_categories, omega=None, thresholds=None, beta=1.0, J=1.0, edge_mask=None, coding='raw')`

Ordinal probabilistic network model. See
[model_specification.md](model_specification.md) for the equation mapping.

Key methods and properties:

| Member | Description |
|---|---|
| `.n_nodes`, `.h`, `.node_names` | dimensions and names |
| `.omega`, `.alpha`, `.beta`, `.J`, `.coding`, `.values`, `.edge_mask`, `.edges` | parameters |
| `.energy(x)`, `.energy_many(X)` | Hamiltonian (Eq. 1) |
| `.conditional_probs(i, x)` | Glauber conditional (Eq. 3) |
| `.network_score(i, x)` | `s_i = Σ_j ω_ij v(x_j)` |
| `.canonicalize()` | mean-zero thresholds (same distribution) |
| `.with_fields(node, field)` | copy with an external field on one element |
| `.save(path)` / `.load(path)` | JSON serialization |
| `check_identification(...)` | guard against β/J scale confounding |

### `value_map(n_categories, coding)`

Numeric values `v(c)` used by the interaction term ('raw' → 1..h;
'centered' → evenly spaced in [-1, 1]).

## Exact computations — `ordinal_pnm.probabilities`

| Function | Description |
|---|---|
| `exact_distribution(model, limit)` | all configuration probabilities (Eq. 2) |
| `exact_log_partition(model, limit)` | `log Z` |
| `exact_marginals(model)` | `P(X_i = c)` per element |
| `exact_pairwise_expectations(model)` | `E[v_i v_j]` matrix |
| `iter_configurations`, `configuration_index`, `index_to_configuration` | enumeration utilities |
| `gpcm_view(model, i)` | GPCM parameterization of one conditional |

## Simulation — `ordinal_pnm.simulation`

| Function | Description |
|---|---|
| `sample_gibbs(model, n_samples, burn_in, thin, seed, init)` | Glauber sampler → `SimulationResult` |
| `sample_metropolis(...)` | MH sampler (AOG Eqs. 7–8) with acceptance rate |
| `simulate_data(model, n_obs, ...)` | equilibrium data matrix |
| `alignment_sweep(...)` | max |centered mean| over (β, h) grids |
| `context_response(model, node, field_strengths, ...)` | equilibrium response to external fields |
| `context_hysteresis(...)` | up/down field sweeps with warm starts |
| `rescale_states(model, X)` | category codes → [-1, 1] |
| `random_model(...)` | random sparse model for simulations |

`SimulationResult`: `.samples`, `.means`, `.rescaled_means`,
`.category_frequencies`, `.configuration_frequencies(top)`,
`.acceptance_rate`.

## Estimation — `ordinal_pnm.estimation`

| Function | Description |
|---|---|
| `fit_mple(data, node_names, n_categories, edge_mask, coding, penalty, lambda_, ebic_gamma, refit_selected, ...)` | penalized MPLE (ridge/lasso), analytic SEs |
| `fit_exact_mle(data, ...)` | exact MLE for small networks |
| `fit_bayes(data, cauchy_scale, threshold_sd, n_iter, burn_in, n_chains, seed, ...)` | Bayesian pseudo-posterior |

Data may be a `(n, N)` integer array or a `pandas.DataFrame` whose columns
contain the node names (order is aligned automatically).

`MPLEFit`: `.model`, `.edge_table()`, `.threshold_table()`, `.summary()`,
`.log_pseudo_likelihood`, `.converged`, `.se_omega`, `.se_alpha`.
`BayesFit`: `.chains`, `.param_names`, `.posterior_summary()`,
`.edge_table()`, `.rhat`, `.ess`, `.acceptance`, `.summary()`.

## Preprocessing — `ordinal_pnm.preprocessing`

`OrdinalData(X, node_names, n_categories, category_labels)` with
`.category_counts()`, `.category_frequencies()`, `.sparse_categories(min_count)`,
`.harmonize(mapping)`, `.reverse(node)`, `.report()`, `.to_dataframe()`,
`check_monotone_mapping(old, new)`.

## Diagnostics — `ordinal_pnm.diagnostics`

`split_rhat(chains)`, `effective_sample_size(chains)`, `tv_distance(p, q)`,
`marginal_tv(exact_probs, samples, model)`,
`bootstrap_edge_stability(data, fitter, n_boot, seed, **kw)`,
`heldout_logscore(data, model, test_fraction, seed)`,
`compare_fits(data, *fits, names)`.

## Visualization — `ordinal_pnm.visualization`

`plot_network`, `plot_thresholds`, `plot_category_probabilities`,
`plot_trace`, `plot_recovery`, `plot_alignment_sweep`,
`plot_context_response`, `plot_context_hysteresis`. All return `(fig, ax)`.

## Exceptions

`OrdinalPNMError` (base), `ModelSpecificationError`,
`DataValidationError`, `EstimationError`, `IdentificationError`,
`ComputationLimitError`.
