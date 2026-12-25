# Model specification and API mapping

Every API element maps to a specific equation of the model documented in
[mathematical_background.md](mathematical_background.md).

| Model quantity | Equation | API |
|---|---|---|
| ordered states `x_i ∈ {1..h_i}` | state space | `OrdinalPNM(node_names, n_categories)` |
| interaction weights `ω_ij = ω_ji` | Eq. (1) | `omega` argument; `.omega` property; `.edges` |
| category thresholds `α_ic` | Eq. (1) | `thresholds` argument; `.alpha` property |
| alignment weight `β` | Eq. (2) | `beta` argument/property |
| interaction multiplier `J` | Eq. (1) | `J` argument/property |
| coding `v(c)` (raw / centered) | §4 | `coding` argument; `.values` |
| energy `H(x)` | Eq. (1) | `OrdinalPNM.energy`, `.energy_many` |
| Boltzmann `P(x) = e^{−βH}/Z` | Eq. (2) | `exact_distribution`, `exact_log_partition` |
| conditional `P(x_i = c \| x_{−i})` | Eq. (3) | `conditional_probs` |
| network score `s_i` | Eq. (3) | `network_score` |
| GPCM view (slope, intercepts, score) | Eq. (4) | `gpcm_view` |
| external field on element `i` | threshold shift | `with_fields(node, field)` |
| mean-zero threshold convention | §3.1 | `canonicalize` |
| Metropolis acceptance `min{1, e^{−βΔH}}` | AOG Eqs. 7–8 | `sample_metropolis` |
| Glauber update | Eq. (3) | `sample_gibbs` |
| pseudo-likelihood ℓ_PL | Eq. (5) | `fit_mple` (objective) |
| EBIC(γ) | Eq. (6) | `fit_mple(..., penalty="lasso", lambda_=None)` |
| exact likelihood | Eq. (7) | `fit_exact_mle` |
| pseudo-posterior + priors | Eq. (8) | `fit_bayes` |
| centered rescaling for alignment | Finnemann et al. | `rescale_states`, `alignment_sweep` |

## Identification guards

- Thresholds: estimators return canonical (mean-zero) thresholds;
  `canonicalize` maps any model to the same convention.
- Scale: estimators fix `β = J = 1`; freeing both raises
  `IdentificationError` (`OrdinalPNM.check_identification`).

## Parameter objects returned by estimators

- `MPLEFit.model` — fitted model (canonical thresholds, `β = J = 1`).
- `MPLEFit.edge_table()` — per-edge estimate, standard error, z-value.
- `MPLEFit.threshold_table()` — per-(element, category) thresholds with SEs.
- `ExactMLEFit` — as above plus the exact log-likelihood.
- `BayesFit.chains` — draws `(n_chains, n_draws, dim)`;
  `posterior_summary()` — means, SDs, quantiles, R-hat, ESS;
  `edge_table()` — posterior means with 95% credible intervals.
