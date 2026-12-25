# Mathematical background

This document is the authoritative mathematical specification of the model
implemented in `ordinal_pnm`. The implementation, this document, and the
accompanying manuscripts describe the same model; any discrepancy is a bug.

## 1. Source formulation

The Ordinal Model is the fifth base model in the nine-model taxonomy of
probabilistic network models (PNMs) of Finnemann, Waldorp, Borsboom,
Marsman, and van der Maas (2026), who define it (their Equation 12,
following Marsman, van den Bergh, & Haslbeck, 2025) as

```text
H(x) = − Σ_{⟨i,j⟩} ω_ij x_i x_j  −  Σ_i Σ_c a_c I(x_i = c)            (F12)
```

for elements with ordered states `x_i ∈ {1, …, h}`. The model combines an
**Ising-like interaction** `Σ ω_ij x_i x_j` (using the ordered values of the
states) with **Potts-like category-specific thresholds** `Σ a_c I(x_i = c)`
(indicator functions that switch on the threshold of the occupied
category). Distances between categories are undefined; only their order is
meaningful.

Because applied models generally need element-specific thresholds, this
package (like the *Act of God* formulation it accompanies) writes the
thresholds as `α_ic`, which reduces to `a_c` when thresholds are constrained
equal across elements:

```text
H(x) = − J Σ_{i<j} ω_ij v(x_i) v(x_j) − Σ_i Σ_{c=1}^{h_i} α_ic I(x_i = c)   (1)
```

with the optional interaction multiplier `J` and the coding function
`v(·)` (below).

## 2. Probability model

Configurations follow the Boltzmann distribution

```text
P(X = x) = exp(−β H(x)) / Z ,      Z = Σ_{x ∈ Ω} exp(−β H(x))           (2)
```

where `Ω` is the set of all `Π_i h_i` configurations, `Z` is the partition
function, and `β ≥ 0` is the alignment weight: at `β = 0` all
configurations are equally likely, and larger `β` amplifies the effect of
energy differences on configuration probabilities. `β` is *not* a
psychological quantity unless a separate measurement argument says so.

### The conditional (Glauber) distribution

Collecting the terms of (2) that involve `x_i` gives the exact conditional

```text
P(x_i = c | x_{−i}) =
    exp(β (J · v_i(c) · s_i + α_ic)) /
    Σ_{d=1}^{h_i} exp(β (J · v_i(d) · s_i + α_id))                       (3)
```

with the **network score** `s_i = Σ_{j ≠ i} ω_ij v(x_j)`.

> **Note on a source discrepancy.** Equation (9) of the *Act of God*
> manuscript writes the exponent as `βJ·c·Σ ω_ij x_j + α_ic`, without `β`
> multiplying the threshold term. That form is recovered from (3) exactly
> under the identification convention `β = 1` used for estimation. The
> general form (3) is what the package implements, because it is the
> conditional implied by the Boltzmann distribution (2) for arbitrary `β`.

### Relation to the generalized partial credit model

With the identification convention `β = J = 1`, the conditional (3) is

```text
P(x_i = c | x_{−i}) ∝ exp(v_i(c) · s_i + α_ic)                          (4)
```

which is a **generalized partial credit model** (Muraki, 1992) whose person
score is the network score `s_i` and whose category intercepts are `α_ic`.
`gpcm_view(model, i)` returns these pieces. For general `β` and `J`, its
conditional-logit representation is `exp(a * v_i(c) * s_i + b_ic)`, with
`a = βJ` and `b_ic = βα_ic`; the category intercept is additive and is not
multiplied by the slope. Under the estimation convention `β = J = 1`, this
reduces to (4). This is the psychometric bridge identified by Marsman et al.
(2025). (Finnemann et al.'s Table 2 lists the GPCM as the ordinal model's
psychometric counterpart; their appendix mentions the graded response model
for ordered categories — the conditional (4) is exactly of GPCM form.)

## 3. Identification

Two invariances constrain interpretation and estimation:

1. **Threshold shift.** Adding a constant `k_i` to all thresholds of element
   `i` leaves every conditional and the joint distribution unchanged. Only
   within-element differences `α_ic − α_id` are identified. The canonical
   parameterization constrains `Σ_c α_ic = 0`; `OrdinalPNM.canonicalize()`
   maps any model to this convention without changing its distribution.
2. **Scale confounding.** The likelihood depends on the products `β·J`
   (interaction scale) and `β` (threshold scale) only. `β`, `J`, and the
   scale of `(ω, α)` are therefore jointly confounded. **All estimators fix
   `β = J = 1`** and absorb scale into the parameters; `β` and `J` are
   exposed for theory-driven simulation only. Freeing `β` in estimation
   raises `IdentificationError`.

## 4. Coding of the ordered categories

`v(c)` maps category codes to the numeric values used by the interaction
term:

* `coding="raw"` (default): `v(c) = c` — the coding of the source
  formulation (F12). With this coding, a negative `ω_ij` lowers the energy
  of joint-low states and *raises* the energy of joint-high states: it
  attracts both elements toward **low categories**, and does **not** mean
  "one high, one low".
* `coding="centered"`: `v(c) = 2(c−1)/(h−1) − 1`, i.e. evenly spaced values
  in `[-1, 1]`. Finnemann et al. (2026) use this rescaling for ordinal dynamics.
  Because the pairwise-product interaction depends on the chosen numeric values,
  changing coding generally changes implied probabilities; it is a model-specification
  or sensitivity choice, not a probability-preserving relabeling. With centered
  coding, a negative `ω_ij` prefers opposite extremes — the interpretation that
  researchers familiar with the ±1 Ising model expect.

The coding is a documented analysis decision, not a property of the data.
Compare codings as a sensitivity analysis (both papers recommend this).

## 5. Estimation

### 5.1 Pseudo-likelihood (Besag, 1975)

The pseudo-likelihood is the product of the exact conditionals (3) over all
observations and elements:

```text
ℓ_PL(θ) = Σ_n Σ_i log P(x_in = c | x_{−i,n})                            (5)
```

It is concave in the free parameters `θ = (ω, α_raw)`. The package provides
its analytic gradient and Hessian (both verified against numerical
differentiation in the test suite) and maximizes it with trust-region
Newton — the pseudo-likelihood of this model can be severely ill-conditioned
(condition numbers around 10⁴ arise routinely), which defeats quasi-Newton
methods on flat directions.

Penalties: ridge (`λ Σ ω²`) and lasso (`λ Σ |ω|`, thresholds never
penalized). The lasso is solved by **monotone accelerated proximal gradient**
with backtracking on the normalized negative pseudo-likelihood and soft
thresholding applied only to edge weights. Convergence is checked using the
proximal-gradient KKT residual; non-converged fits should not be treated as
certified optima. A decreasing warm-started λ path with EBIC selection
(`lambda_=None`) mirrors the eLasso approach used for the Ising model in
network psychometrics:

```text
EBIC(γ) = −2 ℓ_PL + k log(n·N) + 2γ k log(p)                            (6)
```

with `k` free parameters and `p = N(N−1)/2` candidate edges. Standard errors
come from the inverse observed pseudo-information (analytic Hessian). After
lasso selection, an unpenalized refit on the selected edges is available
(`refit_selected=True`), with an automatic fallback to a mild ridge if the
refit shows quasi-separation (edge estimates beyond ±10).

### 5.2 Exact likelihood

For small networks (`Π h_i` enumerable), the exact log-likelihood

```text
ℓ(θ) = β Σ_n (J Σ ω v v + Σ α I) − n log Z(θ)                           (7)
```

has analytic gradients `∂ℓ/∂ω_ij = βJ [Σ_n v_i v_j − n E(v_i v_j)]` and
`∂ℓ/∂α_ic = β [count_ic − n P(x_i = c)]`; `fit_exact_mle` maximizes it. In
the package's validation study, exact MLE and MPLE agree to within 0.000241 on
edge estimates at `n = 3000` for three-element networks.

### 5.3 Bayesian pseudo-posterior

`fit_bayes` samples

```text
p(θ | data) ∝ ℓ_PL(θ) × Π_j Cauchy(ω_j; 0, scale) × N(α_raw; 0, s)      (8)
```

the pseudo-posterior targeted by the Bayesian ordinal-MRF analysis of
Marsman et al. (2025; their `bgms` package for R pursues the same modeling
goal). The Cauchy prior on edges is weakly informative, shrinking small
interactions without excluding large ones. Because the pseudo-posterior is
strongly correlated, the sampler locates its mode by trust-region Newton,
forms the Laplace approximation from the observed information, and runs
Metropolis–Hastings chains with a mixture of covariance-preconditioned
random-walk and Laplace independence proposals. The random-walk move uses
the symmetric Metropolis ratio; the independence move includes the Hastings
correction `q(current) / q(proposed)`. Convergence is monitored with
split-R-hat and effective sample sizes.

The Markov transitions target the specified pseudo-posterior; the *pseudo*
qualifier refers to the conditional (pseudo-)likelihood replacing the
intractable joint likelihood, a standard and documented choice for Markov
random fields. Exact finite-run posterior summaries are not guaranteed:
Monte Carlo error and convergence must be assessed for each analysis.

## 6. Simulation

* `sample_gibbs`: single-site Glauber updates — redraw `x_i` from (3).
* `sample_metropolis`: propose moving one element to a different category;
  accept with `min{1, exp(−β ΔH)}` (the *Act of God* Equations 7–8).
* Both target (2); the test suite verifies both against exact enumeration.
* Computational update steps are **algorithmic units, not clock time**:
  mapping them to hours or days requires explicit empirical calibration.

## 7. What this model is not

The Ordinal PNM is **not** the Blume–Capel PNM. In particular, it has:

* no quadratic cost term `d Σ x_i²` (the BC mechanism for a neutral state),
* no distinguished zero state and no zero–zero coordination,
* no developed mean-field approximation (Finnemann et al., 2026, list the
  ordinal mean-field as an open research question; the package therefore
  offers simulation, not mean-field equations).

It is also not the Potts model (categories are ordered, and the interaction
uses the ordered values rather than exact category matching) and not a
continuous model (no metric assumptions on category distances).

## 8. Practical geometry (important)

With the raw coding and positive thresholds at zero, moderate positive
interactions concentrate the distribution on the top categories (a ceiling
effect): the interaction energy `−ω v_i v_j` is minimized at joint-high
states because all raw codes are positive. Balanced simulation scenarios
use counteracting thresholds, and applied analyses should inspect marginal
category frequencies (`OrdinalData.category_frequencies()`) before
interpreting parameters. Rarely observed categories have weakly identified
thresholds; `OrdinalData.sparse_categories()` flags them.

## References

Besag, J. (1975). Statistical analysis of non-lattice data. *Journal of the
Royal Statistical Society: Series D, 24*(3), 179–195.

Finnemann, A., Waldorp, L., Borsboom, D., Marsman, M., & van der Maas,
H. L. J. (2026). A theory-construction methodology for network theories in
psychology. *Psychological Methods*. Advance online publication.
https://doi.org/10.1037/met0000829

Marsman, M., van den Bergh, D., & Haslbeck, J. M. B. (2025). Bayesian
analysis of the ordinal Markov random field. *Psychometrika, 90*(1),
146–182. https://doi.org/10.1017/psy.2024.4

Muraki, E. (1992). A generalized partial credit model: Application of an EM
algorithm. *Applied Psychological Measurement, 16*(2), 159–176.
