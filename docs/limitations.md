# Limitations

Read this before interpreting results.

## Model-level limitations

1. **No mean-field approximation exists for the Ordinal Model.** Finnemann
   et al. (2026) list it as an open research question; the related
   general-spin mean-field theory (Waldorp et al., 2025) does not transfer
   automatically. The package therefore offers simulation, not analytical
   mean-field equations.
2. **Equilibrium assumption.** The Boltzmann distribution describes a
   system in equilibrium. Psychological momentary systems may operate far
   from equilibrium; the package's samplers are theory-exploration tools,
   not claims about temporal dynamics. Update steps are algorithmic units,
   not clock time.
3. **No hysteresis demonstrated.** In the validation study, up/down
   external-field sweeps coincide (max gap ≤ 0.001) across all explored
   regimes — moderate and strong coupling, dense topologies, up to β = 3 —
   because single-site samplers mix small networks freely. Path dependence
   (hysteresis) must not be presumed and would require much larger
   networks, near-zero-temperature dynamics, or non-equilibrium temporal
   extensions.
4. **No directed or temporal edges.** Interactions are undirected and
   contemporaneous. Lagged/temporal extensions are out of scope for the current 0.1.x release.
5. **No higher-order interactions.** Only pairwise terms are modeled.

## Interpretation limitations

6. **Coding-dependent edge semantics.** With the raw coding (`v(c) = c`),
   a negative edge attracts both elements toward *low* categories; it does
   not mean "opposite extremes". The centered coding supports the latter
   interpretation. Report the coding and run sensitivity analyses.
7. **Thresholds of rare categories are weakly identified.** Categories
   observed a handful of times (or never) leave their thresholds nearly
   unidentified; estimates for them should not be interpreted.
8. **β is not a trait.** The alignment weight is a scale parameter fixed
   at 1 for estimation; interpreting it as attention, commitment, or
   religiousness requires a separate measurement argument.
9. **Pseudo-likelihood inference is approximate.** Standard errors and
   AIC/BIC from the pseudo-likelihood are conditional-likelihood
   quantities; report them as such.

## Estimation limitations

10. **Quasi-separation.** Deterministic-looking patterns in ordinal data
    can send unpenalized edge estimates toward infinity. The lasso refit
    detects this (|ω| > 10) and falls back to a mild ridge, flagging the
    event in the fit message. Treat such data with care.
11. **Ill-conditioning.** The pseudo-likelihood routinely has condition
    numbers near 10⁴; the estimators use trust-region Newton with the
    analytic Hessian for this reason. If you extend the package, keep the
    derivative tests passing.
12. **Bayesian results are pseudo-posteriors.** `fit_bayes` targets the
    conditional-likelihood posterior (Marsman et al., 2025, pursue the same
    goal in R with `bgms`), not the exact joint posterior. The sampler uses
    Metropolis-Hastings with a symmetric random-walk transition and a Laplace
    independence transition including its proposal-density correction; as
    with any MCMC method, finite-run summaries require convergence checks.
13. **Coverage validation is limited.** The tutorial's current interval table
    gives counts of true edge parameters covered in one synthetic dataset at
    each sample size. These counts are not repeated-sampling estimates of
    95% coverage; a dedicated Monte Carlo study would be needed for that claim.

## Scope limitations

13. **Small networks for exact computation.** Enumeration is capped
    (default 2^22 configurations); larger networks require simulation and
    pseudo-likelihood methods only.
14. **Not the Blume–Capel PNM.** There is no neutral-state cost term and no
    zero–zero coordination. If a substantively distinct neutral state is
    theorized, that is a different base model (see Finnemann et al., 2026).

## References

Finnemann, A., Waldorp, L., Borsboom, D., Marsman, M., & van der Maas,
H. L. J. (2026). A theory-construction methodology for network theories in
psychology. *Psychological Methods*. Advance online publication.

Marsman, M., van den Bergh, D., & Haslbeck, J. M. B. (2025). Bayesian
analysis of the ordinal Markov random field. *Psychometrika, 90*(1),
146–182.

Waldorp, L., Pham, T., & van der Maas, H. L. J. (2025). Mean-field theory
of the general-spin Ising model. *The European Physical Journal B, 98*(10),
Article 216.
