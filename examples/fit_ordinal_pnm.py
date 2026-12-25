"""Example 2 — Fitting an Ordinal PNM to ordinal data.

Reads the synthetic data set produced by ``simulated_ordinal_data.py``,
validates it, fits the model with three estimators, and reports network,
thresholds, uncertainty, and model comparison.
"""
import pandas as pd

import ordinal_pnm as op

# ----------------------------------------------------------------------
# 1. load and validate the data
# ----------------------------------------------------------------------
df = pd.read_csv("simulated_ordinal_data.csv")
spec = op.OrdinalPNM.load("simulated_model.json")  # carries the coding decision
data = op.OrdinalData(df, n_categories=5)
print(data.report())
print(f"coding used for the interaction term: {spec.coding!r}")

# ----------------------------------------------------------------------
# 2. penalized maximum pseudo-likelihood (ridge) with standard errors
# ----------------------------------------------------------------------
fit_ridge = op.fit_mple(df, penalty="ridge", lambda_=1.0,
                         coding=spec.coding)
print("\n" + fit_ridge.summary())
print("\nedge table:")
print(fit_ridge.edge_table().round(3).to_string(index=False))
print("\nthreshold table (first node):")
print(fit_ridge.threshold_table().query("node == 'worry'").round(3).to_string(index=False))

# ----------------------------------------------------------------------
# 3. lasso with EBIC-selected penalty (edge selection) + refit
# ----------------------------------------------------------------------
fit_lasso = op.fit_mple(df, penalty="lasso", lambda_=None,
                         refit_selected=True, coding=spec.coding)
print("\nlasso:", fit_lasso.message)
print(fit_lasso.edge_table().round(3).to_string(index=False))

# ----------------------------------------------------------------------
# 4. exact MLE (possible here: 5^3 = 125 configurations)
# ----------------------------------------------------------------------
fit_exact = op.fit_exact_mle(df, coding=spec.coding)
print(f"\nexact MLE log-likelihood: {fit_exact.log_likelihood:.3f}")
print(
    "max |exact MLE - MPLE| edge difference: "
    f"{float((fit_exact.model.omega - fit_ridge.model.omega).__abs__().max()):.4f}"
)

# ----------------------------------------------------------------------
# 5. Bayesian pseudo-posterior
# ----------------------------------------------------------------------
bayes = op.fit_bayes(df, n_iter=2500, burn_in=1000, n_chains=3, seed=8,
                     coding=spec.coding)
print("\n" + bayes.summary())
print(bayes.posterior_summary().head(8).round(3).to_string(index=False))

# ----------------------------------------------------------------------
# 6. diagnostics: bootstrap stability and model comparison
# ----------------------------------------------------------------------
stab = op.bootstrap_edge_stability(df, op.fit_mple, n_boot=20, seed=3,
                                   penalty="lasso", lambda_=None,
                                   coding=spec.coding)
print("\nbootstrap edge stability:")
for (a, b), s in stab.items():
    print(f"  {a:>14s} - {b:<14s}: selection={s['selection']:.2f} "
          f"sign={s['sign_stability']:.2f}")

rows = op.compare_fits(df, fit_ridge, fit_lasso, names=["ridge", "lasso-EBIC"])
print("\npseudo-likelihood model comparison:")
for r in rows:
    print(f"  {r['model']:>10s}: log_pl={r['log_pl']:9.2f}  AIC={r['AIC']:8.2f}  "
          f"BIC={r['BIC']:8.2f}  nonzero edges={r['n_edges_nonzero']}")

# ----------------------------------------------------------------------
# 7. visualization
# ----------------------------------------------------------------------
fig, ax = op.plot_network(fit_lasso.model)
fig.savefig("fitted_network.png", dpi=200)
fig, ax = op.plot_recovery(
    spec, fit_ridge.model,
    se_omega=fit_ridge.se_omega,
)
fig.savefig("parameter_recovery.png", dpi=200)
print("\nsaved fitted_network.png and parameter_recovery.png")
