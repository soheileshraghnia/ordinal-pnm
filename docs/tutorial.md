# Tutorial: an Ordinal PNM in seven steps

This tutorial walks through a complete analysis of a small ordinal network.
The executable version is `examples/fit_ordinal_pnm.py`; the running
example uses synthetic data, clearly labeled as such.

## Step 1 — articulate the question and choose elements

An Ordinal PNM is appropriate when (a) each element is measured with
*ordered* categories (Likert-type items, graded ratings), (b) the ordering
is defensible, and (c) theory allows the elements' states to be
interdependent. Example elements: worry, sleep quality, and mood, each
rated 1–5.

## Step 2 — validate the data

```python
import ordinal_pnm as op
import pandas as pd

df = pd.read_csv("simulated_ordinal_data.csv")
data = op.OrdinalData(df, n_categories=5)
print(data.report())
```

The report lists category counts, dropped incomplete rows, and sparse
categories. Sparse categories (< 5 observations) have weakly identified
thresholds — merge adjacent categories with `data.harmonize(...)` or collect
more data.

## Step 3 — fix the coding and identification decisions

Decide the interaction coding (`"raw"` = source formulation; `"centered"`
= values in [-1, 1], needed when negative edges mean "opposite extremes")
and document it. Estimation fixes `β = J = 1` and uses mean-zero thresholds.

## Step 4 — fit the model

```python
fit = op.fit_mple(df, penalty="lasso", lambda_=None,
                  refit_selected=True, coding="centered")
print(fit.edge_table())
```

`penalty="lasso", lambda_=None` selects the penalty by EBIC along a λ path;
`refit_selected=True` refits without penalty on the selected edges to
reduce shrinkage bias. For uncertainty:

```python
bayes = op.fit_bayes(df, n_iter=2500, burn_in=1000, coding="centered")
print(bayes.summary())
```

## Step 5 — check diagnostics

- convergence: `fit.converged`, `bayes.rhat` (all < 1.01 is comfortable),
  `bayes.ess`;
- stability: `op.bootstrap_edge_stability(df, op.fit_mple, n_boot=50, ...)`;
- predictive performance: `op.heldout_logscore(df, fit.model)`;
- model comparison: `op.compare_fits(df, fit1, fit2)`.

## Step 6 — interpret with the identification rules in mind

- Edges are conditional dependencies: `ω_ij` is the strength of the
  pairwise term in the conditional of each element given the rest.
- With the raw coding, a negative `ω_ij` attracts both elements toward low
  categories — not "opposite extremes". Use the centered coding for the
  latter interpretation.
- Threshold profiles `α_ic` are relative category propensities per element.
- The alignment weight `β` is fixed at 1 in estimation; it is not a
  psychological trait.

## Step 7 — explore theory-relevant scenarios

```python
resp = op.context_response(model, "worry", field_strengths=np.linspace(-1.5, 1.5, 7))
sweep = op.alignment_sweep(beta_values=(0.5, 1, 2, 4), h_values=(2, 4, 6))
```

External fields shift the category propensities of one element (context
effects); alignment sweeps explore how strongly the system aligns as a
function of `β` and the number of categories `h`. Update steps are
algorithmic, not clock time.

## Reporting checklist

Report: node definitions and coding direction; the number of categories per
element (and any harmonization); the coding of the interaction term; the
estimator, penalty, and selection rule; convergence diagnostics; edge
uncertainty; sparse-category issues; and which results are simulations
versus empirical estimates.
