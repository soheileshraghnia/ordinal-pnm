"""Example 1 — Simulating ordinal data from a specified Ordinal PNM.

This script builds a small Ordinal PNM by hand, inspects its exact
distribution, simulates equilibrium data, and saves both the model and the
synthetic data set for use in the other examples.

The model is domain-general: three psychological states rated on ordered
5-point scales.
"""
import numpy as np

import ordinal_pnm as op

# ----------------------------------------------------------------------
# 1. specify the model
# ----------------------------------------------------------------------
model = op.OrdinalPNM(
    node_names=["worry", "sleep_quality", "mood"],
    n_categories=5,
    omega=np.array([
        [0.0, -0.35, 0.30],
        [-0.35, 0.0, 0.45],
        [0.30, 0.45, 0.0],
    ]),
    thresholds=[0.3, 0.15, 0.0, -0.15, -0.3] * 3,
    beta=1.0,
    J=1.0,
    coding="centered",
)
print(model)

# exact probabilities (3 nodes x 5 categories = 125 configurations)
probs = op.exact_distribution(model)
print(f"\nexact distribution over {len(probs)} configurations; sum = {probs.sum():.6f}")
marginals = op.exact_marginals(model)
for name, p in zip(model.node_names, marginals):
    print(f"  {name:>14s}: {np.round(p, 3)}")

# ----------------------------------------------------------------------
# 2. simulate equilibrium data with the Glauber (Gibbs) sampler
# ----------------------------------------------------------------------
result = op.sample_gibbs(model, n_samples=2000, burn_in=1000, thin=5, seed=42)
print(f"\nsimulated {result.samples.shape[0]} observations")
print(f"empirical category frequencies (worry): "
      f"{np.round(result.category_frequencies[0], 3)}")

# Metropolis-Hastings gives the same equilibrium distribution
mh = op.sample_metropolis(model, n_samples=2000, burn_in=1000, thin=5, seed=42)
print(f"MH acceptance rate: {mh.acceptance_rate:.3f}")
print(f"Gibbs vs exact marginal TV: "
      f"{op.marginal_tv(probs, result.samples, model):.4f}")

# ----------------------------------------------------------------------
# 3. save model and data for the other examples
# ----------------------------------------------------------------------
model.save("simulated_model.json")
import pandas as pd

df = pd.DataFrame(result.samples, columns=model.node_names)
df.to_csv("simulated_ordinal_data.csv", index=False)
print("\nsaved simulated_model.json and simulated_ordinal_data.csv")
