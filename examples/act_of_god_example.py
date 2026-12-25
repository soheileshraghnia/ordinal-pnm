"""Example 3 — The *Act of God* case study configuration (synthetic).

A spirituality/religiosity (R/S) illustration of the general Ordinal PNM
machinery, using the candidate-element network proposed in the *Act of God*
manuscript. **All data in this example are simulated**; the parameter values
are didactic illustrations, not empirical estimates.

The example demonstrates:
1. building the hypothesized R/S network;
2. the GPCM-form conditional of one element;
3. simulating a "measurement" data set;
4. fitting and recovering the network;
5. an external-field (context) response analysis;
6. the alignment sweep over beta and h.
"""
import numpy as np
import pandas as pd

import ordinal_pnm as op

# ----------------------------------------------------------------------
# 1. the hypothesized momentary R/S network (illustrative parameters)
# ----------------------------------------------------------------------
names = ["awareness_of_God", "closeness_divine", "daily_spirit_exp",
         "gratitude_prayer", "positive_coping", "meaning"]
omega = np.zeros((6, 6))
links = {
    ("awareness_of_God", "closeness_divine"): 0.50,
    ("awareness_of_God", "daily_spirit_exp"): 0.45,
    ("closeness_divine", "gratitude_prayer"): 0.50,
    ("daily_spirit_exp", "gratitude_prayer"): 0.45,
    ("gratitude_prayer", "positive_coping"): 0.40,
    ("gratitude_prayer", "meaning"): 0.35,
    ("positive_coping", "meaning"): 0.30,
}
for (a, b), w in links.items():
    i, j = names.index(a), names.index(b)
    omega[i, j] = omega[j, i] = w

model = op.OrdinalPNM(
    node_names=names,
    n_categories=5,  # harmonized ordered response levels
    omega=omega,
    thresholds=[0.4, 0.2, 0.0, -0.2, -0.4] * 6,
    beta=1.0,
    J=1.0,
    coding="centered",
)

# ----------------------------------------------------------------------
# 2. inspect the GPCM-form conditional of one element
# ----------------------------------------------------------------------
view = op.gpcm_view(model, "awareness_of_God")
x = np.array([3, 4, 2, 5, 3, 4])
print(f"conditional P(awareness_of_God = c | rest):")
print(np.round(model.conditional_probs("awareness_of_God", x), 3))

# ----------------------------------------------------------------------
# 3. simulate a "measurement" data set (synthetic!)
# ----------------------------------------------------------------------
X = op.simulate_data(model, n_obs=800, seed=2026, burn_in=1000, thin=10)
df = pd.DataFrame(X, columns=names)
print(f"\nsimulated data: {df.shape}; category frequencies of "
      f"'awareness_of_God':\n{np.round(np.bincount(X[:, 0])[1:] / len(X), 3)}")

# ----------------------------------------------------------------------
# 4. fit and recover the network (EBIC-lasso + refit)
# ----------------------------------------------------------------------
fit = op.fit_mple(df, penalty="lasso", lambda_=None, refit_selected=True,
                  coding="centered")
print("\n" + fit.message)
print(fit.edge_table().round(3).to_string(index=False))

# ----------------------------------------------------------------------
# 5. external-field (context) response: a "religious service" indicator
# ----------------------------------------------------------------------
resp = op.context_response(model, "awareness_of_God",
                           field_strengths=np.linspace(-1.5, 1.5, 7),
                           n_samples=1200, burn_in=1000, seed=7)
print("\nmean centered states under an external field on 'awareness_of_God':")
for g, row in zip(resp["field_strengths"], resp["mean_states"]):
    print(f"  field {g:+.2f}: " + "  ".join(f"{v:+.2f}" for v in row))

# ----------------------------------------------------------------------
# 6. alignment sweep (theory exploration; mirrors Finnemann et al., 2026)
# ----------------------------------------------------------------------
sweep = op.alignment_sweep(n_nodes=10, h_values=(2, 4, 6, 10),
                           beta_values=(0.5, 1.0, 1.5, 2.0, 4.0),
                           n_samples=600, burn_in=500, seed=11)
print("\nmax |mean centered state| across (beta, h):")
print(np.round(sweep["max_abs_mean"], 2))

# figures
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = op.plot_network(model)
fig.savefig("aog_network.png", dpi=200)
plt.close(fig)
fig, ax = op.plot_context_response({**resp, "node_names": names})
fig.savefig("aog_context_response.png", dpi=200)
plt.close(fig)
fig, ax = op.plot_alignment_sweep(sweep)
fig.savefig("aog_alignment.png", dpi=200)
plt.close(fig)
print("\nsaved aog_network.png, aog_context_response.png, aog_alignment.png")
