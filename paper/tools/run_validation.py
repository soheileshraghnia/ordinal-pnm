"""Comprehensive simulation-based validation of the ordinal-pnm package.

Produces the numbers and figures used in the accompanying manuscripts.
All results are saved to paper/results/ as JSON and PNG.

Sections
--------
A. Stationarity: Gibbs and Metropolis-Hastings vs exact enumeration.
B. Parameter recovery: MPLE (ridge) across sample sizes; Bayesian recovery.
C. Exact MLE vs MPLE agreement.
D. Alignment across beta and h (ordinal dynamics).
E. Context-field response and hysteresis-like sweeps.
F. Case study 1: Act of God R/S network (synthetic).
G. Case study 2: daily coping / emotion network (synthetic).
"""
import json
import os
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import ordinal_pnm as op
from ordinal_pnm.diagnostics import compare_fits, marginal_tv, tv_distance

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
FIGURES = os.path.join(HERE, "..", "figures")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(FIGURES, exist_ok=True)

R = {}  # collected results


def section(name):
    print(f"\n=== {name} ===", flush=True)


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# A. Stationarity of the samplers vs exact enumeration
# ---------------------------------------------------------------------------
section("A. Stationarity: samplers vs exact distribution")
stationarity = []
for seed, (N, h, oscale, tscale) in enumerate(
    [(4, 4, 0.5, 0.8), (4, 3, 0.7, 0.5), (5, 3, 0.4, 0.7)]
):
    m = op.random_model(n_nodes=N, n_categories=h, seed=seed + 1,
                        omega_scale=oscale, threshold_scale=tscale)
    exact = op.exact_distribution(m)
    g = op.sample_gibbs(m, n_samples=40000, burn_in=3000, thin=2, seed=seed + 50)
    mh = op.sample_metropolis(m, n_samples=40000, burn_in=3000, thin=2, seed=seed + 60)

    def emp_tv(res):
        counts = Counter(map(tuple, res.samples))
        emp = np.array(
            [counts.get(tuple(map(int, conf)), 0) for conf in op.iter_configurations(m)],
            dtype=float,
        )
        emp /= emp.sum()
        return tv_distance(emp, exact)

    row = {
        "nodes": N,
        "h": h,
        "gibbs_config_tv": emp_tv(g),
        "mh_config_tv": emp_tv(mh),
        "gibbs_marginal_tv": marginal_tv(exact, g.samples, m),
        "mh_marginal_tv": marginal_tv(exact, mh.samples, m),
        "mh_acceptance": mh.acceptance_rate,
    }
    stationarity.append(row)
    print(row, flush=True)
R["A_stationarity"] = stationarity

# ---------------------------------------------------------------------------
# B. Parameter recovery across sample sizes
# ---------------------------------------------------------------------------
section("B. Parameter recovery (MPLE ridge, lambda=1)")
recovery = []
true_model = op.random_model(
    n_nodes=6, n_categories=5, seed=202,
    omega_scale=0.30, threshold_scale=0.35,
    node_names=["worry", "rumination", "sleep",
                "positive_affect", "negative_affect", "fatigue"],
    coding="centered",
)
pairs = [(i, j) for i in range(6) for j in range(i + 1, 6)]
t_edges = np.array([true_model.omega[i, j] for i, j in pairs])

for n_obs in [250, 500, 1000, 2000, 4000]:
    t0 = time.time()
    X = op.simulate_data(true_model, n_obs=n_obs, seed=2100 + n_obs,
                         burn_in=800, thin=8)
    fit = op.fit_mple(X, node_names=true_model.node_names, n_categories=5,
                      penalty="ridge", lambda_=1.0, coding="centered")
    e_edges = np.array([fit.model.omega[i, j] for i, j in pairs])
    rmse = float(np.sqrt(np.mean((t_edges - e_edges) ** 2)))
    covered = 0
    if fit.se_omega is not None:
        lo = e_edges - 1.96 * fit.se_omega
        hi = e_edges + 1.96 * fit.se_omega
        covered = int(np.sum((t_edges >= lo) & (t_edges <= hi)))
    # threshold recovery restricted to categories observed >= 100 times
    # (thresholds of unobserved or rare categories are weakly identified;
    # the package's diagnostics flag such sparsity)
    d_true, d_est = [], []
    for i in range(6):
        counts = np.bincount(X[:, i], minlength=6)[1:]
        ok = counts[:-1] >= 100
        dt = true_model.alpha[i][1:] - true_model.alpha[i][:-1]
        de = fit.model.alpha[i][1:] - fit.model.alpha[i][:-1]
        d_true.extend(dt[ok].tolist())
        d_est.extend(de[ok].tolist())
    d_true = np.asarray(d_true)
    d_est = np.asarray(d_est)
    threshold_diff_rmse = (
        float(np.sqrt(np.mean((d_true - d_est) ** 2)))
        if d_true.size else None
    )
    row = {
        "n_obs": n_obs,
        "edge_rmse": rmse,
        "edge_bias_mean": float(np.mean(e_edges - t_edges)),
        "edge_coverage_95": covered,
        "n_edges": len(pairs),
        "threshold_diff_rmse": threshold_diff_rmse,
        "converged": bool(fit.converged),
        "elapsed_s": round(time.time() - t0, 1),
    }
    recovery.append(row)
    print(row, flush=True)
R["B_recovery_mple"] = recovery

# recovery figure at n = 2000
X2000 = op.simulate_data(true_model, n_obs=2000, seed=2100 + 2000,
                         burn_in=800, thin=8)
fit2000 = op.fit_mple(X2000, node_names=true_model.node_names, n_categories=5,
                      penalty="ridge", lambda_=1.0, coding="centered")
fig, ax = op.plot_recovery(true_model, fit2000.model, se_omega=fit2000.se_omega)
fig.savefig(os.path.join(FIGURES, "fig_recovery_mple.png"), dpi=200)
plt.close(fig)

# hold-out predictive score across n
hs = []
for n_obs in [500, 2000]:
    X = op.simulate_data(true_model, n_obs=n_obs, seed=3100 + n_obs,
                         burn_in=800, thin=8)
    fit_r = op.fit_mple(X, node_names=true_model.node_names, n_categories=5,
                        penalty="ridge", lambda_=1.0, coding="centered")
    fit_l = op.fit_mple(X, node_names=true_model.node_names, n_categories=5,
                        penalty="lasso", lambda_=None, coding="centered")
    m_empty = op.OrdinalPNM(true_model.node_names, 5)
    hs.append({
        "n_obs": n_obs,
        "heldout_ridge": float(op.heldout_logscore(X, fit_r.model, seed=5)),
        "heldout_lasso_ebic": float(op.heldout_logscore(X, fit_l.model, seed=5)),
        "heldout_null": float(op.heldout_logscore(X, m_empty, seed=5)),
        "lasso_edges_kept": len(fit_l.model.edges),
    })
    print(hs[-1], flush=True)
R["B_heldout"] = hs

# Bayesian recovery on the n=1000 dataset
section("B2. Bayesian pseudo-posterior recovery (n = 1000)")
t0 = time.time()
X1000 = op.simulate_data(true_model, n_obs=1000, seed=4100, burn_in=800, thin=8)
bayes = op.fit_bayes(X1000, node_names=true_model.node_names, n_categories=5,
                     n_iter=3000, burn_in=1000, n_chains=3, seed=11,
                     coding="centered")
e_edges_b = np.array([bayes.model.omega[i, j] for i, j in pairs])
R["B_bayes"] = {
    "edge_rmse": float(np.sqrt(np.mean((t_edges - e_edges_b) ** 2))),
    "max_rhat": float(max(bayes.rhat.values())),
    "min_ess": float(min(bayes.ess.values())),
    "acceptance": bayes.acceptance,
    "elapsed_s": round(time.time() - t0, 1),
}
print(R["B_bayes"], flush=True)

# ---------------------------------------------------------------------------
# C. Exact MLE vs MPLE agreement
# ---------------------------------------------------------------------------
section("C. Exact MLE vs MPLE agreement")
agree = []
for seed in [71, 72, 73]:
    m_small = op.random_model(n_nodes=3, n_categories=4, seed=seed,
                              omega_scale=0.35, threshold_scale=0.5,
                              coding="centered")
    Xs = op.simulate_data(m_small, n_obs=3000, seed=seed + 700, burn_in=600,
                          thin=6)
    fx = op.fit_exact_mle(Xs, node_names=m_small.node_names, n_categories=4,
                          coding="centered")
    fp = op.fit_mple(Xs, node_names=m_small.node_names, n_categories=4,
                     penalty=None, coding="centered")
    d = float(np.max(np.abs(fx.model.omega - fp.model.omega)))
    agree.append({"seed": seed, "max_edge_difference": d})
    print(agree[-1], flush=True)
R["C_exact_vs_mple"] = agree

# ---------------------------------------------------------------------------
# D. Alignment across beta and h
# ---------------------------------------------------------------------------
section("D. Alignment sweep (beta x h)")
t0 = time.time()
sweep = op.alignment_sweep(
    n_nodes=10,
    h_values=(2, 4, 6, 10, 14),
    beta_values=(0.5, 0.8, 1.0, 1.5, 2.0, 4.0),
    edge_prob=0.3,
    omega_value=1.0,
    n_samples=1000,
    burn_in=800,
    seed=12,
    coding="centered",
)
R["D_alignment"] = {
    "beta_values": sweep["beta_values"],
    "h_values": sweep["h_values"],
    "max_abs_mean": sweep["max_abs_mean"].tolist(),
    "elapsed_s": round(time.time() - t0, 1),
}
print("max|x_mean| table:\n", np.round(sweep["max_abs_mean"], 2), flush=True)
fig, ax = op.plot_alignment_sweep(sweep)
fig.savefig(os.path.join(FIGURES, "fig_alignment_sweep.png"), dpi=200)
plt.close(fig)

# ---------------------------------------------------------------------------
# E. Context-field response and hysteresis
# ---------------------------------------------------------------------------
section("E. Context field response and hysteresis")
n_rs = 6
om_rs = np.zeros((n_rs, n_rs))
links = [(0, 1, 0.5), (0, 2, 0.45), (1, 3, 0.5), (2, 3, 0.45),
         (3, 4, 0.4), (3, 5, 0.35), (4, 5, 0.3)]
for i, j, w in links:
    om_rs[i, j] = om_rs[j, i] = w
rs_names = ["awareness_of_God", "closeness_divine", "daily_spirit_exp",
            "gratitude_prayer", "positive_coping", "meaning"]
m_rs = op.OrdinalPNM(rs_names, 5, omega=om_rs,
                     thresholds=[0.4, 0.2, 0.0, -0.2, -0.4] * n_rs,
                     beta=1.0, J=1.0, coding="centered")
resp = op.context_response(m_rs, 0, field_strengths=np.linspace(-2, 2, 9),
                           n_samples=1500, burn_in=1200, seed=7)
R["E_context_response"] = {
    "field_strengths": [float(g) for g in resp["field_strengths"]],
    "mean_states": resp["mean_states"].tolist(),
    "node_names": rs_names,
}
fig, ax = op.plot_context_response({**resp, "node_names": rs_names})
ax.set_title("R/S network response to an external field on awareness of God")
fig.savefig(os.path.join(FIGURES, "fig_context_response.png"), dpi=200)
plt.close(fig)

hyst = op.context_hysteresis(m_rs, 0, field_strengths=np.linspace(-2.5, 2.5, 9),
                             n_samples=2000, burn_in=1500, seed=21)
gap = float(np.max(np.abs(hyst["up_means"][:, 0] - hyst["down_means"][:, 0])))
R["E_hysteresis"] = {
    "field_strengths": [float(g) for g in hyst["field_strengths"]],
    "up_means_target": hyst["up_means"][:, 0].tolist(),
    "down_means_target": hyst["down_means"][:, 0].tolist(),
    "max_gap": gap,
    "coupling": "moderate (omega 0.3-0.5)",
}
fig, ax = op.plot_context_hysteresis(hyst, node_names=rs_names)
fig.savefig(os.path.join(FIGURES, "fig_hysteresis.png"), dpi=200)
plt.close(fig)
print(f"hysteresis max gap (moderate coupling) = {gap:.3f}", flush=True)

# strong-coupling contrast: same topology, stronger interactions
om_strong = om_rs.copy() * 2.2
m_strong = op.OrdinalPNM(rs_names, 5, omega=om_strong,
                         thresholds=[0.4, 0.2, 0.0, -0.2, -0.4] * n_rs,
                         beta=1.0, J=1.0, coding="centered")
hyst2 = op.context_hysteresis(m_strong, 0, field_strengths=np.linspace(-2.5, 2.5, 9),
                              n_samples=2000, burn_in=1500, seed=21)
gap2 = float(np.max(np.abs(hyst2["up_means"][:, 0] - hyst2["down_means"][:, 0])))
R["E_hysteresis_strong"] = {
    "field_strengths": [float(g) for g in hyst2["field_strengths"]],
    "up_means_target": hyst2["up_means"][:, 0].tolist(),
    "down_means_target": hyst2["down_means"][:, 0].tolist(),
    "max_gap": gap2,
    "coupling": "strong (omega 0.66-1.1)",
}
fig, ax = op.plot_context_hysteresis(hyst2, node_names=rs_names)
ax.set_title("Strong-coupling R/S network: field sweeps on awareness of God")
fig.savefig(os.path.join(FIGURES, "fig_hysteresis_strong.png"), dpi=200)
plt.close(fig)
print(f"hysteresis max gap (strong coupling) = {gap2:.3f}", flush=True)

# ---------------------------------------------------------------------------
# F. Case study 1: Act of God R/S network (synthetic demonstration)
# ---------------------------------------------------------------------------
section("F. Act of God case study (synthetic data, clearly labeled)")
t0 = time.time()
X_rs = op.simulate_data(m_rs, n_obs=800, seed=55, burn_in=1000, thin=10)
fit_rs = op.fit_mple(X_rs, node_names=rs_names, n_categories=5,
                     penalty="lasso", lambda_=None, refit_selected=True,
                     coding="centered")
t_edges_rs = np.array([m_rs.omega[i, j] for i in range(6) for j in range(i + 1, 6)])
e_edges_rs = np.array([fit_rs.model.omega[i, j]
                       for i in range(6) for j in range(i + 1, 6)])
R["F_act_of_god"] = {
    "true_edges": {f"{rs_names[i]}-{rs_names[j]}": float(m_rs.omega[i, j])
                   for i in range(6) for j in range(i + 1, 6)},
    "estimated_edges": {f"{rs_names[i]}-{rs_names[j]}": float(fit_rs.model.omega[i, j])
                        for i in range(6) for j in range(i + 1, 6)},
    "edge_rmse": float(np.sqrt(np.mean((t_edges_rs - e_edges_rs) ** 2))),
    "message": fit_rs.message,
    "elapsed_s": round(time.time() - t0, 1),
}
print(R["F_act_of_god"], flush=True)

fig, ax = op.plot_network(m_rs)
ax.set_title("Act of God case: hypothesized R/S network (true parameters)")
fig.savefig(os.path.join(FIGURES, "fig_aog_true_network.png"), dpi=200)
plt.close(fig)
fig, ax = op.plot_network(fit_rs.model)
ax.set_title("Act of God case: EBIC-lasso estimated network (synthetic data)")
fig.savefig(os.path.join(FIGURES, "fig_aog_est_network.png"), dpi=200)
plt.close(fig)
fig, ax = op.plot_recovery(m_rs, fit_rs.model)
ax.set_title("Act of God case: edge recovery (synthetic data)")
fig.savefig(os.path.join(FIGURES, "fig_aog_recovery.png"), dpi=200)
plt.close(fig)

# ---------------------------------------------------------------------------
# G. Case study 2: coping/emotion network (tutorial independent example)
# ---------------------------------------------------------------------------
section("G. Coping/emotion case study (synthetic)")
t0 = time.time()
cop_names = ["workload", "worry", "sleep_quality", "fatigue",
             "positive_affect", "negative_affect"]
n_cp = 6
om_cp = np.zeros((n_cp, n_cp))
links_cp = [(0, 1, 0.5), (1, 2, -0.45), (1, 5, 0.5), (2, 3, -0.5),
            (3, 5, 0.4), (4, 5, -0.4), (2, 4, 0.3), (0, 5, 0.25)]
for i, j, w in links_cp:
    om_cp[i, j] = om_cp[j, i] = w
m_cp = op.OrdinalPNM(cop_names, 5, omega=om_cp,
                     thresholds=[0.35, 0.1, -0.1, -0.3, 0.1] * n_cp,
                     coding="centered")
X_cp = op.simulate_data(m_cp, n_obs=1000, seed=66, burn_in=1000, thin=10)
fit_cp = op.fit_mple(X_cp, node_names=cop_names, n_categories=5,
                     penalty="lasso", lambda_=None, refit_selected=True,
                     coding="centered")
te_cp = np.array([m_cp.omega[i, j] for i in range(6) for j in range(i + 1, 6)])
ee_cp = np.array([fit_cp.model.omega[i, j]
                  for i in range(6) for j in range(i + 1, 6)])
R["G_coping"] = {
    "true_edges": {f"{cop_names[i]}-{cop_names[j]}": float(m_cp.omega[i, j])
                   for i in range(6) for j in range(i + 1, 6)},
    "estimated_edges": {f"{cop_names[i]}-{cop_names[j]}": float(fit_cp.model.omega[i, j])
                        for i in range(6) for j in range(i + 1, 6)},
    "edge_rmse": float(np.sqrt(np.mean((te_cp - ee_cp) ** 2))),
    "message": fit_cp.message,
    "elapsed_s": round(time.time() - t0, 1),
}
print(R["G_coping"], flush=True)

fig, ax = op.plot_network(fit_cp.model)
ax.set_title("Daily coping/emotion network: estimated interactions (synthetic data)")
fig.savefig(os.path.join(FIGURES, "fig_coping_network.png"), dpi=200)
plt.close(fig)
fig, ax = op.plot_recovery(m_cp, fit_cp.model)
ax.set_title("Coping/emotion example: edge recovery (synthetic data)")
fig.savefig(os.path.join(FIGURES, "fig_coping_recovery.png"), dpi=200)
plt.close(fig)
fig, ax = op.plot_thresholds(fit_cp.model)
fig.savefig(os.path.join(FIGURES, "fig_coping_thresholds.png"), dpi=200)
plt.close(fig)
fig, ax = op.plot_category_probabilities(model=m_cp, samples=X_cp[:2000])
fig.savefig(os.path.join(FIGURES, "fig_coping_categories.png"), dpi=200)
plt.close(fig)

with open(os.path.join(RESULTS, "validation_results.json"), "w") as f:
    json.dump(R, f, indent=2, default=float, allow_nan=False)
print("\nSaved:", os.path.join(RESULTS, "validation_results.json"))
print("DONE")
