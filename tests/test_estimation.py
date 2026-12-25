"""Tests for estimation: gradients, Hessian, recovery, Bayesian sampler."""
import numpy as np
import pytest

import ordinal_pnm as op
from ordinal_pnm.estimation import (
    _ParamMap, _PseudoLikelihood, _independence_log_acceptance,
)
from ordinal_pnm.exceptions import EstimationError


def _make_pl(seed=1, n=6, h=5, n_obs=400):
    model = op.random_model(n_nodes=n, n_categories=h, seed=seed,
                            omega_scale=0.3, threshold_scale=0.6)
    X = op.simulate_data(model, n_obs=n_obs, seed=seed + 100, burn_in=400, thin=4)
    template = op.OrdinalPNM(model.node_names, h)
    pl = _PseudoLikelihood(X, template)
    return pl, model, X


def test_independence_mh_ratio_includes_proposal_correction():
    # Two-state target pi=(.8,.2) and independent proposal q=(.2,.8).
    # Correct MH acceptance gives detailed balance: .8 * .8 * .0625 =
    # .2 * .2 * 1 = .04. Omitting q(current)/q(proposed) fails this test.
    log_pi = np.log(np.array([0.8, 0.2]))
    log_q = np.log(np.array([0.2, 0.8]))
    log_alpha_01 = _independence_log_acceptance(
        log_pi[0], log_pi[1], log_q[0], log_q[1]
    )
    log_alpha_10 = _independence_log_acceptance(
        log_pi[1], log_pi[0], log_q[1], log_q[0]
    )
    alpha_01 = min(1.0, float(np.exp(log_alpha_01)))
    alpha_10 = min(1.0, float(np.exp(log_alpha_10)))
    flow_01 = 0.8 * 0.8 * alpha_01
    flow_10 = 0.2 * 0.2 * alpha_10
    assert alpha_01 == pytest.approx(0.0625)
    assert alpha_10 == pytest.approx(1.0)
    assert flow_01 == pytest.approx(flow_10)


def test_pseudo_gradient_matches_numerical():
    pl, _, _ = _make_pl(seed=3)
    rng = np.random.default_rng(9)
    theta = rng.normal(0, 0.25, size=pl.pmap.dim)
    ell, g = pl.loglik_grad(theta)
    num = np.zeros_like(g)
    eps = 1e-6
    for k in range(len(theta)):
        tp = theta.copy(); tp[k] += eps
        tm = theta.copy(); tm[k] -= eps
        num[k] = (pl.loglik(tp) - pl.loglik(tm)) / (2 * eps)
    assert np.max(np.abs(g - num)) < 1e-4 * max(1.0, np.abs(num).max() + 1)


def test_pseudo_hessian_matches_numerical():
    pl, _, _ = _make_pl(seed=4, n=5, h=4, n_obs=250)
    rng = np.random.default_rng(11)
    theta = rng.normal(0, 0.2, size=pl.pmap.dim)
    ell, g, H = pl.loglik_grad_hess(theta)
    num_H = np.zeros_like(H)
    eps = 1e-5
    for k in range(len(theta)):
        tp = theta.copy(); tp[k] += eps
        tm = theta.copy(); tm[k] -= eps
        _, gp = pl.loglik_grad(tp)
        _, gm = pl.loglik_grad(tm)
        num_H[:, k] = (gp - gm) / (2 * eps)
    # allow small relative error
    scale = max(1.0, np.abs(num_H).max())
    assert np.max(np.abs(H - num_H)) < 5e-3 * scale


def test_mple_recovers_parameters():
    model = op.random_model(n_nodes=5, n_categories=4, seed=42,
                            omega_scale=0.35, threshold_scale=0.6)
    X = op.simulate_data(model, n_obs=2500, seed=430, burn_in=600, thin=5)
    fit = op.fit_mple(X, node_names=model.node_names, n_categories=4,
                      penalty=None)
    assert fit.converged
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    t = np.array([model.omega[i, j] for i, j in pairs])
    e = np.array([fit.model.omega[i, j] for i, j in pairs])
    rmse = float(np.sqrt(np.mean((t - e) ** 2)))
    assert rmse < 0.15, f"edge RMSE too large: {rmse}"
    # thresholds: compare identified differences (category contrasts)
    for i in range(5):
        d_true = model.alpha[i][1:] - model.alpha[i][:-1]
        d_est = fit.model.alpha[i][1:] - fit.model.alpha[i][:-1]
        assert np.max(np.abs(d_true - d_est)) < 0.35
    # canonical constraint holds
    for a in fit.model.alpha:
        assert a.sum() == pytest.approx(0.0, abs=1e-8)
    # beta = J = 1 by identification
    assert fit.model.beta == 1.0 and fit.model.J == 1.0


def test_mple_ridge_standard_errors_available():
    model = op.random_model(n_nodes=4, n_categories=3, seed=52, omega_scale=0.4)
    X = op.simulate_data(model, n_obs=1200, seed=520, thin=4)
    fit = op.fit_mple(X, node_names=model.node_names, n_categories=3,
                      penalty="ridge", lambda_=0.5)
    assert fit.se_omega is not None
    assert np.all(fit.se_omega > 0)
    table = fit.edge_table()
    assert {"node_i", "node_j", "omega", "se", "z"}.issubset(table.columns)


def test_mple_lasso_zeroes_weak_edges():
    # true model with only 3 nonzero edges
    om = np.zeros((5, 5))
    om[0, 1] = om[1, 0] = 0.6
    om[1, 2] = om[2, 1] = -0.5
    om[3, 4] = om[4, 3] = 0.45
    model = op.OrdinalPNM([f"n{i}" for i in range(5)], 4, omega=om,
                          thresholds=[0.3, -0.2, 0.0, 0.1] * 5,
                          coding="centered")
    X = op.simulate_data(model, n_obs=1000, seed=77, thin=5)
    fit = op.fit_mple(X, node_names=model.node_names, n_categories=4,
                      penalty="lasso", lambda_=None, refit_selected=True,
                      coding="centered")
    # true edges should mostly survive; absent edges should be zeroed
    kept = {(a, b) for a, b, w in fit.model.edges}
    assert ("n0", "n1") in kept
    assert ("n1", "n2") in kept
    assert ("n3", "n4") in kept
    all_pairs = {(f"n{i}", f"n{j}") for i in range(5) for j in range(i + 1, 5)}
    null_edges = all_pairs - {("n0", "n1"), ("n1", "n2"), ("n3", "n4")}
    kept_null = null_edges & kept
    assert len(kept_null) <= 2  # at most a couple of spurious survivors


def test_edge_mask_is_respected():
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, 1] = mask[1, 0] = True
    mask[1, 2] = mask[2, 1] = True
    model = op.random_model(n_nodes=4, n_categories=3, seed=88)
    X = op.simulate_data(model, n_obs=600, seed=880, thin=4)
    fit = op.fit_mple(X, node_names=model.node_names, n_categories=3,
                      edge_mask=mask, penalty=None)
    om = fit.model.omega
    assert om[0, 2] == 0.0 and om[0, 3] == 0.0 and om[2, 3] == 0.0
    assert om[0, 1] != 0.0 and om[1, 2] != 0.0


def test_exact_mle_matches_mple_closely():
    # on a small network with many observations, exact MLE and MPLE agree
    model = op.random_model(n_nodes=3, n_categories=3, seed=99,
                            omega_scale=0.35, threshold_scale=0.5)
    X = op.simulate_data(model, n_obs=4000, seed=990, burn_in=600, thin=6)
    fit_ex = op.fit_exact_mle(X, node_names=model.node_names, n_categories=3)
    fit_pl = op.fit_mple(X, node_names=model.node_names, n_categories=3, penalty=None)
    om_ex = fit_ex.model.omega
    om_pl = fit_pl.model.omega
    diff = np.max(np.abs(om_ex - om_pl))
    assert diff < 0.12, f"exact MLE vs MPLE differ too much: {diff}"


def test_exact_mle_recovers():
    model = op.random_model(n_nodes=3, n_categories=3, seed=101,
                            omega_scale=0.4, threshold_scale=0.5)
    X = op.simulate_data(model, n_obs=6000, seed=1010, burn_in=600, thin=8)
    fit = op.fit_exact_mle(X, node_names=model.node_names, n_categories=3)
    assert fit.converged
    pairs = [(i, j) for i in range(3) for j in range(i + 1, 3)]
    t = np.array([model.omega[i, j] for i, j in pairs])
    e = np.array([fit.model.omega[i, j] for i, j in pairs])
    assert float(np.sqrt(np.mean((t - e) ** 2))) < 0.12


def test_exact_mle_rejects_large_networks():
    X = np.random.default_rng(0).integers(1, 6, size=(50, 12))
    with pytest.raises(EstimationError):
        op.fit_exact_mle(X, n_categories=5)


def test_fit_bayes_recovery_and_convergence():
    model = op.random_model(n_nodes=4, n_categories=3, seed=202,
                            omega_scale=0.45, threshold_scale=0.5)
    X = op.simulate_data(model, n_obs=800, seed=2020, thin=5)
    fit = op.fit_bayes(X, node_names=model.node_names, n_categories=3,
                       n_iter=3500, burn_in=1500, n_chains=3, seed=7)
    # convergence
    worst_rhat = max(fit.rhat.values())
    assert worst_rhat < 1.15, f"R-hat too large: {worst_rhat}"
    min_ess = min(fit.ess.values())
    assert min_ess > 50
    # recovery of edges
    pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    t = np.array([model.omega[i, j] for i, j in pairs])
    e = np.array([fit.model.omega[i, j] for i, j in pairs])
    rmse = float(np.sqrt(np.mean((t - e) ** 2)))
    assert rmse < 0.25, f"Bayesian edge RMSE too large: {rmse}"
    # posterior summary table exists and reports quantiles
    summ = fit.posterior_summary()
    assert {"param", "mean", "sd", "q2.5", "q97.5", "rhat", "ess"}.issubset(summ.columns)
    # edge table with credible intervals
    et = fit.edge_table()
    assert {"ci_lower", "ci_upper"}.issubset(et.columns)


def test_param_map_roundtrip():
    model = op.random_model(n_nodes=4, n_categories=4, seed=303)
    template = op.OrdinalPNM(model.node_names, 4)
    pmap = _ParamMap(template)
    theta = pmap.theta_from_model(model.canonicalize())
    rebuilt = pmap.model_from_theta(theta)
    assert np.allclose(rebuilt.omega, model.omega)
    for a1, a2 in zip(rebuilt.alpha, model.canonicalize().alpha):
        assert np.allclose(a1, a2)
    # canonical constraint after rebuild
    for a in rebuilt.alpha:
        assert a.sum() == pytest.approx(0.0, abs=1e-10)


def test_dataframe_input_and_column_order():
    import pandas as pd

    model = op.random_model(n_nodes=3, n_categories=4, seed=404,
                            node_names=["n0", "n1", "n2"])
    X = op.simulate_data(model, n_obs=500, seed=4040, thin=4)
    df = pd.DataFrame(X, columns=model.node_names)
    fit1 = op.fit_mple(df, penalty=None)
    # shuffled column order must give the same network
    df2 = df[["n2", "n0", "n1"]]
    fit2 = op.fit_mple(df2, node_names=["n0", "n1", "n2"], penalty=None)
    om1 = fit1.model.omega
    om2 = fit2.model.omega
    # same node ordering after alignment
    names1 = fit1.model.node_names
    names2 = fit2.model.node_names
    assert names1 == names2
    assert np.allclose(om1, om2, atol=0.05)


def test_bad_data_rejected():
    with pytest.raises(EstimationError):
        op.fit_mple(np.array([[1.5, 2.0], [2.0, 1.0]]))  # non-integer
    with pytest.raises(EstimationError):
        op.fit_mple(np.array([[0, 2], [2, 1]]))  # code below 1
    with pytest.raises(EstimationError):
        op.fit_mple(np.array([[1, 6], [2, 1]]), n_categories=4)  # above h
