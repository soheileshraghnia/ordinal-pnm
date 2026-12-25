"""Tests for diagnostics: R-hat, ESS, TV distance, stability, held-out scores."""
import numpy as np
import pytest

import ordinal_pnm as op
from ordinal_pnm.diagnostics import (
    bootstrap_edge_stability,
    compare_fits,
    effective_sample_size,
    heldout_logscore,
    split_rhat,
    tv_distance,
)


def test_split_rhat_identical_chains():
    rng = np.random.default_rng(1)
    chains = rng.normal(0, 1, size=(4, 2000))
    assert split_rhat(chains) == pytest.approx(1.0, abs=0.01)


def test_split_rhat_detects_divergence():
    rng = np.random.default_rng(2)
    chains = rng.normal(0, 1, size=(4, 2000))
    chains[0] += 5.0  # one chain shifted far away
    assert split_rhat(chains) > 1.5


def test_split_rhat_single_chain_splits():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, size=2000)
    assert split_rhat(x) == pytest.approx(1.0, abs=0.02)
    x[:1000] += 3.0
    assert split_rhat(x) > 1.2


def test_ess_bounds_and_iid():
    rng = np.random.default_rng(4)
    chains = rng.normal(0, 1, size=(3, 2000))
    ess = effective_sample_size(chains)
    assert 0 < ess <= 3 * 2000
    # strongly autocorrelated chains have lower ESS
    ar = np.zeros((3, 2000))
    ar[:, 0] = rng.normal(0, 1, size=3)
    rho = 0.95
    for t in range(1, 2000):
        ar[:, t] = rho * ar[:, t - 1] + rng.normal(0, 0.3, size=3)
    ess_ar = effective_sample_size(ar)
    assert ess_ar < 0.2 * ess


def test_ess_and_rhat_handle_nonfinite_chains_without_hanging():
    x = np.ones((3, 50), dtype=float)
    x[1, 7] = np.nan
    assert np.isnan(effective_sample_size(x))
    assert np.isnan(split_rhat(x))


def test_tv_distance_properties():
    p = np.array([0.2, 0.3, 0.5])
    assert tv_distance(p, p) == 0.0
    q = np.array([0.5, 0.3, 0.2])
    assert tv_distance(p, q) == pytest.approx(0.3)
    assert tv_distance(np.ones(4) / 4, np.array([1.0, 0, 0, 0])) == pytest.approx(0.75)


def test_bootstrap_edge_stability():
    # balanced scenario: counteracting thresholds avoid the ceiling effect
    # that positive raw-coded interactions can produce
    model = op.OrdinalPNM(
        ["a", "b", "c"], 3,
        omega=np.array([[0, 0.5, 0], [0.5, 0, 0.0], [0, 0.0, 0]]),
        thresholds=[0.8, 0.0, -0.8] * 3,
    )
    import pandas as pd

    X = op.simulate_data(model, n_obs=600, seed=10, thin=4)
    df = pd.DataFrame(X, columns=["a", "b", "c"])
    # Use a fixed penalty here so this unit test isolates bootstrap stability.
    # EBIC lambda-path selection is tested separately; retuning a 15-point
    # path in every bootstrap replicate makes this functional test needlessly
    # expensive without improving its assertion coverage.
    stab = bootstrap_edge_stability(
        df, op.fit_mple, n_boot=12, seed=11, penalty="lasso", lambda_=50.0
    )
    key = ("a", "b")
    assert key in stab
    assert stab[key]["selection"] > 0.5
    assert stab[key]["sign_stability"] > 0.8
    # absent edge selected rarely
    assert stab[("a", "c")]["selection"] < 0.5


def test_heldout_logscore_finite_and_informative():
    m1 = op.OrdinalPNM(
        ["a", "b", "c"], 4,
        omega=np.array([[0, 0.5, 0], [0.5, 0, 0], [0, 0, 0]]),
    )
    X = op.simulate_data(m1, n_obs=600, seed=20, thin=4)
    # model with the true edge fits better than an empty model
    m_empty = op.OrdinalPNM(["a", "b", "c"], 4)
    s_true = heldout_logscore(X, m1, seed=5)
    s_empty = heldout_logscore(X, m_empty, seed=5)
    assert np.isfinite(s_true) and np.isfinite(s_empty)
    assert s_true > s_empty


def test_compare_fits_prefers_correct_model():
    # balanced scenario (counteracting thresholds) so the data are not
    # concentrated on the top category by the raw-coded interaction
    m1 = op.OrdinalPNM(
        ["a", "b", "c"], 4,
        omega=np.array([[0, 0.35, 0], [0.35, 0, 0.3], [0, 0.3, 0]]),
        thresholds=[0.35, 0.1, -0.1, -0.35] * 3,
    )
    X = op.simulate_data(m1, n_obs=800, seed=30, thin=4)
    fit_true = op.fit_mple(X, node_names=["a", "b", "c"], n_categories=4, penalty=None)
    fit_empty = op.fit_mple(X, node_names=["a", "b", "c"], n_categories=4,
                            penalty="lasso", lambda_=2000.0)
    rows = compare_fits(X, fit_true, fit_empty, names=["with-edges", "near-empty"])
    assert len(rows) == 2
    assert rows[0]["AIC"] < rows[1]["AIC"]
    assert rows[0]["BIC"] < rows[1]["BIC"]
    assert rows[0]["log_pl"] > rows[1]["log_pl"]


def test_fit_summary_strings():
    model = op.random_model(n_nodes=3, n_categories=3, seed=40)
    X = op.simulate_data(model, n_obs=300, seed=41, thin=4)
    fit = op.fit_mple(X, node_names=model.node_names, n_categories=3, penalty=None)
    s = fit.summary()
    assert "pseudo-likelihood" in s
    assert "converged = True" in s
