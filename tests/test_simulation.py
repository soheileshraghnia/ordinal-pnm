"""Tests for the equilibrium samplers (Gibbs and Metropolis-Hastings)."""
import numpy as np
import pytest

import ordinal_pnm as op
from ordinal_pnm.diagnostics import marginal_tv, tv_distance


def _small_model(seed=31):
    return op.random_model(n_nodes=4, n_categories=4, seed=seed,
                           omega_scale=0.5, threshold_scale=0.8)


def test_gibbs_matches_exact_distribution():
    m = _small_model(31)
    exact = op.exact_distribution(m)
    res = op.sample_gibbs(m, n_samples=30000, burn_in=2000, thin=2, seed=5)
    # configuration-level TV distance
    from collections import Counter

    counts = Counter(map(tuple, res.samples))
    emp = np.zeros(len(exact))
    for k, conf in enumerate(op.iter_configurations(m)):
        emp[k] = counts.get(tuple(map(int, conf)), 0)
    emp = emp / emp.sum()
    assert tv_distance(emp, exact) < 0.02
    # marginal-level TV
    assert marginal_tv(exact, res.samples, m) < 0.015


def test_metropolis_matches_exact_distribution():
    m = _small_model(37)
    exact = op.exact_distribution(m)
    res = op.sample_metropolis(m, n_samples=30000, burn_in=2000, thin=2, seed=6)
    from collections import Counter

    counts = Counter(map(tuple, res.samples))
    emp = np.zeros(len(exact))
    for k, conf in enumerate(op.iter_configurations(m)):
        emp[k] = counts.get(tuple(map(int, conf)), 0)
    emp = emp / emp.sum()
    assert tv_distance(emp, exact) < 0.03
    assert 0.05 < res.acceptance_rate < 0.98


def test_samplers_agree_with_each_other():
    m = _small_model(41)
    g = op.sample_gibbs(m, n_samples=20000, burn_in=1000, seed=8)
    mh = op.sample_metropolis(m, n_samples=20000, burn_in=1000, seed=9)
    assert np.max(np.abs(g.means - mh.means)) < 0.08
    for fg, fm in zip(g.category_frequencies, mh.category_frequencies):
        assert tv_distance(fg, fm) < 0.05


def test_seed_reproducibility():
    m = _small_model(43)
    r1 = op.sample_gibbs(m, n_samples=500, seed=123)
    r2 = op.sample_gibbs(m, n_samples=500, seed=123)
    assert np.array_equal(r1.samples, r2.samples)
    r3 = op.sample_metropolis(m, n_samples=500, seed=123)
    r4 = op.sample_metropolis(m, n_samples=500, seed=123)
    assert np.array_equal(r3.samples, r4.samples)


def test_initialization_is_used():
    # with burn_in=0 the first stored sample is the initial state after a
    # single single-site update, so it differs from the init in at most one
    # coordinate; a random init would differ in several coordinates on average
    m = _small_model(47)
    init = np.array([1, 1, 1, 1])
    r = op.sample_gibbs(m, n_samples=3, burn_in=0, seed=1, init=init)
    diff = np.sum(r.samples[0] != init)
    assert diff <= 1
    # also: invalid initial states are rejected
    with pytest.raises(Exception):
        op.sample_gibbs(m, n_samples=3, burn_in=0, seed=1, init=[0, 1, 1, 1])


def test_category_frequencies_normalize():
    m = _small_model(53)
    res = op.sample_gibbs(m, n_samples=2000, burn_in=500, seed=2)
    for f in res.category_frequencies:
        assert f.sum() == pytest.approx(1.0, abs=1e-12)
    assert res.samples.min() >= 1
    for i, h in enumerate(m.h):
        assert res.samples[:, i].max() <= h


def test_rescale_states():
    m = op.OrdinalPNM(["a", "b"], 5)
    X = np.array([[1, 3], [5, 1]])
    R = op.rescale_states(m, X)
    assert np.allclose(R, np.array([[-1.0, 0.0], [1.0, -1.0]]))


def test_alignment_sweep_runs_and_binds():
    res = op.alignment_sweep(
        n_nodes=6,
        h_values=(2, 4),
        beta_values=(0.5, 2.0),
        n_samples=200,
        burn_in=100,
        seed=3,
    )
    tab = res["max_abs_mean"]
    assert tab.shape == (2, 2)
    # stronger alignment weight must not reduce alignment
    assert tab[1, 0] >= tab[0, 0] - 0.15
    assert np.all(tab >= 0) and np.all(tab <= 1.0001)


def test_context_response_shifts_target():
    m = op.random_model(n_nodes=4, n_categories=4, seed=61,
                        omega_scale=0.6, threshold_scale=0.3)
    # strong interactions so the field can propagate
    res = op.context_response(m, 0, field_strengths=[-1.5, 0.0, 1.5],
                              n_samples=400, burn_in=300, seed=4)
    means = res["mean_states"]
    assert means[0, 0] < means[1, 0] < means[2, 0]  # monotone response in target


def test_context_hysteresis_returns_sweeps():
    m = op.random_model(n_nodes=3, n_categories=3, seed=67, omega_scale=0.8)
    res = op.context_hysteresis(m, 0, field_strengths=[-2.0, -1.0, 0.0, 1.0, 2.0],
                                n_samples=300, burn_in=200, seed=5)
    assert res["up_means"].shape == (5, 3)
    assert res["down_means"].shape == (5, 3)


def test_simulate_data_shapes_and_codes():
    m = op.random_model(n_nodes=5, n_categories=4, seed=71)
    X = op.simulate_data(m, n_obs=300, seed=72)
    assert X.shape == (300, 5)
    assert X.min() >= 1 and X.max() <= 4
