"""Tests for exact probability computations and normalization."""
import numpy as np
import pytest

import ordinal_pnm as op
from ordinal_pnm.exceptions import ComputationLimitError


def test_exact_distribution_normalizes():
    m = op.random_model(n_nodes=4, n_categories=5, seed=3)  # 5^4 = 625 configs
    p = op.exact_distribution(m)
    assert p.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.all(p >= 0)
    assert len(p) == 625


def test_log_partition_matches_distribution():
    m = op.random_model(n_nodes=3, n_categories=4, seed=5)
    logZ = op.exact_log_partition(m)
    log_terms = np.array([-m.beta * m.energy(x) for x in op.iter_configurations(m)])
    assert logZ == pytest.approx(float(np.logaddexp.reduce(log_terms)))
    # log probabilities equal log_terms - logZ
    p = op.exact_distribution(m, log=True)
    assert np.allclose(p, log_terms - logZ)


def test_boltzmann_probabilities_from_energy():
    m = op.random_model(n_nodes=3, n_categories=3, seed=8)
    p = op.exact_distribution(m)
    logZ = op.exact_log_partition(m)
    for k, x in enumerate(op.iter_configurations(m)):
        manual = np.exp(-m.beta * m.energy(x) - logZ)
        assert p[k] == pytest.approx(manual, rel=1e-10, abs=1e-15)


def test_marginals_sum_to_one():
    m = op.random_model(n_nodes=3, n_categories=4, seed=12)
    marg = op.exact_marginals(m)
    for a in marg:
        assert a.sum() == pytest.approx(1.0, abs=1e-12)


def test_marginals_match_bruteforce():
    m = op.random_model(n_nodes=3, n_categories=3, seed=14)
    marg = op.exact_marginals(m)
    counts = np.zeros((3, 3))
    for x in op.simulate_data(m, n_obs=20000, seed=6):
        counts[0, x[0] - 1] += 1
        counts[1, x[1] - 1] += 1
        counts[2, x[2] - 1] += 1
    emp = counts / counts.sum(axis=1, keepdims=True)
    for i in range(3):
        assert np.max(np.abs(marg[i] - emp[i])) < 0.02


def test_pairwise_expectations_symmetry():
    m = op.random_model(n_nodes=3, n_categories=4, seed=15)
    E = op.exact_pairwise_expectations(m)
    assert np.allclose(E, E.T)


def test_configuration_index_roundtrip():
    m = op.OrdinalPNM(["a", "b", "c"], [3, 4, 5])
    for idx in [0, 1, 7, 13, 59, 59]:
        x = op.index_to_configuration(m, idx)
        assert op.configuration_index(m, x) == idx
    total = 3 * 4 * 5
    assert op.configuration_count(m) == total
    seen = {op.configuration_index(m, op.index_to_configuration(m, k)) for k in range(total)}
    assert len(seen) == total


def test_computation_limit():
    m = op.OrdinalPNM([f"n{i}" for i in range(12)], 5)  # 5^12 = 244M
    with pytest.raises(ComputationLimitError):
        op.exact_distribution(m, limit=1000)


def test_beta_zero_is_uniform():
    m = op.random_model(n_nodes=3, n_categories=3, seed=18)
    m.beta = 0.0
    p = op.exact_distribution(m)
    assert np.allclose(p, 1.0 / len(p))


def test_gpcm_view_provides_all_pieces():
    m = op.random_model(n_nodes=3, n_categories=4, seed=22)
    for i in range(3):
        view = op.gpcm_view(m, i)
        assert view["slope"] == pytest.approx(m.beta * m.J)
        assert len(view["intercepts"]) == m.h[i]
        assert view["categories"] == list(range(1, m.h[i] + 1))
        assert callable(view["score"])
