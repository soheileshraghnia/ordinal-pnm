"""Tests for the OrdinalPNM model class: specification, energy, conditionals."""
import numpy as np
import pytest

import ordinal_pnm as op
from ordinal_pnm.exceptions import ModelSpecificationError, IdentificationError


def test_minimal_construction():
    m = op.OrdinalPNM(["a", "b"], 5)
    assert m.n_nodes == 2
    assert m.h == (5, 5)
    assert np.allclose(m.omega, 0)
    for a in m.alpha:
        assert np.allclose(a, 0)
    assert m.beta == 1.0 and m.J == 1.0


def test_per_node_categories():
    m = op.OrdinalPNM(["a", "b", "c"], [2, 3, 7])
    assert m.h == (2, 3, 7)


def test_rejects_bad_specifications():
    with pytest.raises(ModelSpecificationError):
        op.OrdinalPNM(["a"], 1)  # too few categories
    with pytest.raises(ModelSpecificationError):
        op.OrdinalPNM(["a", "a"], 3)  # duplicate names
    with pytest.raises(ModelSpecificationError):
        op.OrdinalPNM(["a", "b"], 3, omega=np.array([[0.0, 1.0], [2.0, 0.0]]))  # asymmetric
    with pytest.raises(ModelSpecificationError):
        op.OrdinalPNM(["a", "b"], 3, omega=np.array([[1.0, 0.0], [0.0, 0.0]]))  # nonzero diag
    with pytest.raises(ModelSpecificationError):
        op.OrdinalPNM(["a", "b"], 3, beta=-1.0)  # negative beta
    with pytest.raises(ModelSpecificationError):
        op.OrdinalPNM(["a", "b"], 3, coding="bogus")


def test_energy_matches_hand_computation():
    # H = -J sum w_ij v_i v_j - sum alpha_ic I(x_i = c)
    m = op.OrdinalPNM(
        ["a", "b"], 3,
        omega=np.array([[0.0, 0.5], [0.5, 0.0]]),
        thresholds=[0.2, -0.1, 0.0, 0.4, 0.1, -0.3],
    )
    x = [3, 1]  # v = (3, 1)
    interaction = 0.5 * 3 * 1
    field = 0.0 + 0.4  # alpha_{a,3} + alpha_{b,1}
    expected = -interaction - field
    assert m.energy(x) == pytest.approx(expected)


def test_energy_many_matches_energy():
    m = op.random_model(n_nodes=4, n_categories=4, seed=11)
    X = op.simulate_data(m, n_obs=50, seed=5)
    e_single = np.array([m.energy(r) for r in X])
    e_vec = m.energy_many(X)
    assert np.allclose(e_single, e_vec)


def test_threshold_shift_invariance():
    """Adding a constant to all thresholds of a node must not change P(x)."""
    m1 = op.random_model(n_nodes=3, n_categories=4, seed=2)
    m2 = m1.copy()
    shift = np.array([0.7] * 4)
    m2._alpha[1] = m2._alpha[1] + shift
    p1 = op.exact_distribution(m1)
    p2 = op.exact_distribution(m2)
    assert np.allclose(p1, p2)
    # conditionals also unchanged
    x = [2, 4, 1]
    assert np.allclose(m1.conditional_probs(1, x), m2.conditional_probs(1, x))


def test_beta_scale_equivalence():
    """model(beta=1, w, a) == model(beta=2, w/2, a/2) in distribution."""
    m1 = op.OrdinalPNM(["a", "b", "c"], 3, omega=0.4 * (np.ones((3, 3)) - np.eye(3)),
                       thresholds=0.3 * np.ones(9), beta=1.0)
    m2 = op.OrdinalPNM(["a", "b", "c"], 3, omega=0.2 * (np.ones((3, 3)) - np.eye(3)),
                       thresholds=0.15 * np.ones(9), beta=2.0)
    p1 = op.exact_distribution(m1)
    p2 = op.exact_distribution(m2)
    assert np.allclose(p1, p2)


@pytest.mark.parametrize("coding", ["raw", "centered"])
def test_conditional_from_joint(coding):
    """The conditional derived from H matches the joint under both codings."""
    omega = np.array([[0.0, 0.40, -0.20],
                      [0.40, 0.0, 0.30],
                      [-0.20, 0.30, 0.0]])
    thresholds = [0.2, -0.1, -0.1,
                  -0.2, 0.3, -0.1,
                  0.1, -0.25, 0.15]
    m = op.OrdinalPNM(["a", "b", "c"], 3, omega=omega,
                      thresholds=thresholds, beta=1.3, J=0.7,
                      coding=coding)
    probs = op.exact_distribution(m)
    x = [1, 3, 2]
    i = 1
    # brute force conditional from the joint
    num = np.zeros(3)
    for k, conf in enumerate(op.iter_configurations(m)):
        conf = np.asarray(conf)
        if list(conf[[0, 2]]) == list(np.asarray(x)[[0, 2]]):
            num[int(conf[i]) - 1] += probs[k]
    cond_joint = num / num.sum()
    cond_model = m.conditional_probs(i, x)
    assert np.allclose(cond_joint, cond_model, atol=1e-10)


def test_conditional_is_gpcm_form():
    """Conditional equals a GPCM-form softmax computed independently."""
    m = op.random_model(n_nodes=4, n_categories=5, seed=9)
    x = op.simulate_data(m, n_obs=1, seed=4)[0]
    i = 2
    s_i = m.network_score(i, x)
    v = m.values[i]
    alpha = m.alpha[i]
    u = m.beta * (m.J * v * s_i + alpha)
    p_manual = np.exp(u - u.max())
    p_manual /= p_manual.sum()
    assert np.allclose(p_manual, m.conditional_probs(i, x))


def test_gpcm_view_consistency():
    m = op.random_model(n_nodes=3, n_categories=4, seed=13)
    view = op.gpcm_view(m, 0)
    x = [2, 1, 4]
    theta = view["score"](x)
    u = view["slope"] * view["numeric_values"] * theta + view["intercepts"]
    p = np.exp(u - u.max())
    p /= p.sum()
    assert np.allclose(p, m.conditional_probs(0, x))
    assert view["slope"] == pytest.approx(m.beta * m.J)


def test_edge_mask_forces_zero():
    mask = np.array([[False, True, False], [True, False, True], [False, True, False]])
    m = op.OrdinalPNM(["a", "b", "c"], 3,
                      omega=np.array([[0, 0.9, 0.5], [0.9, 0, 0.7], [0.5, 0.7, 0]]),
                      edge_mask=mask)
    assert m.omega[0, 2] == 0.0 and m.omega[2, 0] == 0.0
    assert m.omega[0, 1] == 0.9 and m.omega[1, 2] == 0.7


def test_canonicalize_preserves_distribution():
    m = op.random_model(n_nodes=3, n_categories=4, seed=17)
    mc = m.canonicalize()
    for a in mc.alpha:
        assert a.sum() == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(op.exact_distribution(m), op.exact_distribution(mc))


def test_with_fields_shifts_conditional():
    m = op.OrdinalPNM(["a", "b"], 5, omega=np.array([[0, 0.3], [0.3, 0]]))
    shifted = m.with_fields(0, np.array([-0.5, -0.25, 0.0, 0.25, 0.5]))
    x = [3, 4]
    p0 = m.conditional_probs(0, x)
    p1 = shifted.conditional_probs(0, x)
    assert not np.allclose(p0, p1)
    # higher categories become more likely
    assert np.sum(p1[2:]) > np.sum(p0[2:])
    # element b unaffected
    assert np.allclose(m.conditional_probs(1, x), shifted.conditional_probs(1, x))


def test_centered_coding_changes_values_not_categories():
    m_raw = op.OrdinalPNM(["a", "b"], 5, coding="raw")
    m_cen = op.OrdinalPNM(["a", "b"], 5, coding="centered")
    assert np.allclose(m_raw.values[0], [1, 2, 3, 4, 5])
    assert np.allclose(m_cen.values[0], [-1, -0.5, 0, 0.5, 1])
    assert m_raw.h == m_cen.h


def test_serialization_roundtrip(tmp_path):
    m = op.random_model(n_nodes=3, n_categories=4, seed=21)
    m.save(tmp_path / "model.json")
    m2 = op.OrdinalPNM.load(tmp_path / "model.json")
    assert m2.node_names == m.node_names
    assert np.allclose(m2.omega, m.omega)
    for a1, a2 in zip(m.alpha, m2.alpha):
        assert np.allclose(a1, a2)
    assert m2.beta == m.beta and m2.J == m.J


def test_identification_guard():
    with pytest.raises(IdentificationError):
        op.OrdinalPNM.check_identification(beta=1.0, J=1.0, free_beta=True, free_J=True)
    # fixing one of them is fine
    op.OrdinalPNM.check_identification(beta=1.0, J=1.0, free_beta=False, free_J=True)
    op.OrdinalPNM.check_identification(beta=1.0, J=1.0, free_beta=True, free_J=False)


def test_check_state_rejects_out_of_range():
    m = op.OrdinalPNM(["a", "b"], 4)
    with pytest.raises(ModelSpecificationError):
        m.check_state([0, 1])
    with pytest.raises(ModelSpecificationError):
        m.check_state([1, 5])
