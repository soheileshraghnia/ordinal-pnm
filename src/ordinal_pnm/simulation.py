"""Simulation of the Ordinal PNM.

Two equilibrium samplers are provided, matching the update rules discussed by
Finnemann et al. (2026) and the *Act of God* framework:

* :func:`sample_gibbs` — a Glauber sampler that redraws the category of one
  randomly selected element from its full conditional
  ``P(x_i = c | x_{-i})`` (a Gibbs step for the ordinal model).
* :func:`sample_metropolis` — a Metropolis-Hastings sampler that proposes
  moving one randomly selected element to a *different* category and accepts
  the proposal with probability ``min{1, exp(-beta * dH)}``.

Both samplers target the Boltzmann distribution
``P(x) = exp(-beta H(x)) / Z``; :func:`sample_metropolis` additionally reports
its acceptance rate. Computational update steps are algorithmic units: they
are **not** clock time, and mapping them onto hours or days requires explicit
empirical calibration (see the source manuscripts).

Scenario helpers are included for the theory-driven simulations used in the
accompanying manuscripts: :func:`alignment_sweep` (how strongly the system
aligns as a function of the alignment weight ``beta`` and the number of
categories ``h``, mirroring the ordinal dynamics analyses of Finnemann et
al.), :func:`context_response` and :func:`context_hysteresis` (how a network
responds to an external field applied to one element), and
:func:`random_model` for generating synthetic networks and data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .models import CENTERED_CODING, OrdinalPNM

__all__ = [
    "SimulationResult",
    "sample_gibbs",
    "sample_metropolis",
    "rescale_states",
    "alignment_sweep",
    "context_response",
    "context_hysteresis",
    "random_model",
    "simulate_data",
]


@dataclass
class SimulationResult:
    """Container for equilibrium-simulation output.

    Attributes
    ----------
    samples : np.ndarray of shape (n_samples, N)
        Sampled configurations with integer category codes 1..h_i.
    model : OrdinalPNM
        The model that generated the samples.
    n_updates : int
        Total single-element update attempts performed.
    acceptance_rate : float or None
        Metropolis acceptance rate (``None`` for Gibbs).
    seed :
        Seed used (for reproducibility).
    """

    samples: np.ndarray
    model: OrdinalPNM
    n_updates: int
    acceptance_rate: Optional[float] = None
    seed: Optional[int] = None

    @property
    def means(self) -> np.ndarray:
        """Mean raw state per element (category codes 1..h_i)."""
        return self.samples.mean(axis=0)

    @property
    def rescaled_means(self) -> np.ndarray:
        """Mean state per element mapped to [-1, 1] (see :func:`rescale_states`)."""
        return rescale_states(self.model, self.samples).mean(axis=0)

    @property
    def category_frequencies(self) -> List[np.ndarray]:
        """Empirical category frequencies per element."""
        out = []
        for i, h in enumerate(self.model.h):
            counts = np.bincount(self.samples[:, i], minlength=h + 1)[1:]
            out.append(counts / counts.sum())
        return out

    def configuration_frequencies(self, top: Optional[int] = None) -> Dict[tuple, float]:
        """Empirical frequency of each observed configuration."""
        n, N = self.samples.shape
        codes = [tuple(map(int, row)) for row in self.samples]
        uniq: Dict[tuple, int] = {}
        for c in codes:
            uniq[c] = uniq.get(c, 0) + 1
        freq = {k: v / n for k, v in uniq.items()}
        if top is not None:
            freq = dict(sorted(freq.items(), key=lambda kv: -kv[1])[:top])
        return freq


def _initial_state(model: OrdinalPNM, init, rng) -> np.ndarray:
    if init is None:
        return rng.integers(1, np.asarray(model.h) + 1, size=model.n_nodes)
    return model.check_state(init)


def sample_gibbs(
    model: OrdinalPNM,
    n_samples: int = 1000,
    burn_in: int = 200,
    thin: int = 1,
    seed=None,
    init: Optional[Sequence[int]] = None,
) -> SimulationResult:
    """Equilibrium sampling with Glauber (single-site Gibbs) updates.

    At each step an element is chosen uniformly at random and its category is
    redrawn from the exact conditional ``P(x_i = c | x_{-i})`` of the Ordinal
    PNM. After ``burn_in`` updates, every ``thin``-th configuration is stored.
    """
    rng = np.random.default_rng(seed)
    n, N = int(n_samples), model.n_nodes
    xs = _initial_state(model, init, rng)
    values = model.values
    omega = model.omega
    alpha = model.alpha
    beta, J = model.beta, model.J

    total_updates = burn_in + n * thin
    out = np.empty((n, N), dtype=int)
    kept = 0
    for t in range(total_updates):
        i = int(rng.integers(0, N))
        v = np.array([values[j][xs[j] - 1] for j in range(N)], dtype=float)
        s_i = float(np.dot(omega[i], v))
        u = beta * (J * values[i] * s_i + alpha[i])
        u = u - u.max()
        p = np.exp(u)
        p /= p.sum()
        xs[i] = int(rng.choice(model.h[i], p=p)) + 1
        if t >= burn_in and (t - burn_in) % thin == 0 and kept < n:
            out[kept] = xs
            kept += 1
    return SimulationResult(
        samples=out, model=model, n_updates=total_updates, acceptance_rate=None, seed=seed
    )


def sample_metropolis(
    model: OrdinalPNM,
    n_samples: int = 1000,
    burn_in: int = 200,
    thin: int = 1,
    seed=None,
    init: Optional[Sequence[int]] = None,
) -> SimulationResult:
    """Equilibrium sampling with Metropolis-Hastings updates.

    One element is chosen uniformly at random and a *different* category is
    proposed uniformly among the remaining ``h_i - 1`` categories. The move is
    accepted with probability ``min{1, exp(-beta * (H(x') - H(x)))}``.
    """
    rng = np.random.default_rng(seed)
    n, N = int(n_samples), model.n_nodes
    xs = _initial_state(model, init, rng)
    H = model.energy(xs)

    total_updates = burn_in + n * thin
    out = np.empty((n, N), dtype=int)
    kept = 0
    accepted = 0
    proposed = 0
    beta = model.beta
    for t in range(total_updates):
        i = int(rng.integers(0, N))
        others = [c for c in range(1, model.h[i] + 1) if c != xs[i]]
        c_prop = others[int(rng.integers(0, len(others)))]
        x_new = xs.copy()
        x_new[i] = c_prop
        H_new = model.energy(x_new)
        dH = H_new - H
        proposed += 1
        if dH <= 0 or rng.random() < np.exp(-beta * dH):
            xs, H = x_new, H_new
            accepted += 1
        if t >= burn_in and (t - burn_in) % thin == 0 and kept < n:
            out[kept] = xs
            kept += 1
    return SimulationResult(
        samples=out,
        model=model,
        n_updates=total_updates,
        acceptance_rate=accepted / max(proposed, 1),
        seed=seed,
    )


def rescale_states(model: OrdinalPNM, X: np.ndarray) -> np.ndarray:
    """Map integer category codes to the centered scale [-1, 1] per element.

    Finnemann et al. (2026) use evenly spaced values in [-1, 1] to summarize
    ordinal alignment. This is an explicit summary coding; changing a model's
    interaction coding generally changes its implied probabilities and is not
    a probability-preserving relabeling.
    """
    X = np.asarray(X, dtype=int)
    out = np.empty_like(X, dtype=float)
    for i, h in enumerate(model.h):
        out[:, i] = 2.0 * (X[:, i] - 1) / (h - 1) - 1.0
    return out


# --------------------------------------------------------------------- scenarios
def alignment_sweep(
    n_nodes: int = 10,
    h_values: Sequence[int] = (2, 4, 6, 10, 14),
    beta_values: Sequence[float] = (0.5, 0.8, 1.0, 1.5, 2.0, 4.0),
    edge_prob: float = 0.3,
    omega_value: float = 1.0,
    n_samples: int = 800,
    burn_in: int = 500,
    seed: int = 12,
    coding: str = CENTERED_CODING,
) -> Dict[str, object]:
    """Alignment of a random network as a function of ``beta`` and ``h``.

    Mirrors the ordinal-model dynamics analysis of Finnemann et al. (2026):
    a sparse random network with equal positive interactions is simulated for
    each combination of the number of ordered categories ``h`` and the
    alignment weight ``beta``; alignment is measured by the maximum absolute
    centered mean state ``max_i |mean(v(x_i))|`` over elements. Values close
    to 1 indicate a fully aligned system; values close to 0 indicate no
    alignment.

    Returns
    -------
    dict with keys ``beta_values``, ``h_values``, ``max_abs_mean`` (array
    ``(len(beta_values), len(h_values))``), and ``mean_abs_mean``.
    """
    rng = np.random.default_rng(seed)
    betas = list(beta_values)
    hs = list(h_values)
    max_tab = np.zeros((len(betas), len(hs)))
    mean_tab = np.zeros((len(betas), len(hs)))
    for bi, b in enumerate(betas):
        for hi, h in enumerate(hs):
            # a fixed random connected structure shared across h
            struct_rng = np.random.default_rng(seed + 1000)
            om = np.zeros((n_nodes, n_nodes))
            for i in range(n_nodes):
                for j in range(i + 1, n_nodes):
                    if struct_rng.random() < edge_prob:
                        om[i, j] = om[j, i] = omega_value
            if om.sum() == 0:  # guarantee at least one edge
                om[0, 1] = om[1, 0] = omega_value
            model = OrdinalPNM(
                node_names=[f"x{i + 1}" for i in range(n_nodes)],
                n_categories=h,
                omega=om,
                beta=b,
                coding=coding,
            )
            res = sample_gibbs(
                model, n_samples=n_samples, burn_in=burn_in, seed=int(rng.integers(1 << 30))
            )
            centered = rescale_states(model, res.samples)
            m = centered.mean(axis=0)
            max_tab[bi, hi] = float(np.max(np.abs(m)))
            mean_tab[bi, hi] = float(np.mean(np.abs(m)))
    return {
        "beta_values": betas,
        "h_values": hs,
        "max_abs_mean": max_tab,
        "mean_abs_mean": mean_tab,
        "n_nodes": n_nodes,
        "edge_prob": edge_prob,
        "omega_value": omega_value,
        "coding": coding,
    }


def context_response(
    model: OrdinalPNM,
    node,
    field_strengths: Sequence[float],
    n_samples: int = 600,
    burn_in: int = 400,
    seed: int = 7,
    direction: str = "linear",
    field_shape: Optional[Callable[[float], np.ndarray]] = None,
) -> Dict[str, object]:
    """Mean-state response of a network to an external field on one element.

    An external field is modeled exactly as in the source formulation: the
    thresholds ``alpha_ic`` of the target element are shifted, changing the
    relative propensity of its categories while leaving all interactions
    untouched. For each value in ``field_strengths`` the equilibrium is
    re-simulated and mean centered states are recorded.

    ``field_shape`` optionally maps a scalar strength to a length-``h``
    threshold shift; by default a *linear* field is used, i.e. the shift is
    ``strength * linspace(-1, 1, h)`` for the centered coding, which raises
    high categories and lowers low ones symmetrically.

    Returns a dict with ``field_strengths``, ``mean_states`` (centered mean
    per element per strength), and ``target_index``.
    """
    i = model.node_index(node) if isinstance(node, str) else int(node)
    strengths = list(field_strengths)
    h = model.h[i]
    if field_shape is None:

        def field_shape(g: float) -> np.ndarray:
            return g * np.linspace(-1.0, 1.0, h)

    means = np.zeros((len(strengths), model.n_nodes))
    for k, g in enumerate(strengths):
        shifted = model.with_fields(i, field_shape(g))
        res = sample_gibbs(
            shifted, n_samples=n_samples, burn_in=burn_in, seed=seed + k
        )
        means[k] = rescale_states(model, res.samples).mean(axis=0)
    return {
        "field_strengths": strengths,
        "mean_states": means,
        "target_index": i,
        "node": model.node_names[i],
    }


def context_hysteresis(
    model: OrdinalPNM,
    node,
    field_strengths: Sequence[float],
    n_samples: int = 800,
    burn_in: int = 500,
    seed: int = 21,
    field_shape: Optional[Callable[[float], np.ndarray]] = None,
) -> Dict[str, object]:
    """Upward and downward sweeps of an external field with path memory.

    The field is swept upward through ``field_strengths`` and then downward
    through the same values, *warm-starting* each simulation from the final
    configuration of the previous one. Divergence between the up- and
    down-sweeps at the same field strength is the simulation analogue of
    hysteresis/path dependence; observing it requires sufficiently strong
    interactions, and it must be interpreted as a property of the model under
    the specified parameters, not as an empirical finding.
    """
    i = model.node_index(node) if isinstance(node, str) else int(node)
    strengths = list(field_strengths)
    h = model.h[i]
    if field_shape is None:

        def field_shape(g: float) -> np.ndarray:
            return g * np.linspace(-1.0, 1.0, h)

    def run_sweep(order, tag):
        xs = None
        means = np.zeros((len(strengths), model.n_nodes))
        for k, g in enumerate(order):
            shifted = model.with_fields(i, field_shape(g))
            res = sample_gibbs(
                shifted, n_samples=n_samples, burn_in=burn_in,
                seed=seed, init=xs,
            )
            xs = res.samples[-1]
            means[k] = rescale_states(model, res.samples).mean(axis=0)
        return means

    up = run_sweep(strengths, "up")
    down = run_sweep(strengths[::-1], "down")
    return {
        "field_strengths": strengths,
        "up_means": up,
        "down_means": down[::-1],
        "target_index": i,
        "node": model.node_names[i],
    }


# ------------------------------------------------------------------ synthetic nets
def random_model(
    n_nodes: int = 6,
    n_categories: int = 5,
    edge_prob: float = 0.4,
    omega_scale: float = 0.25,
    threshold_scale: float = 0.5,
    node_names: Optional[Sequence[str]] = None,
    seed=None,
    coding: str = "raw",
) -> OrdinalPNM:
    """Generate a random sparse Ordinal PNM (for simulations and testing).

    Edge weights are drawn from a normal distribution scaled by
    ``omega_scale``; thresholds are drawn i.i.d. from a normal distribution
    scaled by ``threshold_scale`` and then centered to mean zero per element.
    """
    rng = np.random.default_rng(seed)
    om = np.zeros((n_nodes, n_nodes))
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if rng.random() < edge_prob:
                om[i, j] = om[j, i] = rng.normal(0.0, omega_scale)
    thresholds = [
        rng.normal(0.0, threshold_scale, size=n_categories) for _ in range(n_nodes)
    ]
    if node_names is None:
        node_names = [f"V{i + 1}" for i in range(n_nodes)]
    model = OrdinalPNM(
        node_names=node_names,
        n_categories=n_categories,
        omega=om,
        thresholds=[a - a.mean() for a in thresholds],
        beta=1.0,
        J=1.0,
        coding=coding,
    )
    return model


def simulate_data(
    model: OrdinalPNM,
    n_obs: int = 1000,
    burn_in: int = 500,
    thin: int = 5,
    seed=None,
) -> np.ndarray:
    """Simulate an (n_obs, N) ordinal data matrix from the model's equilibrium.

    Samples are drawn with :func:`sample_gibbs` and thinned so that stored
    observations are separated by ``thin`` full update sweeps, reducing
    autocorrelation between rows of the returned data set.
    """
    res = sample_gibbs(
        model, n_samples=n_obs, burn_in=burn_in, thin=thin, seed=seed
    )
    return res.samples
