"""Exact joint-distribution computations for the Ordinal PNM.

The Ordinal PNM assigns probability

    P(X = x) = exp(-beta * H(x)) / Z ,   Z = sum_{x in Omega} exp(-beta * H(x))

to every configuration ``x`` of the network. The number of configurations
grows like ``prod_i h_i`` (e.g., ``h^N`` when all elements share ``h``
categories), so exact enumeration is feasible only for small networks; this
module enforces a configurable limit (:func:`exact_distribution`) and raises
:class:`~ordinal_pnm.exceptions.ComputationLimitError` beyond it.

Everything in this module is computed directly from
:meth:`~ordinal_pnm.models.OrdinalPNM.energy`, so it serves as an
independent reference implementation against which the samplers in
:mod:`~ordinal_pnm.simulation` and the estimators in
:mod:`~ordinal_pnm.estimation` are validated.
"""
from __future__ import annotations

from itertools import product
from typing import Dict, List, Optional, Tuple

import numpy as np

from .exceptions import ComputationLimitError
from .models import OrdinalPNM

__all__ = [
    "configuration_count",
    "iter_configurations",
    "configuration_index",
    "index_to_configuration",
    "exact_log_partition",
    "exact_distribution",
    "exact_marginals",
    "exact_pairwise_expectations",
    "gpcm_view",
]

DEFAULT_LIMIT = 2 ** 22  # ~4.2M configurations


def configuration_count(model: OrdinalPNM) -> int:
    """Number of configurations in ``Omega``: ``prod_i h_i``."""
    out = 1
    for h in model.h:
        out *= h
    return out


def iter_configurations(model: OrdinalPNM):
    """Iterate over all configurations in lexicographic (mixed-radix) order."""
    for combo in product(*[range(1, h + 1) for h in model.h]):
        yield np.asarray(combo, dtype=int)


def configuration_index(model: OrdinalPNM, x) -> int:
    """Mixed-radix index of a configuration (0-based, lexicographic order)."""
    xs = model.check_state(x)
    idx = 0
    for i, c in enumerate(xs):
        idx = idx * model.h[i] + (int(c) - 1)
    return idx


def index_to_configuration(model: OrdinalPNM, idx: int) -> np.ndarray:
    """Configuration at mixed-radix position ``idx``."""
    out = np.empty(model.n_nodes, dtype=int)
    for i in range(model.n_nodes - 1, -1, -1):
        out[i] = idx % model.h[i] + 1
        idx //= model.h[i]
    return out


def exact_log_partition(
    model: OrdinalPNM, limit: int = DEFAULT_LIMIT
) -> float:
    """log ``Z`` computed by exact enumeration.

    Parameters
    ----------
    model : OrdinalPNM
    limit : int, optional
        Maximum number of configurations allowed before raising
        :class:`ComputationLimitError`.
    """
    n_conf = configuration_count(model)
    if n_conf > limit:
        raise ComputationLimitError(
            f"Exact computation would enumerate {n_conf} configurations "
            f"(limit {limit}). Reduce the network, or use simulation-based "
            "methods instead."
        )
    beta = model.beta
    # accumulate in the log domain via chunks of log-sum-exp
    max_log = -np.inf
    log_terms = []
    for x in iter_configurations(model):
        log_term = -beta * model.energy(x)
        log_terms.append(log_term)
        if log_term > max_log:
            max_log = log_term
    terms = np.exp(np.asarray(log_terms) - max_log)
    return float(max_log + np.log(terms.sum()))


def exact_distribution(
    model: OrdinalPNM, limit: int = DEFAULT_LIMIT, log: bool = False
) -> np.ndarray:
    """Exact probabilities of all configurations, in lexicographic order.

    Returns
    -------
    numpy.ndarray of shape ``(prod_i h_i,)``
        ``P(X = x)`` for every configuration (or log-probabilities when
        ``log=True``).
    """
    n_conf = configuration_count(model)
    if n_conf > limit:
        raise ComputationLimitError(
            f"Exact computation would enumerate {n_conf} configurations "
            f"(limit {limit}). Reduce the network, or use simulation-based "
            "methods instead."
        )
    beta = model.beta
    log_terms = np.empty(n_conf)
    for k, x in enumerate(iter_configurations(model)):
        log_terms[k] = -beta * model.energy(x)
    m = log_terms.max()
    probs = np.exp(log_terms - m)
    probs /= probs.sum()
    if log:
        return np.log(probs)
    return probs


def exact_marginals(
    model: OrdinalPNM, limit: int = DEFAULT_LIMIT
) -> List[np.ndarray]:
    """Exact marginal category probabilities ``P(X_i = c)`` per element."""
    probs = exact_distribution(model, limit=limit)
    out = [np.zeros(h) for h in model.h]
    for k, x in enumerate(iter_configurations(model)):
        for i, c in enumerate(x):
            out[i][int(c) - 1] += probs[k]
    return out


def exact_pairwise_expectations(
    model: OrdinalPNM, limit: int = DEFAULT_LIMIT
) -> np.ndarray:
    """Exact ``E[v(X_i) v(X_j)]`` for all pairs (an (N, N) matrix)."""
    probs = exact_distribution(model, limit=limit)
    n = model.n_nodes
    out = np.zeros((n, n))
    values = model.values
    for k, x in enumerate(iter_configurations(model)):
        v = [values[i][int(c) - 1] for i, c in enumerate(x)]
        for i in range(n):
            for j in range(n):
                out[i, j] += probs[k] * v[i] * v[j]
    return out


def gpcm_view(model: OrdinalPNM, i) -> Dict:
    """Express the conditional of element ``i`` in generalized-partial-credit form.

    The Glauber conditional of the Ordinal PNM is proportional to

        exp(a * v_i(c) * theta + b_c)

    with network/person score ``theta = s_i = sum_j omega_ij v(x_j)``, slope
    ``a = beta * J``, and category intercepts ``b_c = beta * alpha_ic``
    (Muraki, 1992; Marsman et al., 2025). The intercepts are additive; they are
    not multiplied by the slope. This helper returns those pieces so
    researchers can verify the conditional logit against the package's exact
    conditional probabilities.

    Returns
    -------
    dict with keys ``slope`` (float), ``score`` (callable x_{-i} -> s_i),
    ``intercepts`` (array of length h_i), and ``categories``.
    """
    if isinstance(i, str):
        i = model.node_index(i)
    return {
        "node": model.node_names[i],
        "categories": list(range(1, model.h[i] + 1)),
        "slope": float(model.beta * model.J),
        "intercepts": (model.beta * model.alpha[i]).copy(),
        "score": lambda x, i=i: model.network_score(i, x),
        "numeric_values": model.values[i].copy(),
    }
