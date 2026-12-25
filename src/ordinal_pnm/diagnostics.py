"""Diagnostics for Ordinal PNM estimation and simulation.

Provides:

* convergence statistics for MCMC chains (:func:`split_rhat`,
  :func:`effective_sample_size`);
* distribution-comparison tools (:func:`tv_distance`) used to validate
  samplers against exact enumeration;
* :func:`bootstrap_edge_stability` — the proportion of bootstrap refits in
  which an edge is selected and keeps its sign;
* :func:`heldout_logscore` — mean held-out conditional log-likelihood
  (pseudo-likelihood out-of-sample score);
* :func:`compare_fits` — pseudo-likelihood information criteria
  (AIC/BIC-style) for comparing candidate Ordinal PNMs on the same data.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "split_rhat",
    "effective_sample_size",
    "tv_distance",
    "bootstrap_edge_stability",
    "heldout_logscore",
    "compare_fits",
    "marginal_tv",
]


def split_rhat(chains: np.ndarray) -> float:
    """Split-R-hat of Gelman et al. for one scalar parameter.

    Parameters
    ----------
    chains : (m, n) array
        ``m`` chains of length ``n`` (a single chain is split in half).
    """
    x = np.asarray(chains, dtype=float)
    if x.ndim == 1:
        half = x.shape[0] // 2
        x = np.vstack([x[:half], x[half : 2 * half]])
    m, n = x.shape
    if n < 4 or m < 2 or not np.all(np.isfinite(x)):
        return float("nan")
    means = x.mean(axis=1)
    B = n * np.var(means, ddof=1)
    W = np.mean(np.var(x, axis=1, ddof=1))
    if W <= 0:
        return 1.0 if B <= 0 else float("inf")
    var_hat = (n - 1) / n * W + B / n
    return float(np.sqrt(var_hat / W))


def effective_sample_size(chains: np.ndarray) -> float:
    """Effective sample size using an FFT autocovariance estimator.

    Uses the multi-chain estimator with Geyer's initial-positive sequence.
    Autocovariances are computed by FFT in O(n log n), avoiding the quadratic
    runtime of direct lag-by-lag dot products for long chains. Non-finite chain
    values are rejected explicitly rather than allowing NaNs to create an
    unbounded diagnostic loop.
    """
    x = np.asarray(chains, dtype=float)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2:
        raise ValueError("effective_sample_size expects a 1D or 2D array.")
    m, n = x.shape
    if n == 0 or m == 0:
        return float("nan")
    if not np.all(np.isfinite(x)):
        return float("nan")
    if n < 8:
        return float(m * n)

    means = x.mean(axis=1)
    B_over_n = float(np.var(means, ddof=1)) if m > 1 else 0.0
    W = float(np.mean(np.var(x, axis=1, ddof=1)))
    if not np.isfinite(W) or not np.isfinite(B_over_n):
        return float("nan")
    if W <= 0:
        return float(m * n)
    var_hat = (n - 1) / n * W + B_over_n
    if not np.isfinite(var_hat) or var_hat <= 0:
        return float("nan")

    # FFT autocovariance, normalized by n to match the direct estimator used
    # previously. Padding to >= 2n avoids circular wrap-around.
    z = x - means[:, None]
    nfft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(z, n=nfft, axis=1)
    acov = np.fft.irfft(spec * np.conjugate(spec), n=nfft, axis=1)[:, :n] / n
    acov_mean = acov.mean(axis=0)
    rho = 1.0 - (W - acov_mean) / var_hat

    tau = 1.0
    t = 1
    while t + 1 < n:
        pair_sum = float(rho[t] + rho[t + 1])
        if not np.isfinite(pair_sum) or pair_sum < 0:
            break
        tau += 2.0 * pair_sum
        t += 2
    if not np.isfinite(tau) or tau <= 0:
        return float("nan")
    ess = m * n / tau
    return float(min(max(ess, 1.0), m * n))


def tv_distance(p: Sequence[float], q: Sequence[float]) -> float:
    """Total variation distance ``0.5 * sum |p - q|`` between two distributions."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    if p.shape != q.shape:
        raise ValueError("tv_distance: distributions must have equal length.")
    return float(0.5 * np.sum(np.abs(p - q)))


def marginal_tv(
    model_exact_probs: np.ndarray, samples: np.ndarray, model
) -> float:
    """TV distance between exact and empirical marginal distributions (max over nodes)."""
    from .probabilities import exact_marginals, iter_configurations

    probs = np.asarray(model_exact_probs)
    exact_marg = [np.zeros(h) for h in model.h]
    for k, x in enumerate(iter_configurations(model)):
        for i, c in enumerate(x):
            exact_marg[i][int(c) - 1] += probs[k]
    emp = []
    n = samples.shape[0]
    for i, h in enumerate(model.h):
        counts = np.bincount(samples[:, i], minlength=h + 1)[1:]
        emp.append(counts / n)
    return float(max(tv_distance(a, b) for a, b in zip(exact_marg, emp)))


def bootstrap_edge_stability(
    data,
    fitter,
    n_boot: int = 100,
    seed=None,
    **fitter_kwargs,
) -> Dict[Tuple[str, str], Dict[str, float]]:
    """Edge-selection and sign stability across bootstrap refits.

    Rows of ``data`` are resampled with replacement ``n_boot`` times; the
    ``fitter`` (e.g., ``ordinal_pnm.fit_mple`` with a lasso penalty) is run
    on each bootstrap sample. For every candidate pair the function reports
    the proportion of refits in which the edge is selected (``selection``)
    and the proportion of refits in which the selected edge keeps its
    majority sign (``sign_stability``).
    """
    rng = np.random.default_rng(seed)
    X = data.to_numpy() if hasattr(data, "to_numpy") else np.asarray(data)
    n = X.shape[0]
    node_names = None
    if hasattr(data, "columns"):
        node_names = [str(c) for c in data.columns]
    selections: Dict[Tuple[str, str], List[float]] = {}
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot = X[idx]
        try:
            fit = fitter(boot, node_names=node_names, **fitter_kwargs)
        except Exception:
            continue
        om = fit.model.omega
        names = fit.model.node_names
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                w = om[i, j]
                key = (names[i], names[j])
                selections.setdefault(key, []).append(w)
    out = {}
    for key, vals in selections.items():
        vals = np.asarray(vals)
        selected = np.abs(vals) > 1e-8
        selection_rate = float(selected.mean())
        if selected.sum() > 0:
            pos = float((vals[selected] > 0).mean())
            sign_stab = max(pos, 1 - pos)
        else:
            sign_stab = float("nan")
        out[key] = {"selection": selection_rate, "sign_stability": sign_stab}
    return out


def heldout_logscore(
    data,
    model,
    test_fraction: float = 0.3,
    seed=None,
) -> float:
    """Mean held-out conditional log-likelihood per (observation, element).

    Splits the rows of ``data`` into training and test parts, and evaluates
    the average log Glauber conditional ``log P(x_i = c | x_{-i})`` of the
    fitted ``model`` on the test rows only. Higher is better; useful for
    comparing candidate models with the same node set.
    """
    rng = np.random.default_rng(seed)
    X = data.to_numpy() if hasattr(data, "to_numpy") else np.asarray(data)
    n = X.shape[0]
    idx = rng.permutation(n)
    n_test = max(1, int(round(test_fraction * n)))
    test = X[idx[:n_test]]
    total = 0.0
    count = 0
    for row in test:
        for i in range(model.n_nodes):
            p = model.conditional_probs(i, row)
            total += float(np.log(max(p[int(row[i]) - 1], 1e-300)))
            count += 1
    return total / count


def compare_fits(data, *fits, names: Optional[Sequence[str]] = None) -> "List[Dict]":
    """Pseudo-likelihood information criteria for candidate fits.

    For each fit (an :class:`~ordinal_pnm.estimation.MPLEFit`-like object with
    ``.model``), computes:

    * ``log_pl``: log pseudo-likelihood on ``data``;
    * ``k``: number of free parameters (nonzero edges + identified threshold
      differences);
    * ``AIC``: ``-2 log_pl + 2k``;
    * ``BIC``: ``-2 log_pl + k log(n_obs * n_nodes)``.

    These are *pseudo*-likelihood criteria: they compare conditionals on the
    same data and should be reported as such, not as full-likelihood
    information criteria.
    """
    from .estimation import _PseudoLikelihood

    X = data.to_numpy() if hasattr(data, "to_numpy") else np.asarray(data)
    rows = []
    for f_idx, fit in enumerate(fits):
        model = fit.model
        # align columns to the model node order
        if hasattr(data, "columns"):
            cols = [str(c) for c in data.columns]
            order = [cols.index(nm) for nm in model.node_names]
            Xa = X[:, order]
        else:
            Xa = X
        pl = _PseudoLikelihood(Xa, model)
        from .estimation import _ParamMap

        pmap = _ParamMap(model)
        theta = pmap.theta_from_model(model)
        log_pl = pl.loglik(theta)
        n_nonzero = sum(1 for e in model.edges)
        k = n_nonzero + sum(h - 1 for h in model.h)
        n_units = Xa.shape[0] * model.n_nodes
        aic = -2 * log_pl + 2 * k
        bic = -2 * log_pl + k * np.log(n_units)
        label = names[f_idx] if names else f"fit{f_idx + 1}"
        rows.append(
            {
                "model": label,
                "log_pl": float(log_pl),
                "n_edges_nonzero": int(n_nonzero),
                "k_free": int(k),
                "AIC": float(aic),
                "BIC": float(bic),
            }
        )
    return rows
