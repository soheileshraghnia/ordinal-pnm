"""Estimation of the Ordinal PNM from ordinal data.

Three estimators are provided, all targeting the *same* model defined in
:mod:`ordinal_pnm.models`:

1. :func:`fit_mple` — penalized maximum pseudo-likelihood estimation. The
   pseudo-likelihood (Besag, 1975) is the product over observations and
   elements of the exact Glauber conditionals
   ``P(x_i = c | x_{-i})``. It is the standard tractable objective for
   Markov random fields of this size and is the frequentist workhorse of
   network psychometrics (e.g., IsingFit and mgm for other PNM families).
   Ridge (L2) and lasso (L1) penalties on the interaction weights are
   supported; after lasso selection a refit without penalty can be requested.
   Standard errors come from the inverse observed information of the
   pseudo-likelihood (analytic Hessian, verified against numerical
   differentiation in the test-suite).

2. :func:`fit_exact_mle` — exact maximum likelihood through the full joint
   distribution (feasible only for small networks, because the partition
   function requires enumerating ``prod_i h_i`` configurations). Serves as a
   reference standard and for validating the pseudo-likelihood estimator.

3. :func:`fit_bayes` — Bayesian estimation of the pseudo-posterior
   ``p(theta | data) proportional pseudo-likelihood * prior`` with
   Cauchy(0, scale) priors on interaction weights and normal priors on the
   identified threshold differences, following the Bayesian analysis of the
   ordinal Markov random field by Marsman, van den Bergh, and Haslbeck
   (2025), whose ``bgms`` package for R pursues the same modeling goal.
   Sampling is component-wise adaptive random-walk Metropolis with caching,
   multiple chains, split-R-hat and effective sample sizes.

Identification
--------------
All estimators fix ``beta = J = 1`` (the scale confounding of the Boltzmann
parameterization is resolved by absorbing scale into the parameters) and use
the canonical mean-zero threshold constraint ``sum_c alpha_ic = 0`` per
element, under which only within-element threshold differences are free.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .exceptions import EstimationError
from .models import OrdinalPNM
from .probabilities import exact_distribution, iter_configurations

__all__ = ["fit_mple", "fit_exact_mle", "fit_bayes", "MPLEFit", "ExactMLEFit", "BayesFit"]


# --------------------------------------------------------------------------
# parameterization: free vector <-> model
# --------------------------------------------------------------------------
class _ParamMap:
    """Mapping between a model and the free parameter vector.

    Layout: [free edge weights (upper triangle, in edge_mask), then per-node
    raw thresholds (h_i - 1 values; the canonical map sets the last category
    raw value to zero and subtracts the mean, giving sum-to-zero alpha)].
    """

    def __init__(self, template: OrdinalPNM):
        self.template = template
        n = template.n_nodes
        self.n = n
        self.edge_pairs: List[Tuple[int, int]] = []
        for i in range(n):
            for j in range(i + 1, n):
                if template.edge_mask[i, j]:
                    self.edge_pairs.append((i, j))
        self.n_edges = len(self.edge_pairs)
        self.n_thr = sum(h - 1 for h in template.h)
        self.dim = self.n_edges + self.n_thr
        self.edge_slice = slice(0, self.n_edges)
        self.thr_slice = slice(self.n_edges, self.dim)

    # canonical alpha from raw: full = [r, 0]; alpha = full - mean(full)
    @staticmethod
    def raw_to_alpha(raw: np.ndarray, h: int) -> np.ndarray:
        full = np.concatenate([raw, [0.0]])
        return full - full.mean()

    @staticmethod
    def alpha_to_raw(alpha: np.ndarray, h: int) -> np.ndarray:
        """Raw vector whose canonical image has the same identified differences."""
        canon = alpha - alpha.mean()
        # invert: alpha_c = r_c - mean([r,0]) for c<h, alpha_h = -mean([r,0])
        # choose r_h_raw = 0 convention -> r_c = canon_c - canon_h ... check:
        # with r_c = canon_c - canon_h, full = canon - canon_h (last 0-... ) hmm
        # simpler: r_c = alpha_c - alpha_h works:
        r = canon[:-1] - canon[-1]
        return r

    def model_from_theta(self, theta: np.ndarray) -> OrdinalPNM:
        m = self.template.copy()
        om = np.zeros((self.n, self.n))
        for k, (i, j) in enumerate(self.edge_pairs):
            om[i, j] = om[j, i] = theta[k]
        m._omega = om
        pos = self.n_edges
        for i, h in enumerate(self.template.h):
            raw = theta[pos : pos + h - 1]
            pos += h - 1
            m._alpha[i] = self.raw_to_alpha(raw, h)
        return m

    def theta_from_model(self, model: OrdinalPNM) -> np.ndarray:
        theta = np.zeros(self.dim)
        for k, (i, j) in enumerate(self.edge_pairs):
            theta[k] = model.omega[i, j]
        pos = self.n_edges
        for i, h in enumerate(self.template.h):
            theta[pos : pos + h - 1] = self.alpha_to_raw(model.alpha[i], h)
            pos += h - 1
        return theta

    @property
    def param_names(self) -> List[str]:
        names = []
        for i, j in self.edge_pairs:
            names.append(f"omega[{self.template.node_names[i]},{self.template.node_names[j]}]")
        for i, h in enumerate(self.template.h):
            for c in range(h - 1):
                names.append(f"alpha_raw[{self.template.node_names[i]},{c + 1}]")
        return names


def _prepare_data(data, template: OrdinalPNM) -> Tuple[np.ndarray, np.ndarray]:
    """Validate and convert input data to (X codes, V numeric values) matrices."""
    if hasattr(data, "to_numpy"):  # pandas DataFrame
        try:
            cols = [str(c) for c in data.columns]
            order = [cols.index(str(n)) for n in template.node_names]
            X = data.to_numpy()[:, order]
        except Exception as e:  # pragma: no cover
            raise EstimationError(
                f"Data columns do not match model nodes: {e}"
            ) from None
    else:
        X = np.asarray(data)
    if X.ndim != 2 or X.shape[1] != template.n_nodes:
        raise EstimationError(
            f"Data must be 2-dimensional with {template.n_nodes} columns."
        )
    X = np.asarray(X, dtype=float)
    if not np.all(np.isfinite(X)) or np.any(X != np.floor(X)):
        raise EstimationError("Ordinal data must be finite integer category codes.")
    X = X.astype(int)
    for i, h in enumerate(template.h):
        if np.any(X[:, i] < 1) or np.any(X[:, i] > h):
            raise EstimationError(
                f"Data for element {template.node_names[i]!r} contain codes outside "
                f"1..{h}."
            )
    V = np.empty_like(X, dtype=float)
    values = template.values
    for i in range(template.n_nodes):
        V[:, i] = values[i][X[:, i] - 1]
    return X, V


# --------------------------------------------------------------------------
# pseudo-likelihood machinery (vectorized, with analytic derivatives)
# --------------------------------------------------------------------------
class _PseudoLikelihood:
    """Pseudo-likelihood of the Ordinal PNM with analytic gradient/Hessian."""

    def __init__(self, data, template: OrdinalPNM):
        self.template = template
        self.X, self.V = _prepare_data(data, template)
        self.n_obs = self.X.shape[0]
        self.N = template.n_nodes
        self.h = template.h
        self.pmap = _ParamMap(template)
        # neighbor structure restricted to estimated edges
        self.nbrs: List[List[int]] = [[] for _ in range(self.N)]
        for i, j in self.pmap.edge_pairs:
            self.nbrs[i].append(j)
            self.nbrs[j].append(i)

    # ---------------------------------------------------------------- values
    def _conditional_terms(self, i: int, omega_row: np.ndarray, alpha_i: np.ndarray):
        """Per-observation (u, p, mu, sigma2) for node i's conditional.

        u: (n, h_i) linear predictor; p: softmax; mu: E[v_i(c)];
        sigma2: Var[v_i(c)].
        """
        v_i = self.template.values[i]
        s = self.V @ omega_row  # (n,)
        u = np.outer(s, v_i) + alpha_i[None, :]
        u = u - u.max(axis=1, keepdims=True)
        ex = np.exp(u)
        p = ex / ex.sum(axis=1, keepdims=True)
        mu = p @ v_i
        m2 = p @ (v_i ** 2)
        sigma2 = m2 - mu ** 2
        return s, p, mu, sigma2

    def loglik(self, theta: np.ndarray) -> float:
        om = np.zeros((self.N, self.N))
        for k, (i, j) in enumerate(self.pmap.edge_pairs):
            om[i, j] = om[j, i] = theta[k]
        pos = self.pmap.n_edges
        total = 0.0
        for i in range(self.N):
            h = self.h[i]
            raw = theta[pos : pos + h - 1]
            pos += h - 1
            alpha_i = _ParamMap.raw_to_alpha(raw, h)
            v_i = self.template.values[i]
            s = self.V @ om[i]
            u = np.outer(s, v_i) + alpha_i[None, :]
            # stable log-softmax: log p = u_c - logsumexp(u)
            m = u.max(axis=1, keepdims=True)
            lse = m[:, 0] + np.log(np.exp(u - m).sum(axis=1))
            logp_row = u[np.arange(self.n_obs), self.X[:, i] - 1] - lse
            total += float(np.sum(logp_row))
        return total

    def loglik_grad(self, theta: np.ndarray) -> Tuple[float, np.ndarray]:
        om = np.zeros((self.N, self.N))
        for k, (i, j) in enumerate(self.pmap.edge_pairs):
            om[i, j] = om[j, i] = theta[k]
        pos = self.pmap.n_edges
        g = np.zeros(self.pmap.dim)
        total = 0.0
        g_alpha = [np.zeros(h) for h in self.h]
        edge_index = {pair: k for k, pair in enumerate(self.pmap.edge_pairs)}
        for i in range(self.N):
            h = self.h[i]
            raw = theta[pos : pos + h - 1]
            pos += h - 1
            alpha_i = _ParamMap.raw_to_alpha(raw, h)
            v_i = self.template.values[i]
            s = self.V @ om[i]
            u = np.outer(s, v_i) + alpha_i[None, :]
            m = u.max(axis=1, keepdims=True)
            lse = m[:, 0] + np.log(np.exp(u - m).sum(axis=1))
            total += float(np.sum(u[np.arange(self.n_obs), self.X[:, i] - 1] - lse))
            _, p, mu, _ = self._conditional_terms(i, om[i], alpha_i)
            xi = self.X[:, i]
            # threshold gradient: counts - expected counts
            counts = np.bincount(xi - 1, minlength=h).astype(float)
            g_alpha[i] = counts - p.sum(axis=0)
            # edge gradient contributions (node i's conditional); the pair
            # (i, j) also receives the contribution from node j's conditional,
            # and the two contributions are added in full (they differ)
            for j in self.nbrs[i]:
                contrib = self.V[:, j] * (self.V[:, i] - mu)
                k = edge_index[(i, j) if i < j else (j, i)]
                g[k] += float(np.sum(contrib))
        # thresholds raw gradient: chain rule through the mean-zero map
        pos = self.pmap.n_edges
        for i in range(self.N):
            h = self.h[i]
            ga = g_alpha[i]
            raw_g = ga[:-1] - ga.mean()
            g[pos : pos + h - 1] = raw_g
            pos += h - 1
        return total, g

    def loglik_grad_hess(self, theta: np.ndarray):
        """Log pseudo-likelihood, gradient, and analytic Hessian (free params).

        The Hessian is assembled in the layout ``[free edges, full alphas]``
        and the threshold blocks are chain-ruled through the mean-zero map
        ``alpha = A r`` (with ``A[k, c] = delta_ck - 1/h``) down to the
        ``h_i - 1`` raw threshold parameters.
        """
        ell, g = self.loglik_grad(theta)
        pmap = self.pmap
        dim = pmap.dim
        om = np.zeros((self.N, self.N))
        for k, (i, j) in enumerate(pmap.edge_pairs):
            om[i, j] = om[j, i] = theta[k]
        pos = pmap.n_edges
        stats = {}
        for i in range(self.N):
            h = self.h[i]
            raw = theta[pos : pos + h - 1]
            pos += h - 1
            alpha_i = _ParamMap.raw_to_alpha(raw, h)
            _, p, mu, sigma2 = self._conditional_terms(i, om[i], alpha_i)
            stats[i] = (p, mu, sigma2)

        n_alpha_full = sum(self.h)
        Hfull = np.zeros((pmap.n_edges + n_alpha_full, pmap.n_edges + n_alpha_full))
        alpha_offsets = np.cumsum([0] + list(self.h))
        edge_index = {pair: k for k, pair in enumerate(pmap.edge_pairs)}

        for i in range(self.N):
            p, mu, sigma2 = stats[i]
            v_i = self.template.values[i]
            nbrs = self.nbrs[i]
            for j1 in nbrs:
                k1 = edge_index[(i, j1) if i < j1 else (j1, i)]
                vj1 = self.V[:, j1]
                for j2 in nbrs:
                    k2 = edge_index[(i, j2) if i < j2 else (j2, i)]
                    vj2 = self.V[:, j2]
                    Hfull[k1, k2] += -float(np.sum(vj1 * vj2 * sigma2))
                # edge x alpha of node i: -v_j * p_c * (v(c) - mu)
                pv = p * (v_i[None, :] - mu[:, None])  # (n, h_i)
                for c in range(self.h[i]):
                    Hfull[k1, pmap.n_edges + alpha_offsets[i] + c] += -float(
                        np.sum(vj1 * pv[:, c])
                    )
            # alpha x alpha of node i: sum_n (p_n p_n^T - diag(p_n))
            S = np.einsum("nc,nd->cd", p, p)
            block = S - np.diag(p.sum(axis=0))
            o = alpha_offsets[i]
            Hfull[
                pmap.n_edges + o : pmap.n_edges + o + self.h[i],
                pmap.n_edges + o : pmap.n_edges + o + self.h[i],
            ] = block

        # chain rule to raw thresholds
        Hfree = np.zeros((dim, dim))
        Hfree[: pmap.n_edges, : pmap.n_edges] = Hfull[: pmap.n_edges, : pmap.n_edges]
        pos = pmap.n_edges
        for i in range(self.N):
            h = self.h[i]
            o = alpha_offsets[i]
            A = np.zeros((h, h - 1))
            for k in range(h - 1):
                A[k, k] = 1.0
            A -= 1.0 / h
            Haa = Hfull[
                pmap.n_edges + o : pmap.n_edges + o + h,
                pmap.n_edges + o : pmap.n_edges + o + h,
            ]
            Hfree[pos : pos + h - 1, pos : pos + h - 1] = A.T @ Haa @ A
            Hea_node = Hfull[
                : pmap.n_edges, pmap.n_edges + o : pmap.n_edges + o + h
            ]
            Hfree[: pmap.n_edges, pos : pos + h - 1] = Hea_node @ A
            Hfree[pos : pos + h - 1, : pmap.n_edges] = (Hea_node @ A).T
            pos += h - 1
        return ell, g, Hfree


# --------------------------------------------------------------------------
# fit results
# --------------------------------------------------------------------------
def _edge_table(model: OrdinalPNM, se_omega: Optional[np.ndarray] = None,
                ci: Optional[np.ndarray] = None, extra: Optional[Dict] = None):
    """Build a tidy edge table (list of dicts)."""
    import pandas as pd

    rows = []
    idx = {(i, j): k for k, (i, j) in enumerate(
        [(i, j) for i in range(model.n_nodes) for j in range(i + 1, model.n_nodes)
         if model.edge_mask[i, j]])}
    for i in range(model.n_nodes):
        for j in range(i + 1, model.n_nodes):
            if not model.edge_mask[i, j]:
                continue
            w = model.omega[i, j]
            row = {
                "node_i": model.node_names[i],
                "node_j": model.node_names[j],
                "omega": float(w),
            }
            if se_omega is not None:
                se = float(se_omega[idx[(i, j)]])
                row["se"] = se
                row["z"] = w / se if se > 0 else np.nan
            if ci is not None:
                row["ci_lower"] = float(ci[idx[(i, j)], 0])
                row["ci_upper"] = float(ci[idx[(i, j)], 1])
            if extra:
                for k, v in extra.items():
                    row[k] = v.get((i, j), v.get("default", np.nan))
            rows.append(row)
    return pd.DataFrame(rows)


@dataclass
class MPLEFit:
    """Result of penalized maximum pseudo-likelihood estimation."""

    model: OrdinalPNM
    method: str
    penalty: Optional[str]
    lambda_: Optional[float]
    log_pseudo_likelihood: float
    n_obs: int
    n_iter: int
    converged: bool
    se_omega: Optional[np.ndarray] = None
    se_alpha: Optional[List[np.ndarray]] = None
    message: str = ""

    def edge_table(self):
        return _edge_table(self.model, self.se_omega)

    def threshold_table(self):
        import pandas as pd

        rows = []
        for i, name in enumerate(self.model.node_names):
            for c in range(self.model.h[i]):
                row = {
                    "node": name,
                    "category": c + 1,
                    "alpha": float(self.model.alpha[i][c]),
                }
                if self.se_alpha is not None:
                    row["se"] = float(self.se_alpha[i][c])
                rows.append(row)
        return pd.DataFrame(rows)

    def summary(self) -> str:
        lines = [
            f"Ordinal PNM fit ({self.method}, penalty={self.penalty}, "
            f"lambda={self.lambda_})",
            f"n_obs = {self.n_obs}, nodes = {self.model.n_nodes}, "
            f"h = {list(self.model.h)}",
            f"log pseudo-likelihood = {self.log_pseudo_likelihood:.3f}, "
            f"iterations = {self.n_iter}, converged = {self.converged}",
            f"nonzero edges = {sum(1 for e in self.model.edges)}",
        ]
        return "\n".join(lines)


@dataclass
class ExactMLEFit(MPLEFit):
    """Result of exact maximum-likelihood estimation (small networks)."""

    log_likelihood: float = float("nan")

    def summary(self) -> str:
        base = super().summary().replace("Ordinal PNM fit", "Ordinal PNM exact MLE fit")
        return base + f"\nlog likelihood = {self.log_likelihood:.3f}"


@dataclass
class BayesFit:
    """Result of Bayesian pseudo-posterior estimation."""

    model: OrdinalPNM  # posterior-mean model
    chains: np.ndarray  # (n_chains, n_draws, dim)
    param_names: List[str]
    pmap: _ParamMap
    rhat: Dict[str, float]
    ess: Dict[str, float]
    acceptance: float
    log_pseudo_likelihood: float
    prior_settings: Dict[str, float]
    n_obs: int

    def posterior_summary(self):
        import pandas as pd

        flat = self.chains.reshape(-1, self.chains.shape[-1])
        q = np.quantile(flat, [0.025, 0.25, 0.5, 0.75, 0.975], axis=0)
        rows = []
        for k, name in enumerate(self.param_names):
            rows.append(
                {
                    "param": name,
                    "mean": float(flat[:, k].mean()),
                    "sd": float(flat[:, k].std(ddof=1)),
                    "q2.5": float(q[0, k]),
                    "q25": float(q[1, k]),
                    "q50": float(q[2, k]),
                    "q75": float(q[3, k]),
                    "q97.5": float(q[4, k]),
                    "rhat": self.rhat.get(name, float("nan")),
                    "ess": self.ess.get(name, float("nan")),
                }
            )
        return pd.DataFrame(rows)

    def edge_table(self):
        """Edge table based on posterior means and 95% credible intervals."""
        flat = self.chains.reshape(-1, self.chains.shape[-1])
        n_edges = self.pmap.n_edges
        means = flat[:, :n_edges].mean(axis=0)
        cis = np.quantile(flat[:, :n_edges], [0.025, 0.975], axis=0).T
        # build a model with posterior-mean edges, canonical thresholds from mean raw
        theta_mean = flat.mean(axis=0)
        model_mean = self.pmap.model_from_theta(theta_mean)
        return _edge_table(model_mean, se_omega=flat[:, :n_edges].std(axis=0, ddof=1), ci=cis)

    def summary(self) -> str:
        max_rhat = max(self.rhat.values()) if self.rhat else float("nan")
        min_ess = min(self.ess.values()) if self.ess else float("nan")
        return (
            "Ordinal PNM Bayesian pseudo-posterior fit\n"
            f"n_obs = {self.n_obs}, draws per chain = {self.chains.shape[1]}, "
            f"chains = {self.chains.shape[0]}\n"
            f"acceptance rate = {self.acceptance:.3f}, "
            f"max R-hat = {max_rhat:.3f}, min ESS = {min_ess:.0f}\n"
            f"log pseudo-likelihood at posterior mean = "
            f"{self.log_pseudo_likelihood:.3f}"
        )


# --------------------------------------------------------------------------
# estimators
# --------------------------------------------------------------------------
def fit_mple(
    data,
    node_names: Optional[Sequence[str]] = None,
    n_categories=None,
    edge_mask=None,
    coding: str = "raw",
    penalty: Optional[str] = "ridge",
    lambda_: Optional[float] = 1.0,
    ebic_gamma: float = 0.5,
    refit_selected: bool = False,
    max_iter: int = 500,
    tol: float = 1e-6,
    verbose: bool = False,
) -> MPLEFit:
    """Fit an Ordinal PNM by penalized maximum pseudo-likelihood.

    Parameters
    ----------
    data : array-like or pandas.DataFrame
        (n_obs, N) integer category codes in ``1..h_i``; if a DataFrame, its
        columns must contain the node names.
    node_names : sequence of str, optional
        Element names (defaults to data columns or ``V1..VN``).
    n_categories : int or sequence, optional
        Categories per element (inferred from the data if omitted: the
        observed range is assumed to span all categories).
    edge_mask : (N, N) bool array, optional
        Symmetric mask of edges to estimate (all pairs by default).
    coding : {'raw', 'centered'}
        Numeric values used in the interaction term.
    penalty : {None, 'ridge', 'lasso'}, optional
        Penalty on interaction weights only (thresholds are never penalized).
    lambda_ : float or None
        Penalty strength. With ``penalty='lasso'`` and ``lambda_=None``, a
        decreasing lambda path is explored and the penalty minimizing the
        extended BIC (with hyper-parameter ``ebic_gamma``) on the
        pseudo-likelihood is selected, mirroring the eLasso approach used for
        the Ising model in network psychometrics.
    refit_selected : bool
        If ``penalty='lasso'`` and True, refit without penalty on the edges
        selected as nonzero (threshold-debiasing refit) to obtain standard
        errors.

    Notes
    -----
    Estimation fixes ``beta = J = 1`` (identification) and constrains
    ``sum_c alpha_ic = 0`` per element. Standard errors are the square roots
    of the diagonal of the inverse observed pseudo-information (analytic
    Hessian; validated against numerical differentiation in the tests).
    """
    from scipy.optimize import minimize

    template, _X = _make_template(data, node_names, n_categories, edge_mask, coding)
    # pass the original data so that DataFrame columns are aligned to the
    # template node order inside _PseudoLikelihood
    pl = _PseudoLikelihood(data, template)
    pmap = pl.pmap

    if pmap.dim == 0:
        raise EstimationError("No free parameters to estimate.")

    def obj_ridge(theta):
        ell, g = pl.loglik_grad(theta)
        pen = lambda_ * float(np.sum(theta[: pmap.n_edges] ** 2))
        gp = g.copy()
        gp[: pmap.n_edges] += 2 * lambda_ * theta[: pmap.n_edges]
        return -(ell - pen), -gp

    if penalty is None or penalty == "ridge":
        # trust-region Newton with the analytic Hessian: the pseudo-likelihood
        # of the ordinal model can be severely ill-conditioned (category-value
        # curvature differs by orders of magnitude across parameters), which
        # defeats quasi-Newton methods on flat directions.
        theta0 = np.zeros(pmap.dim)

        def neg_obj(th):
            ell, g = pl.loglik_grad(th)
            return -ell, -g

        def neg_hess(th):
            _, _, H = pl.loglik_grad_hess(th)
            if penalty == "ridge":
                H = H - 2 * lambda_ * np.eye(pmap.n_edges, pmap.dim)[: pmap.n_edges] * 0
            return -H

        if penalty == "ridge":

            def neg_obj(th):
                ell, g = pl.loglik_grad(th)
                pen = lambda_ * float(np.sum(th[: pmap.n_edges] ** 2))
                gp = g.copy()
                gp[: pmap.n_edges] += 2 * lambda_ * th[: pmap.n_edges]
                return -(ell - pen), -gp

            def neg_hess(th):
                _, _, H = pl.loglik_grad_hess(th)
                Hr = H.copy()
                Hr[: pmap.n_edges, : pmap.n_edges] -= 2 * lambda_ * np.eye(
                    pmap.n_edges
                )
                return -Hr

        res = minimize(
            neg_obj, theta0, jac=True, hess=neg_hess, method="trust-constr",
            options={"maxiter": max_iter, "gtol": 1e-9, "xtol": 1e-11},
        )
        theta_hat = res.x
        n_iter = int(getattr(res, "niter", getattr(res, "nit", 0)))
        converged = bool(res.status > 0)
        msg = res.message
        ell_final = pl.loglik(theta_hat)
    elif penalty == "lasso":
        if lambda_ is None:
            # lambda path with EBIC selection (cf. the eLasso approach used for
            # the Ising model): a warm-started accelerated proximal-gradient solver along a decreasing path,
            # selecting the penalty that minimizes the extended BIC computed on
            # the pseudo-likelihood.
            lambda_, theta_hat, n_iter, converged, ell_final, msg = _lasso_path_ebic(
                pl, pmap, max_iter, tol, ebic_gamma, verbose
            )
        else:
            theta_hat, n_iter, converged, ell_final = _proximal_lasso(
                pl, pmap, float(lambda_), max_iter=max_iter, tol=tol, verbose=verbose
            )
            msg = "proximal-gradient lasso"
        if refit_selected:
            sel = np.abs(theta_hat[: pmap.n_edges]) > 1e-10
            mask2 = template.edge_mask.copy()
            k = 0
            for i in range(template.n_nodes):
                for j in range(i + 1, template.n_nodes):
                    if template.edge_mask[i, j]:
                        if not sel[k]:
                            mask2[i, j] = mask2[j, i] = False
                        k += 1
            if mask2.sum() == 0:
                mask2 = template.edge_mask.copy()  # degenerate guard
            template2 = template.copy()
            template2._edge_mask = mask2
            pl2 = _PseudoLikelihood(data, template2)
            theta0 = np.zeros(pl2.pmap.dim)

            def neg_obj2(th):
                e, g = pl2.loglik_grad(th)
                return -e, -g

            def neg_hess2(th):
                _, _, H = pl2.loglik_grad_hess(th)
                return -H

            res = minimize(
                neg_obj2, theta0, jac=True, hess=neg_hess2, method="trust-constr",
                options={"maxiter": max_iter, "gtol": 1e-9, "xtol": 1e-11},
            )
            # map back onto the full parameter layout
            theta_full = np.zeros(pmap.dim)
            k = 0
            for i in range(template.n_nodes):
                for j in range(i + 1, template.n_nodes):
                    if template.edge_mask[i, j]:
                        theta_full[k] = res.x[pl2.pmap.edge_pairs.index((i, j))] if (
                            i, j
                        ) in pl2.pmap.edge_pairs else 0.0
                        k += 1
            theta_full[pmap.n_edges :] = res.x[pl2.pmap.n_edges :]
            msg = "proximal-gradient lasso selection + unpenalized refit on selected edges"
            # separation guard: ordinal conditionals can be quasi-separated
            # (deterministic-looking patterns), which sends unpenalized edge
            # estimates toward infinity; fall back to a mild ridge refit
            if np.max(np.abs(theta_full[: pmap.n_edges])) > 10.0:
                res = minimize(
                    lambda th: (lambda e, g: (-(e - 1.0 * float(np.sum(th[: pl2.pmap.n_edges] ** 2))), -np.concatenate([g[: pl2.pmap.n_edges] + 2.0 * th[: pl2.pmap.n_edges], g[pl2.pmap.n_edges:]])))(*pl2.loglik_grad(th)),
                    np.zeros(pl2.pmap.dim), jac=True, method="trust-constr",
                    options={"maxiter": max_iter, "gtol": 1e-9, "xtol": 1e-11},
                )
                theta_full = np.zeros(pmap.dim)
                k = 0
                for i in range(template.n_nodes):
                    for j in range(i + 1, template.n_nodes):
                        if template.edge_mask[i, j]:
                            if (i, j) in pl2.pmap.edge_pairs:
                                theta_full[k] = res.x[pl2.pmap.edge_pairs.index((i, j))]
                            k += 1
                theta_full[pmap.n_edges :] = res.x[pl2.pmap.n_edges :]
                msg += (" (quasi-separation detected: mild ridge refit used)")
            theta_hat = theta_full
            ell_final = pl.loglik(theta_hat)
            n_iter += int(res.nit)
            converged = converged and bool(res.success)
    else:
        raise EstimationError(f"Unknown penalty {penalty!r}.")

    model = pmap.model_from_theta(theta_hat)

    # ---- standard errors from the analytic Hessian of the (unpenalized)
    #      pseudo-likelihood at the estimate, restricted to nonzero edges
    se_omega = None
    se_alpha = None
    try:
        _, _, H = pl.loglik_grad_hess(theta_hat)
        info = -H
        if penalty == "ridge":
            info[: pmap.n_edges, : pmap.n_edges] += 2 * lambda_ * np.eye(pmap.n_edges)
        cov = _safe_inverse(info)
        if cov is not None:
            sd = np.sqrt(np.clip(np.diag(cov), 0, None))
            se_omega = sd[: pmap.n_edges]
            pos = pmap.n_edges
            se_alpha = []
            for i, h in enumerate(template.h):
                # propagate raw-threshold SEs to canonical alpha via A
                cov_raw = cov[pos : pos + h - 1, pos : pos + h - 1]
                A = np.zeros((h, h - 1))
                for k in range(h - 1):
                    A[k, k] = 1.0
                A -= 1.0 / h
                var_alpha = np.diag(A @ cov_raw @ A.T)
                se_alpha.append(np.sqrt(np.clip(var_alpha, 0, None)))
                pos += h - 1
    except Exception:  # pragma: no cover - SEs are best-effort
        se_omega, se_alpha = None, None

    return MPLEFit(
        model=model,
        method=("MPLE (trust-constr Newton)" if penalty != "lasso" else "MPLE (lasso)"),
        penalty=penalty,
        lambda_=lambda_ if penalty else None,
        log_pseudo_likelihood=float(ell_final),
        n_obs=pl.n_obs,
        n_iter=n_iter,
        converged=converged,
        se_omega=se_omega,
        se_alpha=se_alpha,
        message=str(msg),
    )


def _lasso_path_ebic(pl, pmap, max_iter, tol, ebic_gamma, verbose):
    """Lasso path with EBIC selection on the pseudo-likelihood.

    A decreasing path of penalty values from ``lambda_max`` (which zeroes all
    edges) to a small fraction of it is solved by a warm-started sign-constrained
    active-set algorithm; the
    value minimizing the extended BIC

        EBIC(gamma) = -2 log_pl + k log(n * N) + 2 gamma k log(p)

    is retained, where ``k`` counts nonzero edges plus identified threshold
    parameters and ``p = N(N-1)/2`` is the number of candidate edges.
    """
    # lambda_max: smallest lambda for which the null model (all edges zero,
    # thresholds optimized) is optimal; using the gradient at the
    # threshold-optimized null rather than at theta = 0 avoids inflating the
    # path with marginal-imbalance effects
    theta_null = _newton_thresholds_only(pl, pmap)
    _, g_null = pl.loglik_grad(theta_null)
    lambda_max = float(np.max(np.abs(g_null[: pmap.n_edges]))) if pmap.n_edges else 0.0
    if lambda_max <= 0:
        return 0.0, theta_null, 0, True, pl.loglik(theta_null), "lasso path: null model"
    grid = lambda_max * np.geomspace(1.0, 0.01, 15)
    n_obs = pl.n_obs
    N = pl.N
    p = pmap.n_edges
    n_units = n_obs * N
    best = None
    theta_warm = theta_null
    total_iter = 0
    for lam in grid:
        theta, n_it, converged, ell = _proximal_lasso(
            pl, pmap, float(lam), max_iter=max_iter, tol=1e-6,
            theta_init=theta_warm, verbose=False
        )
        total_iter += n_it
        n_active = int(np.sum(np.abs(theta[: pmap.n_edges]) > 1e-10))
        k = n_active + (pmap.dim - pmap.n_edges)
        ebic = -2 * ell + k * math.log(n_units) + 2 * ebic_gamma * k * math.log(max(p, 2))
        if best is None or ebic < best[0] - 1e-9:
            best = (ebic, float(lam), theta.copy(), ell, converged)
        theta_warm = theta
        if verbose:
            print(f"  lambda={lam:.3f} active={n_active} EBIC={ebic:.1f}")
    ebic, lam_star, theta_hat, ell_final, converged = best
    return lam_star, theta_hat, total_iter, converged, ell_final, (
        f"proximal-gradient lasso with EBIC-selected lambda={lam_star:.3f} (gamma={ebic_gamma})"
    )


def _proximal_lasso(pl, pmap, lambda_: float, max_iter: int = 500,
                    tol: float = 1e-6, theta_init=None,
                    verbose: bool = False):
    """L1-penalized pseudo-likelihood by monotone accelerated proximal gradient.

    The smooth negative pseudo-log-likelihood is normalized by the number of
    conditional observations. Backtracking chooses a valid local Lipschitz
    constant; soft-thresholding is applied only to interaction parameters,
    while threshold parameters remain unpenalized. The returned convergence
    flag is based on the proximal-gradient KKT residual, not optimizer status.
    """
    n_edges = pmap.n_edges
    dim = pmap.dim
    scale = float(max(1, pl.n_obs * pl.N))
    lam = float(lambda_) / scale

    theta = np.zeros(dim) if theta_init is None else np.asarray(theta_init, float).copy()
    theta[:n_edges] = _soft_threshold(theta[:n_edges], 0.0)

    def smooth(th):
        ell, grad = pl.loglik_grad(th)
        return -ell / scale, -grad / scale

    def prox_step(z, step):
        out = z.copy()
        out[:n_edges] = _soft_threshold(out[:n_edges], lam * step)
        return out

    def full_obj(f_value, th):
        return f_value + lam * float(np.sum(np.abs(th[:n_edges])))

    def backtracking_step(y, f_y, g_y, L):
        # A hard guard prevents pathological non-finite extrapolations from
        # turning the line search into an unbounded loop.
        for _ in range(60):
            trial = prox_step(y - g_y / L, 1.0 / L)
            if not np.all(np.isfinite(trial)):
                L *= 2.0
                continue
            f_trial, g_trial = smooth(trial)
            if not np.isfinite(f_trial) or not np.all(np.isfinite(g_trial)):
                L *= 2.0
                continue
            delta = trial - y
            upper = f_y + float(np.dot(g_y, delta)) + 0.5 * L * float(np.dot(delta, delta))
            if np.isfinite(upper) and f_trial <= upper + 1e-12:
                return trial, f_trial, g_trial, L
            L *= 2.0
        raise FloatingPointError(
            "Lasso backtracking could not find a finite descent step after 60 attempts."
        )

    f_x, g_x = smooth(theta)
    obj_x = full_obj(f_x, theta)
    y = theta.copy()
    t = 1.0
    L = 1.0
    converged = False
    kkt_norm = float("inf")

    for it in range(1, max_iter + 1):
        # Restart from the last accepted point if momentum ever becomes
        # non-finite; no invalid iterate is allowed into the optimizer state.
        if not np.all(np.isfinite(y)):
            y = theta.copy()
            t = 1.0
        f_y, g_y = smooth(y)
        if not np.isfinite(f_y) or not np.all(np.isfinite(g_y)):
            y = theta.copy()
            t = 1.0
            f_y, g_y = f_x, g_x
        trial, f_trial, g_trial, L = backtracking_step(y, f_y, g_y, L)
        obj_trial = full_obj(f_trial, trial)

        # Monotone restart: if extrapolation led to an objective increase,
        # discard momentum and make a proximal step from the last accepted x.
        if not np.isfinite(obj_trial) or obj_trial > obj_x + 1e-12:
            y = theta.copy()
            t = 1.0
            trial, f_trial, g_trial, L = backtracking_step(y, f_x, g_x, L)
            obj_trial = full_obj(f_trial, trial)
            if obj_trial > obj_x + 1e-10:
                # Numerical guard: preserve the previous objective value rather
                # than accept a step that violates monotonicity.
                trial, f_trial, g_trial, obj_trial = theta, f_x, g_x, obj_x

        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y_next = trial + ((t - 1.0) / t_next) * (trial - theta)

        theta = trial
        f_x, g_x, obj_x = f_trial, g_trial, obj_trial
        y, t = y_next, t_next

        # Proximal-gradient mapping is zero exactly at the lasso KKT point.
        prox_at_x = prox_step(theta - g_x / L, 1.0 / L)
        kkt_norm = L * float(np.max(np.abs(theta - prox_at_x)))
        kkt_scale = max(1.0, lam, float(np.max(np.abs(g_x))))
        if kkt_norm <= tol * 10.0 * kkt_scale:
            converged = True
            break
        if verbose and (it == 1 or it % 100 == 0):
            print(f"  proximal-lasso iter={it} objective={obj_x:.6f} "
                  f"KKT={kkt_norm:.3e} L={L:.3e}")

    ell_final = pl.loglik(theta)
    return theta, it, converged, ell_final


def _newton_thresholds_only(pl, pmap):
    """Maximize the pseudo-likelihood over thresholds with all edges zero."""
    from scipy.optimize import minimize

    dim = pmap.dim
    n_edges = pmap.n_edges
    thr0 = np.zeros(dim - n_edges)

    def neg_obj(thr):
        th = np.concatenate([np.zeros(n_edges), thr])
        ell, g = pl.loglik_grad(th)
        return -ell, -g[n_edges:]

    def neg_hess(thr):
        th = np.concatenate([np.zeros(n_edges), thr])
        _, _, H = pl.loglik_grad_hess(th)
        return -H[n_edges:, n_edges:]

    res = minimize(
        neg_obj, thr0, jac=True, hess=neg_hess, method="trust-constr",
        options={"maxiter": 200, "gtol": 1e-10, "xtol": 1e-12},
    )
    return np.concatenate([np.zeros(n_edges), res.x])


def _soft_threshold(z: np.ndarray, lam: float) -> np.ndarray:
    return np.sign(z) * np.clip(np.abs(z) - lam, 0.0, None)


def _safe_inverse(info: np.ndarray):
    try:
        eig = np.linalg.eigvalsh(info)
        if eig.min() <= 1e-10:
            return None
        return np.linalg.inv(info)
    except np.linalg.LinAlgError:  # pragma: no cover
        return None


def _make_template(data, node_names, n_categories, edge_mask, coding):
    """Build the model template from data (infers h_i when not given)."""
    if hasattr(data, "to_numpy"):
        if node_names is None:
            node_names = [str(c) for c in data.columns]
        X = data.to_numpy()
    else:
        X = np.asarray(data)
        if node_names is None:
            node_names = [f"V{i + 1}" for i in range(X.shape[1])]
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise EstimationError("Data must be a 2-dimensional (n_obs x N) array.")
    if not np.all(np.isfinite(X)) or np.any(X != np.floor(X)):
        raise EstimationError("Ordinal data must be finite integer category codes.")
    Xi = X.astype(int)
    n = X.shape[1]
    if n_categories is None:
        h_tuple = tuple(int(Xi[:, i].max()) for i in range(n))
    else:
        if np.isscalar(n_categories):
            h_tuple = tuple(int(n_categories) for _ in range(n))
        else:
            h_tuple = tuple(int(v) for v in n_categories)
    template = OrdinalPNM(
        node_names=node_names,
        n_categories=h_tuple,
        omega=None,
        thresholds=None,
        beta=1.0,
        J=1.0,
        edge_mask=edge_mask,
        coding=coding,
    )
    return template, Xi


def fit_exact_mle(
    data,
    node_names=None,
    n_categories=None,
    edge_mask=None,
    coding: str = "raw",
    limit: int = 2 ** 18,
    max_iter: int = 300,
    tol: float = 1e-8,
) -> ExactMLEFit:
    """Exact maximum-likelihood fit by enumerating the joint distribution.

    Feasible only when ``prod_i h_i <= limit`` configurations can be
    enumerated (default 2**18). The log-likelihood is

        l(theta) = sum_n (-beta H(x_n)) - n log Z(theta)

    with analytic gradients ``dl/d omega_ij = beta J [sum_n v_i v_j - n E(v_i v_j)]``
    and ``dl/d alpha_ic = beta [count_ic - n P(x_i = c)]``.
    """
    from scipy.optimize import minimize

    template, _X = _make_template(data, node_names, n_categories, edge_mask, coding)
    pmap = _ParamMap(template)
    n_conf = int(np.prod(template.h))
    if n_conf > limit:
        raise EstimationError(
            f"Exact MLE requires enumerating {n_conf} configurations "
            f"(limit {limit}); use fit_mple or fit_bayes instead."
        )
    # align DataFrame columns to the template node order
    X, _ = _prepare_data(data, template)
    beta, J = 1.0, 1.0
    values = template.values
    n_obs = X.shape[0]
    V = np.empty_like(X, dtype=float)
    for i in range(template.n_nodes):
        V[:, i] = values[i][X[:, i] - 1]

    # enumerate configurations once; energies depend on theta, so recompute
    confs = np.array(list(iter_configurations(template)))
    confV = np.empty_like(confs, dtype=float)
    for i in range(template.n_nodes):
        confV[:, i] = values[i][confs[:, i] - 1]

    def neg_ll_grad(theta):
        om = np.zeros((template.n_nodes, template.n_nodes))
        for k, (i, j) in enumerate(pmap.edge_pairs):
            om[i, j] = om[j, i] = theta[k]
        alpha = []
        pos = pmap.n_edges
        for i, h in enumerate(template.h):
            raw = theta[pos : pos + h - 1]
            pos += h - 1
            alpha.append(_ParamMap.raw_to_alpha(raw, h))
        # energies of all configurations
        interaction = 0.5 * np.einsum("ci,ij,cj->c", confV, om, confV)
        field = np.zeros(len(confs))
        for i in range(template.n_nodes):
            field += alpha[i][confs[:, i] - 1]
        logw = beta * (J * interaction + field)
        m = logw.max()
        Zsum = np.exp(logw - m).sum()
        logZ = m + np.log(Zsum)
        probs = np.exp(logw - logZ)
        # observed-data part
        obs_inter = 0.5 * np.einsum("ni,ij,nj->n", V, om, V)
        obs_field = np.zeros(n_obs)
        for i in range(template.n_nodes):
            obs_field += alpha[i][X[:, i] - 1]
        ll = beta * (J * obs_inter.sum() + obs_field.sum()) - n_obs * logZ
        # gradients
        g = np.zeros(pmap.dim)
        for k, (i, j) in enumerate(pmap.edge_pairs):
            E_vivj = float(np.sum(probs * confV[:, i] * confV[:, j]))
            g[k] = beta * J * (float(np.sum(V[:, i] * V[:, j])) - n_obs * E_vivj)
        pos = pmap.n_edges
        for i, h in enumerate(template.h):
            counts = np.bincount(X[:, i] - 1, minlength=h).astype(float)
            P_c = np.bincount(confs[:, i] - 1, weights=probs, minlength=h)
            g_alpha = beta * (counts - n_obs * P_c)
            raw_g = g_alpha[:-1] - g_alpha.mean()
            g[pos : pos + h - 1] = raw_g
            pos += h - 1
        return -ll, -g

    theta0 = np.zeros(pmap.dim)
    res = minimize(neg_ll_grad, theta0, jac=True, method="L-BFGS-B",
                   options={"maxiter": max_iter, "ftol": tol, "gtol": 1e-8})
    theta_hat = res.x
    model = pmap.model_from_theta(theta_hat)
    ll = -float(res.fun)
    # pseudo-likelihood value for comparability
    pl = _PseudoLikelihood(data, template)
    return ExactMLEFit(
        model=model,
        method="exact MLE (L-BFGS-B)",
        penalty=None,
        lambda_=None,
        log_pseudo_likelihood=float(pl.loglik(theta_hat)),
        log_likelihood=ll,
        n_obs=n_obs,
        n_iter=int(res.nit),
        converged=bool(res.success),
        message=str(res.message),
    )


# --------------------------------------------------------------------------
# Bayesian pseudo-posterior
# --------------------------------------------------------------------------
def _independence_log_acceptance(
    log_target_current: float,
    log_target_proposed: float,
    log_q_current: float,
    log_q_proposed: float,
) -> float:
    """Log Metropolis--Hastings ratio for an independence proposal.

    For proposal density q(y) independent of the current state x, the ratio is
    ``pi(y) q(x) / (pi(x) q(y))``. Omitting ``q(x) / q(y)`` would generally
    target the wrong stationary distribution whenever q is not uniform.
    """
    return (log_target_proposed - log_target_current) + (log_q_current - log_q_proposed)


def fit_bayes(
    data,
    node_names=None,
    n_categories=None,
    edge_mask=None,
    coding: str = "raw",
    cauchy_scale: float = 0.5,
    threshold_sd: float = 2.0,
    n_iter: int = 4000,
    burn_in: int = 1500,
    n_chains: int = 3,
    seed=None,
    verbose: bool = False,
) -> BayesFit:
    """Bayesian estimation of the Ordinal PNM pseudo-posterior.

    The sampling target is

        p(theta | data) proportional-to
            pseudo-likelihood(theta) x prior(theta)

    with independent Cauchy(0, ``cauchy_scale``) priors on interaction weights
    (cf. the Bayesian ordinal-MRF analysis of Marsman et al., 2025) and
    normal(0, ``threshold_sd``) priors on the identified raw threshold
    parameters.

    Sampling strategy
    -----------------
    The pseudo-posterior is strongly correlated (edges with the thresholds of
    their endpoints), so a component-wise random walk mixes poorly. The
    sampler therefore (i) locates the pseudo-posterior mode with trust-region
    Newton using the analytic Hessian, (ii) forms the Laplace approximation
    ``N(mode, Sigma)`` from the observed information plus prior precision,
    and (iii) runs Metropolis-Hastings chains whose proposals alternate between
    a covariance-preconditioned random walk and independence draws from the
    Laplace approximation. The random-walk proposal uses the symmetric MH ratio;
    the independence proposal includes the reverse/forward proposal-density
    correction q(current)/q(proposed). Both transitions therefore preserve the
    target pseudo-posterior; the Laplace approximation is used only to propose.

    The result is a *pseudo*-posterior: it is based on the conditional
    (pseudo-)likelihood rather than the intractable joint likelihood, a
    standard and documented choice for Markov random fields of this family.
    """
    from scipy.optimize import minimize

    from .diagnostics import effective_sample_size, split_rhat

    template, _X = _make_template(data, node_names, n_categories, edge_mask, coding)
    pl = _PseudoLikelihood(data, template)
    pmap = pl.pmap
    n_edges = pmap.n_edges
    dim = pmap.dim
    if dim == 0:
        raise EstimationError("No free parameters to estimate.")

    def log_prior(theta):
        edges = theta[:n_edges]
        lp = -np.sum(np.log1p((edges / cauchy_scale) ** 2))
        raws = theta[n_edges:]
        lp += -0.5 * np.sum((raws / threshold_sd) ** 2)
        return lp

    def prior_grad(th):
        pg = np.zeros(dim)
        e = th[:n_edges]
        pg[:n_edges] = -2 * e / (cauchy_scale ** 2 + e ** 2)
        pg[n_edges:] = -th[n_edges:] / threshold_sd ** 2
        return pg

    # ---------------- mode + Laplace covariance ------------------------------
    def neg_obj(th):
        ell, g = pl.loglik_grad(th)
        return -(ell + log_prior(th)), -(g + prior_grad(th))

    def neg_post_hess(th):
        _, _, H = pl.loglik_grad_hess(th)
        Ht = H.copy()
        e = th[:n_edges]
        Ht[:n_edges, :n_edges] -= (
            2 * (cauchy_scale ** 2 - e ** 2) / (cauchy_scale ** 2 + e ** 2) ** 2
        )
        if dim > n_edges:
            Ht[n_edges:, n_edges:] -= 1.0 / threshold_sd ** 2 * np.eye(dim - n_edges)
        return -Ht

    res = minimize(
        neg_obj, np.zeros(dim), jac=True, hess=neg_post_hess, method="trust-constr",
        options={"maxiter": 400, "gtol": 1e-10, "xtol": 1e-12},
    )
    mode = np.asarray(res.x, dtype=float)
    if not np.all(np.isfinite(mode)):
        raise EstimationError("Bayesian pseudo-posterior mode contains non-finite values.")
    mode_lp = log_prior(mode) + pl.loglik(mode)
    if not np.isfinite(mode_lp):
        raise EstimationError("Bayesian pseudo-posterior mode has non-finite log density.")
    Hmode = neg_post_hess(mode)
    if not np.all(np.isfinite(Hmode)):
        raise EstimationError("Bayesian pseudo-posterior curvature contains non-finite values.")
    Hmode = 0.5 * (Hmode + Hmode.T)
    eigval, eigvec = np.linalg.eigh(Hmode)
    eigval = np.clip(eigval, 1e-8, None)
    # Sigma = V diag(1/eigval) V^T; draw N(mode, c^2 Sigma):
    # x = mode + c * V diag(1/sqrt(eigval)) z
    root = eigvec / np.sqrt(eigval)[None, :]

    def log_post(theta):
        return pl.loglik(theta) + log_prior(theta)

    def draw_laplace(rng, scale=1.0):
        return mode + scale * (root @ rng.standard_normal(dim))

    def log_laplace_proposal(theta):
        # Constants cancel in the MH ratio. Since Sigma^{-1} is the positive
        # information matrix used to construct ``root``, this is log q(theta)
        # up to its normalizing constant.
        z = eigvec.T @ (theta - mode)
        return -0.5 * float(np.dot(eigval, z * z))

    # ---------------- Metropolis-Hastings chains -----------------------------
    def run_chain(chain_seed):
        crng = np.random.default_rng(chain_seed)
        theta = draw_laplace(crng, scale=0.5)
        cur = log_post(theta)
        log_q_cur = log_laplace_proposal(theta)
        if not np.isfinite(cur) or not np.isfinite(log_q_cur):
            raise EstimationError("Could not initialize a finite Bayesian MH chain.")
        draws = np.zeros((n_iter, dim))
        total_acc = 0
        total_prop = 0
        rw_window_acc = 0
        rw_window_prop = 0
        rw_scale = 2.4 / np.sqrt(dim)  # optimal RW scaling (Roberts & Rosenthal)
        for it in range(n_iter):
            for kind in ("rw", "ind"):
                if kind == "rw":
                    prop = theta + rw_scale * (root @ crng.standard_normal(dim))
                else:
                    prop = draw_laplace(crng)
                lp_prop = log_post(prop)
                total_prop += 1
                if kind == "rw":
                    rw_window_prop += 1
                # Reject numerically invalid proposals explicitly. Allowing a
                # NaN through min(0, log_alpha) can contaminate every later draw.
                if not np.isfinite(lp_prop):
                    continue
                if kind == "rw":
                    log_alpha = lp_prop - cur  # symmetric random-walk proposal
                else:
                    log_q_prop = log_laplace_proposal(prop)
                    if not np.isfinite(log_q_prop):
                        continue
                    log_alpha = _independence_log_acceptance(
                        cur, lp_prop, log_q_cur, log_q_prop
                    )
                if np.isnan(log_alpha):
                    continue
                if np.log(max(crng.random(), 1e-300)) < min(0.0, log_alpha):
                    theta, cur = prop, lp_prop
                    # q(current) is needed for the next independence proposal,
                    # even if the state moved via a random-walk proposal.
                    log_q_cur = log_laplace_proposal(theta)
                    if kind == "rw":
                        rw_window_acc += 1
                    total_acc += 1
            draws[it] = theta
            if verbose and (it + 1) % 250 == 0:
                print(
                    f"Bayesian MH chain progress: iteration {it + 1}/{n_iter}; "
                    f"current log posterior={cur:.3f}; RW scale={rw_scale:.4g}",
                    flush=True,
                )
            if it < burn_in and (it + 1) % 100 == 0:
                rate = rw_window_acc / max(rw_window_prop, 1)
                rw_scale *= float(np.exp(0.6 * (rate - 0.30)))
                rw_scale = min(max(rw_scale, 1e-4), 10.0)
                rw_window_acc = 0
                rw_window_prop = 0
        kept = draws[burn_in:]
        acc_rate = total_acc / max(total_prop, 1)
        return kept, acc_rate

    master = np.random.default_rng(seed)
    chains = []
    accs = []
    for c in range(n_chains):
        cseed = int(master.integers(1 << 30))
        kept, acc = run_chain(cseed)
        chains.append(kept)
        accs.append(acc)
    chains = np.asarray(chains)  # (n_chains, n_kept, dim)
    if not np.all(np.isfinite(chains)):
        raise EstimationError("Bayesian MH produced non-finite chain draws.")

    names = pmap.param_names
    rhat = {}
    ess = {}
    for k, name in enumerate(names):
        rhat[name] = float(split_rhat(chains[:, :, k]))
        ess[name] = float(effective_sample_size(chains[:, :, k]))

    theta_mean = chains.reshape(-1, dim).mean(axis=0)
    model = pmap.model_from_theta(theta_mean)
    lp_val = pl.loglik(theta_mean)

    return BayesFit(
        model=model,
        chains=chains,
        param_names=names,
        pmap=pmap,
        rhat=rhat,
        ess=ess,
        acceptance=float(np.mean(accs)),
        log_pseudo_likelihood=lp_val,
        prior_settings={"cauchy_scale": cauchy_scale, "threshold_sd": threshold_sd},
        n_obs=pl.n_obs,
    )
