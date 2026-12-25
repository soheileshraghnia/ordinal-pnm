"""The Ordinal Probabilistic Network Model (Ordinal PNM).

This module implements the *Ordinal Model* of the nine-model taxonomy of
probabilistic network models (PNMs) proposed by Finnemann, Waldorp, Borsboom,
Marsman, and van der Maas (2026), following the ordinal formulation of
Marsman, van den Bergh, and Haslbeck (2025).

The model
---------
Each element (node) ``i`` of a network of ``N`` elements carries an ordered
(ordinal) state variable

    x_i in {1, 2, ..., h_i}

whose categories are ordered but whose *distances are undefined*: the model
does not assume that the psychological difference between categories 1 and 2
equals the difference between categories 4 and 5.

The energy function (Hamiltonian) of the Ordinal PNM is

    H(x) = -J * sum_{i<j} omega_ij * v(x_i) * v(x_j)
           - sum_i sum_{c=1}^{h_i} alpha_ic * I(x_i = c)                     (Eq. 2)

where

* ``omega_ij = omega_ji`` is the pairwise interaction weight between elements
  i and j (an *Ising-like* interaction term that uses the ordered values of
  the states),
* ``alpha_ic`` is a category-specific threshold for element ``i`` (a
  *Potts-like* category field), and
* ``I(x_i = c)`` is the indicator function, equal to 1 when element ``i``
  occupies category ``c`` and 0 otherwise,
* ``J`` is an optional global multiplier of the interaction term only,
* ``v(.)`` maps the ordered category codes to the numeric values used in the
  interaction term. By default ``v(c) = c`` (the raw 1..h coding used in the
  source formulation). The alternative centered coding
  ``v(c) = 2 (c - 1) / (h_i - 1) - 1`` (range [-1, 1]) is provided for
  sensitivity analyses. Coding is part of the model specification: changing
  it generally changes implied probabilities and is not a probability-preserving
  relabeling.

The equilibrium distribution over configurations is the Boltzmann
distribution

    P(X = x) = exp(-beta * H(x)) / Z ,     Z = sum_{x in Omega} exp(-beta H(x))

with the alignment weight ``beta >= 0``. When ``beta = 0`` all configurations
are equally likely; larger ``beta`` amplifies the influence of energy
differences on configuration probabilities.

The conditional (Glauber) distribution of one element given the rest follows
from the Boltzmann form:

    P(x_i = c | x_{-i}) =
        exp(beta * (J * v_i(c) * s_i + alpha_ic)) /
        sum_{d=1}^{h_i} exp(beta * (J * v_i(d) * s_i + alpha_id))

with the *network score* ``s_i = sum_{j != i} omega_ij v(x_j)``. With the
identification convention ``beta = J = 1`` this reduces to the conditional
update given in the source manuscripts, and the conditional is of the form of
a generalized partial credit model in which the "person score" is the
network score ``s_i`` (Marsman et al., 2025; Muraki, 1992).

Identification
--------------
Two invariances must be respected:

1. *Threshold shift*: adding a constant to all ``alpha_ic`` of one element
   leaves every conditional (and the joint distribution) unchanged. Only
   within-element threshold differences are identified. The canonical
   parameterization used by the estimators in this package constrains
   ``sum_c alpha_ic = 0`` for every element.
2. *Scale confounding*: the products ``beta * J`` (interactions) and
   ``beta`` (thresholds) enter the likelihood, so ``beta``, ``J`` and the
   scale of ``(omega, alpha)`` are jointly confounded. Estimation fixes
   ``beta = J = 1`` and absorbs the scale into the parameters; ``beta`` and
   ``J`` are exposed for theory-driven simulation only.

This model is *not* the Blume-Capel PNM: there is no quadratic cost term
``d * x_i^2``, no distinguished zero state, and no zero-zero coordination
term. Category thresholds act through indicators ``I(x_i = c)``, and the
interaction acts through the ordered numeric codes.

References
----------
Finnemann, A., Waldorp, L., Borsboom, D., Marsman, M., & van der Maas,
H. L. J. (2026). A theory-construction methodology for network theories in
psychology. *Psychological Methods*. Advance online publication.
https://doi.org/10.1037/met0000829

Marsman, M., van den Bergh, D., & Haslbeck, J. M. B. (2025). Bayesian
analysis of the ordinal Markov random field. *Psychometrika, 90*(1),
146-182. https://doi.org/10.1017/psy.2024.4
"""
from __future__ import annotations

import copy
import json
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .exceptions import IdentificationError, ModelSpecificationError

__all__ = ["OrdinalPNM", "value_map", "RAW_CODING", "CENTERED_CODING"]

RAW_CODING = "raw"
CENTERED_CODING = "centered"


def value_map(n_categories: int, coding: str = RAW_CODING) -> np.ndarray:
    """Numeric values ``v(c)`` used by the interaction term for categories c = 1..h.

    Parameters
    ----------
    n_categories : int
        Number of ordered categories ``h`` (>= 2).
    coding : {'raw', 'centered'}
        ``'raw'`` returns ``[1, 2, ..., h]`` (the coding of the source
        formulation). ``'centered'`` returns evenly spaced values in
        ``[-1, 1]``, the rescaling Finnemann et al. (2026) use for ordinal
        dynamics.

    Returns
    -------
    numpy.ndarray of shape ``(h,)``; entry ``c-1`` holds ``v(c)``.
    """
    h = int(n_categories)
    if h < 2:
        raise ModelSpecificationError("An ordinal variable needs at least two categories.")
    if coding == RAW_CODING:
        return np.arange(1, h + 1, dtype=float)
    if coding == CENTERED_CODING:
        return np.linspace(-1.0, 1.0, h)
    raise ModelSpecificationError(
        f"Unknown coding {coding!r}; expected 'raw' or 'centered'."
    )


class OrdinalPNM:
    """An Ordinal Probabilistic Network Model.

    Parameters
    ----------
    node_names : sequence of str
        Names of the network elements, in order.
    n_categories : int or sequence of int
        Number of ordered categories per element (either one value shared by
        all elements or one value per element). All values must be >= 2.
    omega : (N, N) array-like, optional
        Symmetric interaction matrix with zero diagonal. Defaults to zeros.
    thresholds : sequence, optional
        Category thresholds ``alpha_ic``; either a single flat sequence of
        length ``sum(h_i)`` (concatenated per node) or a sequence of per-node
        sequences. Defaults to zeros.
    beta : float, optional
        Alignment weight of the Boltzmann distribution (>= 0). Default 1.0.
    J : float, optional
        Global multiplier of the interaction term. Default 1.0.
    edge_mask : (N, N) array-like of bool, optional
        Symmetric mask of allowed edges. Interaction weights outside the mask
        are fixed at zero. Defaults to all off-diagonal pairs allowed.
    coding : {'raw', 'centered'}, optional
        Numeric values used for the states in the interaction term (see
        :func:`value_map`). Default ``'raw'``.

    Notes
    -----
    Thresholds are stored as given; because only within-element differences
    are identified, two models whose thresholds differ by a per-element
    constant define the *same* distribution. Use :meth:`canonicalize` to map
    to the mean-zero convention, and the estimators in
    :mod:`ordinal_pnm.estimation` always return canonical models.
    """

    def __init__(
        self,
        node_names: Sequence[str],
        n_categories,
        omega: Optional[np.ndarray] = None,
        thresholds=None,
        beta: float = 1.0,
        J: float = 1.0,
        edge_mask: Optional[np.ndarray] = None,
        coding: str = RAW_CODING,
    ):
        names = [str(n) for n in node_names]
        if len(names) == 0:
            raise ModelSpecificationError("A network needs at least one element.")
        if len(set(names)) != len(names):
            raise ModelSpecificationError("Node names must be unique.")
        n = len(names)

        if np.isscalar(n_categories):
            h_tuple = tuple(int(n_categories) for _ in range(n))
        else:
            h_tuple = tuple(int(v) for v in n_categories)
            if len(h_tuple) != n:
                raise ModelSpecificationError(
                    "n_categories must be a single int or one value per node."
                )
        if any(h < 2 for h in h_tuple):
            raise ModelSpecificationError(
                "Every ordinal element needs at least two ordered categories."
            )

        if beta < 0:
            raise ModelSpecificationError("beta (alignment weight) must be >= 0.")

        # --- interaction matrix -------------------------------------------------
        if omega is None:
            om = np.zeros((n, n))
        else:
            om = np.asarray(omega, dtype=float)
            if om.shape != (n, n):
                raise ModelSpecificationError("omega must be square with shape (N, N).")
            if not np.allclose(om, om.T, rtol=0, atol=1e-12):
                raise ModelSpecificationError("omega must be symmetric (undirected edges).")
            if not np.allclose(np.diag(om), 0.0, rtol=0, atol=1e-12):
                raise ModelSpecificationError("omega must have a zero diagonal.")

        # --- edge mask -----------------------------------------------------------
        if edge_mask is None:
            mask = np.ones((n, n), dtype=bool)
            np.fill_diagonal(mask, False)
        else:
            mask = np.asarray(edge_mask, dtype=bool)
            if mask.shape != (n, n):
                raise ModelSpecificationError("edge_mask must have shape (N, N).")
            if not np.array_equal(mask, mask.T):
                raise ModelSpecificationError("edge_mask must be symmetric.")
            np.fill_diagonal(mask, False)
            om = np.where(mask, om, 0.0)

        # --- thresholds ------------------------------------------------------------
        if thresholds is None:
            alpha = [np.zeros(h) for h in h_tuple]
        else:
            flat = list(thresholds)
            if len(flat) == n and all(np.isscalar(v) is False or np.ndim(v) == 0 for v in flat[:1]) and all(
                hasattr(v, "__len__") for v in flat
            ):
                # per-node sequences
                alpha = []
                for i, node_alpha in enumerate(flat):
                    arr = np.asarray(node_alpha, dtype=float).ravel()
                    if arr.shape != (h_tuple[i],):
                        raise ModelSpecificationError(
                            f"Node {names[i]!r} needs {h_tuple[i]} thresholds."
                        )
                    alpha.append(arr.copy())
            else:
                arr = np.asarray(flat, dtype=float).ravel()
                if arr.shape != (sum(h_tuple),):
                    raise ModelSpecificationError(
                        "thresholds must contain one value per (element, category)."
                    )
                alpha = []
                pos = 0
                for h in h_tuple:
                    alpha.append(arr[pos : pos + h].copy())
                    pos += h

        if coding not in (RAW_CODING, CENTERED_CODING):
            raise ModelSpecificationError(
                f"Unknown coding {coding!r}; expected 'raw' or 'centered'."
            )

        self.node_names: List[str] = names
        self._h: Tuple[int, ...] = h_tuple
        self._omega: np.ndarray = om
        self._alpha: List[np.ndarray] = alpha
        self._beta: float = float(beta)
        self._J: float = float(J)
        self._edge_mask: np.ndarray = mask
        self._coding: str = coding
        self._values: List[np.ndarray] = [value_map(h, coding) for h in h_tuple]

    # ------------------------------------------------------------------ basics
    @property
    def n_nodes(self) -> int:
        """Number of network elements."""
        return len(self.node_names)

    @property
    def h(self) -> Tuple[int, ...]:
        """Number of ordered categories per element."""
        return self._h

    @property
    def n_categories(self) -> Tuple[int, ...]:
        """Alias of :attr:`h`."""
        return self._h

    @property
    def beta(self) -> float:
        """Alignment weight of the Boltzmann distribution."""
        return self._beta

    @beta.setter
    def beta(self, value: float) -> None:
        if value < 0:
            raise ModelSpecificationError("beta must be >= 0.")
        self._beta = float(value)

    @property
    def J(self) -> float:
        """Global multiplier of the interaction term."""
        return self._J

    @J.setter
    def J(self, value: float) -> None:
        self._J = float(value)

    @property
    def coding(self) -> str:
        """Numeric coding of the states in the interaction term."""
        return self._coding

    @property
    def omega(self) -> np.ndarray:
        """Symmetric interaction matrix (copy)."""
        return self._omega.copy()

    @property
    def alpha(self) -> List[np.ndarray]:
        """Per-element category thresholds (list of arrays, copies)."""
        return [a.copy() for a in self._alpha]

    @property
    def values(self) -> List[np.ndarray]:
        """Numeric values ``v(c)`` per element (index c-1 -> value)."""
        return [v.copy() for v in self._values]

    @property
    def edge_mask(self) -> np.ndarray:
        """Symmetric boolean mask of allowed edges."""
        return self._edge_mask.copy()

    @property
    def edges(self) -> List[Tuple[str, str, float]]:
        """List of ``(node_i, node_j, weight)`` for nonzero interactions, i < j."""
        out = []
        n = self.n_nodes
        for i in range(n):
            for j in range(i + 1, n):
                w = self._omega[i, j]
                if w != 0.0:
                    out.append((self.node_names[i], self.node_names[j], float(w)))
        return out

    def node_index(self, name: str) -> int:
        """Index of a node by name."""
        try:
            return self.node_names.index(str(name))
        except ValueError:
            raise ModelSpecificationError(f"Unknown node {name!r}.") from None

    def check_state(self, x: Sequence[int]) -> np.ndarray:
        """Validate a configuration and return it as an int array."""
        arr = np.asarray(x)
        if arr.shape != (self.n_nodes,):
            raise ModelSpecificationError(
                f"Configuration must have {self.n_nodes} entries."
            )
        out = np.asarray(arr, dtype=int)
        for i, v in enumerate(out):
            if not (1 <= v <= self._h[i]):
                raise ModelSpecificationError(
                    f"State {v} is outside the ordered categories 1..{self._h[i]} "
                    f"for element {self.node_names[i]!r}."
                )
        return out

    # ------------------------------------------------------------- the physics
    def numeric_state(self, x: Sequence[int]) -> np.ndarray:
        """Numeric values ``v(x_i)`` used by the interaction term."""
        xs = self.check_state(x)
        return np.array([self._values[i][xs[i] - 1] for i in range(self.n_nodes)])

    def energy(self, x: Sequence[int]) -> float:
        """Energy ``H(x)`` of a configuration (Eq. 2 of the model description)."""
        xs = self.check_state(x)
        v = self.numeric_state(xs)
        interaction = 0.5 * float(np.sum(self._omega * np.outer(v, v)))
        field = 0.0
        for i in range(self.n_nodes):
            field += float(self._alpha[i][xs[i] - 1])
        return -self._J * interaction - field

    def energy_many(self, X: np.ndarray) -> np.ndarray:
        """Vectorized energies for configurations given as an (n, N) int array."""
        X = np.asarray(X, dtype=int)
        n, N = X.shape
        if N != self.n_nodes:
            raise ModelSpecificationError(
                f"Data must have {self.n_nodes} columns."
            )
        # map codes to numeric values
        V = np.empty_like(X, dtype=float)
        for i in range(self.n_nodes):
            lo, hi = 1, self._h[i]
            if np.any(X[:, i] < lo) or np.any(X[:, i] > hi):
                raise ModelSpecificationError(
                    f"States outside 1..{self._h[i]} for element "
                    f"{self.node_names[i]!r}."
                )
            V[:, i] = self._values[i][X[:, i] - 1]
        interaction = 0.5 * np.einsum("ni,ij,nj->n", V, self._omega, V)
        field = np.zeros(n)
        for i in range(self.n_nodes):
            field += self._alpha[i][X[:, i] - 1]
        return -self._J * interaction - field

    def network_score(self, i, x: Sequence[int]) -> float:
        """Network score ``s_i = sum_{j != i} omega_ij v(x_j)`` for element ``i``."""
        if isinstance(i, str):
            i = self.node_index(i)
        v = self.numeric_state(x)
        return float(np.dot(self._omega[i], v))

    def conditional_probs(self, i, x: Sequence[int]) -> np.ndarray:
        """Glauber conditional ``P(x_i = c | x_{-i})`` over categories c = 1..h_i.

        The conditional follows from the Boltzmann distribution:

            P(x_i = c | x_{-i}) =
                exp(beta (J v_i(c) s_i + alpha_ic)) /
                sum_d exp(beta (J v_i(d) s_i + alpha_id))
        """
        if isinstance(i, str):
            i = self.node_index(i)
        xs = self.check_state(x)
        s_i = self.network_score(i, xs)
        u = self._beta * (self._J * self._values[i] * s_i + self._alpha[i])
        u = u - u.max()
        p = np.exp(u)
        return p / p.sum()

    # ------------------------------------------------------------- conveniences
    def canonicalize(self) -> "OrdinalPNM":
        """Return an equivalent model with mean-zero thresholds per element."""
        new = self.copy()
        for i in range(self.n_nodes):
            a = new._alpha[i]
            new._alpha[i] = a - a.mean()
        return new

    def with_fields(self, node, field: Sequence[float]) -> "OrdinalPNM":
        """Return a copy whose element ``node`` has thresholds shifted by ``field``.

        ``field`` is added to the (identified) threshold differences, which is
        how external/contextual fields act in the source formulation: an
        external field shifts the relative propensity of the categories of an
        element without changing the interactions.
        """
        if isinstance(node, str):
            i = self.node_index(node)
        else:
            i = int(node)
        f = np.asarray(field, dtype=float).ravel()
        if f.shape != (self._h[i],):
            raise ModelSpecificationError(
                f"Field for {self.node_names[i]!r} needs {self._h[i]} values."
            )
        new = self.copy()
        new._alpha[i] = new._alpha[i] + f
        return new

    def copy(self) -> "OrdinalPNM":
        """Deep copy of the model."""
        new = object.__new__(OrdinalPNM)
        new.node_names = list(self.node_names)
        new._h = self._h
        new._omega = self._omega.copy()
        new._alpha = [a.copy() for a in self._alpha]
        new._beta = self._beta
        new._J = self._J
        new._edge_mask = self._edge_mask.copy()
        new._coding = self._coding
        new._values = [v.copy() for v in self._values]
        return new

    # ------------------------------------------------------------------- (de)serialization
    def to_dict(self) -> Dict:
        """Serializable dictionary description of the model."""
        return {
            "node_names": list(self.node_names),
            "n_categories": list(self._h),
            "omega": self._omega.tolist(),
            "thresholds": [a.tolist() for a in self._alpha],
            "beta": self._beta,
            "J": self._J,
            "edge_mask": self._edge_mask.tolist(),
            "coding": self._coding,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "OrdinalPNM":
        """Rebuild a model from :meth:`to_dict` output."""
        return cls(
            node_names=d["node_names"],
            n_categories=d["n_categories"],
            omega=np.asarray(d["omega"], dtype=float),
            thresholds=d["thresholds"],
            beta=d.get("beta", 1.0),
            J=d.get("J", 1.0),
            edge_mask=np.asarray(d.get("edge_mask"), dtype=bool)
            if d.get("edge_mask") is not None
            else None,
            coding=d.get("coding", RAW_CODING),
        )

    def save(self, path) -> None:
        """Write the model to a JSON file."""
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load(cls, path) -> "OrdinalPNM":
        """Load a model from a JSON file written by :meth:`save`."""
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"OrdinalPNM(nodes={self.node_names}, h={list(self._h)}, "
            f"edges={len(self.edges)}, beta={self._beta}, J={self._J}, "
            f"coding={self._coding!r})"
        )

    # ------------------------------------------------------------ identification guard
    @staticmethod
    def check_identification(beta: float, J: float, free_beta: bool = False, free_J: bool = False):
        """Guard against the beta/J scale confounding.

        Only the products ``beta * J`` (interaction scale) and ``beta``
        (threshold scale) enter the likelihood, so ``beta`` and ``J`` cannot
        both be free alongside unconstrained parameter scales. Estimation
        routines in this package fix ``beta = J = 1``.
        """
        if free_beta and free_J:
            raise IdentificationError(
                "beta and J are jointly confounded with parameter scale; "
                "fix at least one of them (estimation fixes beta = J = 1)."
            )
