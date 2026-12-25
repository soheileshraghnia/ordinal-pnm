"""Validation and preprocessing of ordinal data for Ordinal PNM analysis.

The Ordinal PNM represents each element with an ordered categorical variable
``x_i in {1, ..., h_i}``. This module provides :class:`OrdinalData`, a
validated container for such data, plus harmonization helpers for the coding
decisions the source manuscripts emphasize:

* category codes must be positive integers;
* the *order* of the categories is meaningful, but the distances between
  categories are not (alternative monotonic codings may be compared as a
  sensitivity analysis);
* reverse coding must be an explicit, documented decision;
* missing observations are handled by complete-case analysis with an
  explicit report of how many rows were dropped.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .exceptions import DataValidationError

__all__ = ["OrdinalData", "check_monotone_mapping"]


def check_monotone_mapping(old_codes: Sequence[int], new_codes: Sequence[int]) -> None:
    """Raise unless ``old -> new`` is an order-preserving (monotone) map.

    Harmonizing an ordinal variable may relabel categories and may merge
    *adjacent* categories (e.g., a five-point into a three-point scale), but
    may never reorder them: the new codes must be non-decreasing along the
    old codes, and only runs of adjacent old categories may share a new code.
    """
    pairs = list(zip(old_codes, new_codes))
    if len(pairs) == 0:
        raise DataValidationError("Empty mapping.")
    keys = [p[0] for p in pairs]
    vals = [int(p[1]) for p in pairs]
    if keys != sorted(keys):
        raise DataValidationError("Old codes must be given in increasing order.")
    if any(b1 < b0 for b0, b1 in zip(vals, vals[1:])):
        raise DataValidationError(
            "Mapping is not monotone: the order of the categories changed."
        )
    if len(set(vals)) < 2:
        raise DataValidationError(
            "Mapping collapses all categories into one; an ordinal variable "
            "needs at least two ordered categories."
        )
    # merging is allowed only for runs of adjacent old codes
    run_start = 0
    for k in range(1, len(vals) + 1):
        if k == len(vals) or vals[k] != vals[run_start]:
            if keys[run_start] == keys[k - 1]:
                ok = True  # single old code, trivially fine
            else:
                ok = (keys[k - 1] - keys[run_start]) == (k - 1 - run_start)
            if not ok:
                raise DataValidationError(
                    f"New code {vals[run_start]} merges non-adjacent old codes "
                    f"{keys[run_start]}..{keys[k - 1]}; only adjacent categories "
                    "may be merged."
                )
            run_start = k


@dataclass
class OrdinalData:
    """A validated ordinal data container.

    Parameters
    ----------
    X : (n, N) array-like or pandas.DataFrame
        Integer category codes in ``1..h_i`` per column. NaN rows are dropped
        (complete-case analysis) and reported in :attr:`dropped_rows`.
    node_names : sequence of str, optional
        Element names (defaults to the DataFrame columns or ``V1..VN``).
    n_categories : int or sequence of int, optional
        Number of ordered categories per element. If omitted, the maximum
        observed code per column is used, and a warning-level note is stored
        in :attr:`notes`.
    category_labels : dict mapping node name -> list of str, optional
        Human-readable labels per category (e.g., Likert anchors).
    """

    X: np.ndarray
    node_names: List[str]
    n_categories: Tuple[int, ...]
    dropped_rows: int = 0
    notes: List[str] = field(default_factory=list)
    category_labels: Dict[str, List[str]] = field(default_factory=dict)

    def __init__(
        self,
        X,
        node_names: Optional[Sequence[str]] = None,
        n_categories=None,
        category_labels: Optional[Dict[str, Sequence[str]]] = None,
    ):
        if hasattr(X, "to_numpy"):
            if node_names is None:
                node_names = [str(c) for c in X.columns]
            raw = X.to_numpy()
        else:
            raw = np.asarray(X)
            if node_names is None:
                node_names = [f"V{i + 1}" for i in range(raw.shape[1])]
        if raw.ndim != 2:
            raise DataValidationError("Data must be a 2-dimensional (n_obs x N) array.")
        n, N = raw.shape
        if N == 0:
            raise DataValidationError("Data must contain at least one column.")

        # ---- missing data: complete-case analysis --------------------------------
        if np.issubdtype(raw.dtype, np.floating) or np.issubdtype(raw.dtype, np.object_):
            mask = ~np.isnan(np.asarray(raw, dtype=float)).any(axis=1)
            dropped = int((~mask).sum())
            raw = raw[mask]
        else:
            dropped = 0
        if raw.shape[0] == 0:
            raise DataValidationError("No complete observations remain after dropping rows with missing values.")

        # ---- integer codes ----------------------------------------------------------
        raw_f = np.asarray(raw, dtype=float)
        if not np.all(np.isfinite(raw_f)):
            raise DataValidationError("Data contain non-finite entries.")
        if np.any(raw_f != np.floor(raw_f)):
            raise DataValidationError(
                "Ordinal data must be integer category codes (e.g., 1..5), not "
                "fractions."
            )
        Xi = raw_f.astype(int)

        if n_categories is None:
            h_tuple = tuple(int(Xi[:, i].max()) for i in range(N))
            self.notes = [
                "n_categories inferred from observed maxima; if the highest "
                "category was never observed, supply n_categories explicitly."
            ]
        else:
            if np.isscalar(n_categories):
                h_tuple = tuple(int(n_categories) for _ in range(N))
            else:
                h_tuple = tuple(int(v) for v in n_categories)
                if len(h_tuple) != N:
                    raise DataValidationError(
                        "n_categories must be a single int or one value per column."
                    )
            self.notes = []

        for i, h in enumerate(h_tuple):
            if h < 2:
                raise DataValidationError(
                    f"Element {node_names[i]!r} needs at least two categories."
                )
            lo, hi = Xi[:, i].min(), Xi[:, i].max()
            if lo < 1 or hi > h:
                raise DataValidationError(
                    f"Element {node_names[i]!r} has codes outside 1..{h} "
                    f"(observed {lo}..{hi})."
                )

        self.X = Xi
        self.node_names = [str(nm) for nm in node_names]
        self.n_categories = h_tuple
        self.dropped_rows = dropped
        self.category_labels = (
            {str(k): [str(l) for l in v] for k, v in category_labels.items()}
            if category_labels
            else {}
        )
        for nm, labs in self.category_labels.items():
            i = self.node_names.index(nm)
            if len(labs) != h_tuple[i]:
                raise DataValidationError(
                    f"Element {nm!r} needs {h_tuple[i]} category labels."
                )

    # ------------------------------------------------------------------ reports
    @property
    def n_obs(self) -> int:
        """Number of complete observations."""
        return self.X.shape[0]

    def category_counts(self) -> Dict[str, np.ndarray]:
        """Absolute category counts per element."""
        out = {}
        for i, nm in enumerate(self.node_names):
            out[nm] = np.bincount(self.X[:, i], minlength=self.n_categories[i] + 1)[1:]
        return out

    def category_frequencies(self) -> Dict[str, np.ndarray]:
        """Relative category frequencies per element."""
        return {
            nm: c / c.sum() for nm, c in self.category_counts().items()
        }

    def sparse_categories(self, min_count: int = 5) -> List[Tuple[str, int, int]]:
        """(node, category, count) for categories observed fewer than ``min_count`` times."""
        out = []
        for nm, counts in self.category_counts().items():
            for c, cnt in enumerate(counts, start=1):
                if cnt < min_count:
                    out.append((nm, c, int(cnt)))
        return out

    def report(self) -> str:
        lines = [
            f"OrdinalData: {self.n_obs} observations x {len(self.node_names)} elements",
            f"nodes: {self.node_names}",
            f"categories per element: {list(self.n_categories)}",
        ]
        if self.dropped_rows:
            lines.append(
                f"missing data: {self.dropped_rows} incomplete rows dropped "
                "(complete-case analysis)"
            )
        sparse = self.sparse_categories()
        if sparse:
            lines.append(
                f"sparse categories (<5 observations): {len(sparse)} "
                "(threshold estimates for these categories will be unstable)"
            )
        for note in self.notes:
            lines.append(f"note: {note}")
        return "\n".join(lines)

    # ------------------------------------------------------------- transforms
    def harmonize(
        self, mapping: Dict[str, Dict[int, int]]
    ) -> "OrdinalData":
        """Return a copy with categories remapped by (monotone) node-specific maps.

        ``mapping`` maps a node name to an ``old code -> new code`` dict. The
        mapping must be strictly order-preserving (see
        :func:`check_monotone_mapping`). Codes absent from the map are an
        error: every observed category must be assigned a new category.
        """
        X = self.X.copy()
        h_new = list(self.n_categories)
        for nm, mp in mapping.items():
            i = self.node_names.index(str(nm))
            olds = sorted(mp.keys())
            news = [mp[o] for o in olds]
            check_monotone_mapping(olds, news)
            observed = set(np.unique(self.X[:, i]).tolist())
            unmapped = observed - set(olds)
            if unmapped:
                raise DataValidationError(
                    f"Node {nm!r}: observed codes {sorted(unmapped)} are absent "
                    "from the mapping."
                )
            lut = np.zeros(int(max(olds)) + 1, dtype=int)
            for o in olds:
                lut[o] = mp[o]
            X[:, i] = lut[self.X[:, i]]
            h_new[i] = int(max(news))
        return OrdinalData(
            X,
            node_names=self.node_names,
            n_categories=tuple(h_new),
            category_labels=self.category_labels,
        )

    def reverse(self, node) -> "OrdinalData":
        """Return a copy with one element reverse-coded (``c -> h_i + 1 - c``).

        Reverse coding changes the direction of the ordered scale and must be
        documented: it flips the sign of every interpretation that involves
        this element's state (interactions, threshold profiles).
        """
        nm = str(node)
        i = self.node_names.index(nm)
        X = self.X.copy()
        X[:, i] = self.n_categories[i] + 1 - X[:, i]
        return OrdinalData(
            X,
            node_names=self.node_names,
            n_categories=self.n_categories,
            category_labels=self.category_labels,
        )

    def to_dataframe(self):
        """Return the data as a pandas DataFrame with node-name columns."""
        import pandas as pd

        return pd.DataFrame(self.X, columns=self.node_names)
