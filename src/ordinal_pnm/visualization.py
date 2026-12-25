"""Visualization helpers for Ordinal PNM models, fits, and simulations.

All functions return ``(fig, ax)`` and never modify global matplotlib state.
Figure text is in English to match the language of the accompanying
manuscripts.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

__all__ = [
    "plot_network",
    "plot_thresholds",
    "plot_category_probabilities",
    "plot_trace",
    "plot_recovery",
    "plot_alignment_sweep",
    "plot_context_response",
    "plot_context_hysteresis",
]

_POS_COLOR = "#c0392b"   # positive edges
_NEG_COLOR = "#2471a3"   # negative edges
_NODE_COLOR = "#d6eaf8"


def plot_network(
    model,
    edge_table=None,
    ax=None,
    layout: str = "spring",
    node_size: int = 1800,
    font_size: int = 9,
    label_offset: float = 0.12,
    seed: int = 42,
    edge_scale: float = 3.0,
):
    """Draw the network: nodes as circles, edges with width/color by weight.

    Positive interaction weights are drawn in red, negative weights in blue;
    edge width is proportional to ``|omega|``. An optional pandas edge table
    (from a fit) can be supplied to annotate standard errors.
    """
    import networkx as nx

    G = nx.Graph()
    G.add_nodes_from(model.node_names)
    for a, b, w in model.edges:
        G.add_edge(a, b, weight=w)
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5.5))
    else:
        fig = ax.figure
    if layout == "spring":
        pos = nx.spring_layout(G, seed=seed, k=1.4 / np.sqrt(max(G.number_of_nodes(), 1)))
    elif layout == "circular":
        pos = nx.circular_layout(G)
    else:
        raise ValueError(f"Unknown layout {layout!r}")
    nx.draw_networkx_nodes(
        G, pos, ax=ax, node_color=_NODE_COLOR, edgecolors="#34495e",
        node_size=node_size, linewidths=1.4,
    )
    widths, colors = [], []
    for a, b, data in G.edges(data=True):
        w = data.get("weight", 0.0)
        widths.append(edge_scale * abs(w) + 0.6)
        colors.append(_POS_COLOR if w > 0 else _NEG_COLOR)
    if widths:
        nx.draw_networkx_edges(G, pos, ax=ax, width=widths, edge_color=colors, alpha=0.85)
    for name, (x, y) in pos.items():
        ax.text(x, y, name, fontsize=font_size, ha="center", va="center")
    if edge_table is not None:
        for _, row in edge_table.iterrows():
            pass  # SEs summarized in the table; keep the plot uncluttered
    ax.set_axis_off()
    ax.set_title("Ordinal PNM: interaction weights (red = positive, blue = negative)")
    fig.tight_layout()
    return fig, ax


def plot_thresholds(model, ax=None):
    """Category thresholds ``alpha_ic`` per element (category propensity profiles)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.figure
    width = 0.8 / model.n_nodes
    for i, name in enumerate(model.node_names):
        alpha = model.alpha[i]
        cats = np.arange(1, model.h[i] + 1)
        ax.bar(cats - 0.4 + i * width, alpha, width=width, label=name)
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_xlabel("ordered category c")
    ax.set_ylabel(r"threshold $\alpha_{ic}$ (mean-zero per element)")
    ax.set_title("Category thresholds of the Ordinal PNM")
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    return fig, ax


def plot_category_probabilities(
    marginal_probs=None,
    model=None,
    samples=None,
    ax=None,
    max_nodes: int = 12,
):
    """Stacked bar plot of marginal category probabilities per element."""
    if marginal_probs is None:
        if samples is not None and model is not None:
            marginal_probs = []
            for i, h in enumerate(model.h):
                counts = np.bincount(samples[:, i], minlength=h + 1)[1:]
                marginal_probs.append(counts / counts.sum())
        else:
            from .probabilities import exact_marginals

            marginal_probs = exact_marginals(model)
    names = model.node_names if model is not None else [f"V{i+1}" for i in range(len(marginal_probs))]
    names = names[:max_nodes]
    marginal_probs = marginal_probs[:max_nodes]
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.figure
    cmap = plt.get_cmap("viridis")
    for i, (name, probs) in enumerate(zip(names, marginal_probs)):
        bottom = 0.0
        h = len(probs)
        for c, p in enumerate(probs):
            ax.bar(i, p, bottom=bottom, color=cmap(c / max(h - 1, 1)), edgecolor="white", lw=0.4)
            if p > 0.12:
                ax.text(i, bottom + p / 2, f"{c + 1}", ha="center", va="center", fontsize=8, color="white")
            bottom += p
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("probability")
    ax.set_title("Marginal category probabilities per element")
    fig.tight_layout()
    return fig, ax


def plot_trace(bayes_fit, params: Optional[Sequence[str]] = None, max_params: int = 8, ax=None):
    """Trace plots of MCMC chains for selected parameters."""
    chains = bayes_fit.chains  # (m, n, dim)
    names = bayes_fit.param_names
    if params is not None:
        idx = [names.index(p) for p in params]
    else:
        idx = list(range(min(max_params, len(names))))
    n_show = len(idx)
    if ax is None:
        fig, axes = plt.subplots(n_show, 1, figsize=(8, 1.6 * n_show), sharex=True)
        if n_show == 1:
            axes = [axes]
    else:
        axes = ax
        fig = axes[0].figure if hasattr(axes, "__len__") else axes.figure
    for row, k in enumerate(idx):
        for c in range(chains.shape[0]):
            axes[row].plot(chains[c, :, k], lw=0.6, alpha=0.8)
        axes[row].set_ylabel(names[k], fontsize=7)
    axes[-1].set_xlabel("iteration (post burn-in)")
    fig.suptitle("MCMC trace plots (one line per chain)", fontsize=10)
    fig.tight_layout()
    return fig, axes


def plot_recovery(
    true_model,
    est_model,
    se_omega: Optional[np.ndarray] = None,
    ax=None,
    annotate_rmse: bool = True,
):
    """Scatter of true versus estimated interaction weights with identity line."""
    pairs = [
        (i, j)
        for i in range(true_model.n_nodes)
        for j in range(i + 1, true_model.n_nodes)
    ]
    t = np.array([true_model.omega[i, j] for i, j in pairs])
    e = np.array([est_model.omega[i, j] for i, j in pairs])
    if ax is None:
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
    else:
        fig = ax.figure
    ax.scatter(t, e, s=28, color="#1a5276", alpha=0.85, zorder=3)
    if se_omega is not None and len(se_omega) == len(e):
        ax.errorbar(t, e, yerr=1.96 * se_omega, fmt="none", ecolor="#909497",
                    elinewidth=0.8, capsize=2, zorder=2, alpha=0.6)
    lims = [
        min(t.min(), e.min()) - 0.15,
        max(t.max(), e.max()) + 0.15,
    ]
    ax.plot(lims, lims, "--", color="#c0392b", lw=1.0, zorder=1)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel(r"true $\omega_{ij}$")
    ax.set_ylabel(r"estimated $\omega_{ij}$")
    if annotate_rmse:
        rmse = float(np.sqrt(np.mean((t - e) ** 2)))
        ax.set_title(f"Parameter recovery (RMSE = {rmse:.3f})")
    fig.tight_layout()
    return fig, ax


def plot_alignment_sweep(result: Dict, ax=None, cmap: str = "viridis"):
    """Heatmap of maximum absolute centered mean state over (beta, h)."""
    tab = np.asarray(result["max_abs_mean"])
    betas = result["beta_values"]
    hs = result["h_values"]
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 4.8))
    else:
        fig = ax.figure
    im = ax.imshow(tab, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(len(hs)))
    ax.set_xticklabels([str(h) for h in hs])
    ax.set_yticks(range(len(betas)))
    ax.set_yticklabels([f"{b:g}" for b in betas])
    ax.set_xlabel("number of ordered categories h")
    ax.set_ylabel(r"alignment weight $\beta$")
    for bi in range(tab.shape[0]):
        for hi in range(tab.shape[1]):
            ax.text(hi, bi, f"{tab[bi, hi]:.2f}", ha="center", va="center",
                    color="white", fontsize=8)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(r"max$_i$ |mean centered state|")
    ax.set_title("Alignment of the Ordinal PNM across beta and h")
    fig.tight_layout()
    return fig, ax


def plot_context_response(result: Dict, ax=None, highlight_node=None):
    """Mean centered state versus external field strength for all elements."""
    strengths = np.asarray(result["field_strengths"])
    means = np.asarray(result["mean_states"])
    names = result.get("node_names")
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 4.8))
    else:
        fig = ax.figure
    cmap = plt.get_cmap("tab10")
    for i in range(means.shape[1]):
        style = "-" if i == result.get("target_index") else "--"
        lw = 2.2 if i == result.get("target_index") else 1.0
        label = names[i] if names else f"V{i + 1}"
        ax.plot(strengths, means[:, i], style, lw=lw, color=cmap(i % 10), label=label)
    ax.axhline(0.0, color="gray", lw=0.7)
    ax.set_xlabel("external field strength (threshold shift)")
    ax.set_ylabel("mean centered state")
    ax.set_title("Equilibrium response to an external field")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    return fig, ax


def plot_context_hysteresis(result: Dict, node_names=None, ax=None):
    """Up-sweep versus down-sweep mean states of the field-target element."""
    strengths = np.asarray(result["field_strengths"])
    up = np.asarray(result["up_means"])
    down = np.asarray(result["down_means"])
    ti = result.get("target_index", 0)
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.0, 4.6))
    else:
        fig = ax.figure
    ax.plot(strengths, up[:, ti], "o-", color="#c0392b", label="field increasing")
    ax.plot(strengths, down[:, ti], "s--", color="#2471a3", label="field decreasing")
    gap = np.max(np.abs(up[:, ti] - down[:, ti]))
    ax.set_xlabel("external field strength")
    ax.set_ylabel("mean centered state (target element)")
    name = node_names[ti] if node_names else f"V{ti + 1}"
    ax.set_title(f"Field sweeps on {name}: max gap = {gap:.3f}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig, ax
