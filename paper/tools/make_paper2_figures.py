"""Schematic figures for the tutorial paper (Paper 2)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
C_BOX = "#d6eaf8"; C_EDGE = "#34495e"; C_HI = "#d5f5e3"; C_ALT = "#fdebd0"

# ---------------------------------------------------- Figure: model families
fig, ax = plt.subplots(figsize=(9.8, 5.6))
ax.set_xlim(0, 10); ax.set_ylim(0, 6.2); ax.axis("off")

def box(x, y, w, h, text, fc=C_BOX, fs=8.0, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.07",
                                fc=fc, ec=C_EDGE, lw=1.1))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs,
            weight="bold" if bold else "normal")

ax.text(5, 5.95, "The nine foundational PNM families (Finnemann et al., 2026) "
       "and the position of the Ordinal Model", ha="center", fontsize=10.5, weight="bold")

box(0.2, 4.35, 2.3, 1.15, "−1/1 Ising\nbipolar states\n{x ∈ −1, +1}", fs=8)
box(2.75, 4.35, 2.3, 1.15, "0/1 Ising\nactivation states\n{x ∈ 0, 1}", fs=8)
box(5.3, 4.35, 2.3, 1.15, "Blume–Capel\nneutral zero state\n{x ∈ −1, 0, 1}", fs=8)
box(7.85, 4.35, 2.0, 1.15, "Potts\nunordered categories\n{x ∈ 1..h}", fs=7.6)
box(3.0, 2.9, 4.0, 1.15, "ORDINAL MODEL\nordered categories, {x ∈ 1..h}\n"
    "Ising-like interaction + Potts-like thresholds", fc=C_HI, fs=9, bold=True)
box(0.2, 1.45, 2.9, 1.1, "Continuous 0/1 Ising\nnonnegative graded values", fs=7.6)
box(3.35, 1.45, 2.9, 1.1, "Continuous −1/1 Ising\nsigned graded values", fs=7.6)
box(6.5, 1.45, 3.3, 1.1, "Continuous Blume–Capel\non R or R+ with neutral region", fs=7.6)
ax.text(5, 0.75, "State space determines the model family; the Ordinal Model is "
       "selected when elements are measured with ordered categories\n"
       "(Likert-type items, graded ratings, ordered intensity codings)",
       ha="center", fontsize=8.6, style="italic", color="#34495e")
ax.annotate("", xy=(4.4, 4.35), xytext=(4.4, 4.05),
            arrowprops=dict(arrowstyle="-|>", color=C_EDGE, lw=1.2))
ax.annotate("", xy=(6.0, 4.35), xytext=(6.0, 4.05),
            arrowprops=dict(arrowstyle="-|>", color=C_EDGE, lw=1.2))
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_p2_model_family.png"), dpi=220, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------- Figure: architecture
fig, ax = plt.subplots(figsize=(9.8, 5.8))
ax.set_xlim(0, 10); ax.set_ylim(0, 6.2); ax.axis("off")
ax.text(5, 5.95, "Architecture of the ordinal-pnm package", ha="center",
        fontsize=10.5, weight="bold")

mods = [
    ("models.py", "OrdinalPNM:\nenergy, Boltzmann,\nconditionals, fields", 0.2, 3.6),
    ("probabilities.py", "exact distribution,\nmarginals, GPCM view", 2.85, 3.6),
    ("simulation.py", "Gibbs & MH samplers,\nfield sweeps, alignment", 5.5, 3.6),
    ("estimation.py", "MPLE (ridge/lasso+EBIC),\nexact MLE, Bayesian", 8.15, 3.6),
    ("preprocessing.py", "OrdinalData:\nvalidation, harmonization", 0.2, 1.6),
    ("diagnostics.py", "R-hat, ESS, TV, bootstrap,\nheld-out scores, AIC/BIC", 2.85, 1.6),
    ("visualization.py", "network, thresholds,\nrecovery, sweeps", 5.5, 1.6),
    ("exceptions.py", "typed error hierarchy", 8.15, 1.6),
]
for name, desc, x, y in mods:
    box(x, y, 1.85, 1.5, name + "\n\n" + desc, fs=6.8)
box(1.6, 0.15, 6.8, 0.95, "tests/ — 80 automated tests: analytic derivatives vs numerical "
    "differentiation, samplers vs exact enumeration, GPCM equivalence, parameter recovery",
    fc="#f4ecf7", fs=7.6)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_p2_architecture.png"), dpi=220, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------- Figure: workflow
fig, ax = plt.subplots(figsize=(10.2, 4.4))
ax.set_xlim(0, 11); ax.set_ylim(0, 4.4); ax.axis("off")
ax.text(5.5, 4.15, "Analysis workflow with ordinal-pnm", ha="center", fontsize=10.5, weight="bold")
steps = [
    "1. Question &\nelements\n(theory)",
    "2. Validate data\n(OrdinalData)",
    "3. Coding &\nidentification\ndecisions",
    "4. Fit\n(MPLE / lasso /\nBayesian)",
    "5. Diagnostics\n(R-hat, ESS,\nstability)",
    "6. Interpret\n(edges, thresholds,\nGPCM view)",
    "7. Validate\n(held-out,\ncomparison)",
    "8. Report\n(coding, seeds,\nuncertainty)",
]
xs = np.linspace(0.15, 9.35, 8)
import numpy as np
for k, s in enumerate(steps):
    box(xs[k], 1.5, 1.3, 1.9, s, fs=6.6, fc=C_HI if k in (0, 7) else C_BOX)
    if k < 7:
        ax.annotate("", xy=(xs[k+1], 2.45), xytext=(xs[k]+1.3, 2.45),
                    arrowprops=dict(arrowstyle="-|>", color=C_EDGE, lw=1.2))
ax.text(5.5, 0.7, "every step is reproducible: seeds, coding conventions, and "
       "identification constraints are explicit inputs", ha="center",
       fontsize=8.4, style="italic", color="#34495e")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_p2_workflow.png"), dpi=220, bbox_inches="tight")
plt.close(fig)
print("Paper-2 figures done")
