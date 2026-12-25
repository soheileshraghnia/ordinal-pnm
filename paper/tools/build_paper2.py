"""Build the tutorial manuscript (Paper 2) as a .docx file.

'A Python Tutorial for Ordinal Probabilistic Network Models:
Implementation, Estimation, and Interpretation for Psychological Research'

All numerical results come from the archived validation study
(paper/results/validation_results.json) and all code blocks use the actual
ordinal-pnm 0.1.1 API.
"""
import json
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

from docx_helpers import (  # noqa: E402
    add_equation, body, bullets, code_block, figure, h1, h2, h3, omath, r,
    sub, subsup, sup, setup_document, table, title_page, keywords, nary, d,
    frac, rich_text,
)
import ordinal_pnm as op  # noqa: E402

FIG = os.path.join(HERE, "..", "figures")
V = json.load(open(os.path.join(HERE, "..", "results", "validation_results.json")))

doc = setup_document()

# ===========================================================================
# TITLE PAGE
# ===========================================================================
title_page(
    doc,
    "A Python Tutorial for Ordinal Probabilistic Network Models: "
    "Implementation, Estimation, and Interpretation for Psychological Research",
    authors="",
    affiliation="",
    corresponding="",
    note=None,
)

# ===========================================================================
# ABSTRACT
# ===========================================================================
h1(doc, "Abstract")
body(doc, text=(
    "Psychologists increasingly measure constructs with ordered categories — "
    "Likert items, graded symptom ratings, and ordered intensity codes — yet "
    "many formal psychological network models assume binary or continuous "
    "variables. This tutorial introduces the Ordinal Probabilistic Network "
    "Model (Ordinal PNM), from Finnemann et al.'s (2026) nine-family taxonomy, "
    "building on Marsman et al.'s (2025) ordinal Markov random field. It "
    "develops the model's identification, Ising-like interactions, Potts-like "
    "thresholds, Boltzmann distribution, and conditional distribution's "
    "generalized partial-credit form. It then presents ordinal-pnm, an "
    "open-source Python package implementing penalized pseudo-likelihood, "
    "exact maximum likelihood for small networks, Bayesian pseudo-posterior "
    "estimation, Gibbs and Metropolis–Hastings samplers, diagnostics, and "
    "visualization. A step-by-step workflow uses synthetic daily coping and "
    "emotion data, followed by a motivating case study of momentary religious "
    "and spiritual states. In archived synthetic checks, analytic derivatives "
    "matched numerical differentiation; the largest observed total-variation "
    "distance between sampled and exact configuration distributions was .03122; "
    "interaction RMSE fell from .136 at n = 250 to .037 at n = 4,000; and exact "
    "and pseudo-likelihood edge estimates differed by at most .000241 in tested "
    "small networks. These finite synthetic checks do not guarantee estimator "
    "performance or confidence-interval coverage. Practical recommendations "
    "address coding, sparse categories, separation, and reporting."
))
keywords(doc, ["probabilistic network models", "ordinal data", "network psychometrics",
               "Python", "tutorial", "open-source software"])

# ===========================================================================
# 1. INTRODUCTION
# ===========================================================================
h1(doc, "1. Introduction")
body(doc, text=(
    "Ordered categorical responses are everywhere in psychological research. "
    "Symptom inventories, attitude items, quality-of-life scales, and "
    "experience-sampling prompts typically ask participants to choose among "
    "ordered categories: not at all, a little, moderately, very, extremely. The "
    "order of these categories is meaningful, but the distances between them "
    "are not: nothing in the measurement model guarantees that the psychological "
    "difference between \"a little\" and \"moderately\" equals the difference "
    "between \"moderately\" and \"very.\" Any formal model for such data must "
    "respect this measurement level."
))
body(doc, text=(
    "Network approaches have become a prominent way to formalize psychological "
    "systems as sets of interacting elements (Borsboom et al., 2021). In their "
    "descriptive form, network analyses estimate conditional associations "
    "between variables — for example, with Ising models for binary data or "
    "Gaussian graphical models for continuous data. A newer development goes "
    "further: probabilistic network models (PNMs) imported from statistical "
    "mechanics can serve as formal theory-construction tools, whose implied "
    "phenomena — alignment, multiple equilibria, sudden transitions — can be "
    "derived mathematically and tested empirically (Finnemann et al., 2026). "
    "This theory-construction methodology requires that researchers choose a "
    "base model whose state space matches their variables. For binary "
    "oppositions the Ising model applies; for a distinguished neutral state "
    "the Blume–Capel model; for unordered categories the Potts model. For "
    "ordered categories — the most common case in psychological measurement — "
    "the appropriate base model is the Ordinal Model, formulated for "
    "psychometrics by Marsman, van den Bergh, and Haslbeck (2025) and included "
    "in the taxonomy of Finnemann et al. (2026)."
))
body(doc, text=(
    "Although software exists for estimating ordinal Markov random fields in R "
    "(bgms; Marsman & Haslbeck, 2023, building on Marsman et al., 2025), we are "
    "not aware of a general-purpose Python implementation that supports the full "
    "theory-construction workflow: specifying a model, deriving its exact "
    "properties for small networks, simulating its dynamics, estimating it "
    "from data with uncertainty, and validating the machinery itself. This "
    "tutorial fills that gap. It introduces the ordinal-pnm package and, more "
    "importantly, teaches the modeling decisions that surround the software: "
    "what the parameters mean, what is identified, which coding conventions "
    "change interpretation, and how to report results responsibly."
))
body(doc, text=(
    "Why not simply dichotomize the responses and use the mature Ising "
    "ecosystem, or treat them as continuous and use Gaussian graphical "
    "models? Both moves are common, and both pay a price that matters for "
    "theory construction. Dichotomizing discards the graded information in "
    "the responses — the difference between mild and severe worry, or "
    "between occasional and constant prayer — precisely the variation that "
    "momentary-assessment designs exist to capture, and it changes the "
    "implied phenomena: alignment dynamics, and the conditions under which "
    "they appear, depend on the number of states per element, so a "
    "dichotomized model can misrepresent the dynamics of the graded system "
    "it stands in for (Finnemann et al., 2026). Treating ordinal codes as "
    "continuous imposes metric assumptions — equal spacing of categories — "
    "that the measurement level does not license, and network results then "
    "inherit those assumptions invisibly. The Ordinal Model keeps the "
    "measurement level honest: it uses the order of the categories and "
    "nothing more."
))
body(doc, text=(
    "The tutorial makes four contributions. First, a self-contained "
    "mathematical development of the Ordinal PNM with explicit identification "
    "constraints and its bridge to item response theory. Second, an open-source "
    "Python package implementing the model with three estimators, validated "
    "samplers, and diagnostics. Third, a step-by-step empirical workflow, "
    "demonstrated on a synthetic daily coping and emotion data set that "
    "generalizes to any domain with ordinal variables. Fourth, a transparent "
    "validation study of the software itself, so that researchers can judge "
    "what the machinery can and cannot recover. The audience is the working "
    "psychological researcher: no background in statistical mechanics is "
    "assumed, and every equation is accompanied by an implementation."
))
body(doc, text=(
    "The remainder of the tutorial proceeds as follows. Section 2 develops the "
    "theoretical background and the model's relation to other PNM families and "
    "to item response theory. Section 3 gives the complete model specification "
    "and identification analysis. Section 4 describes the package. Section 5 "
    "walks through the analysis workflow on the worked example. Section 6 "
    "reports the software validation study. Section 7 presents the motivating "
    "case study on momentary religious and spiritual states. Section 8 collects "
    "practical recommendations and troubleshooting, Section 9 the limitations, "
    "and Section 10 availability and reproducibility details."
))

# ===========================================================================
# 2. THEORETICAL BACKGROUND
# ===========================================================================
h1(doc, "2. Theoretical Background")
h2(doc, "2.1 Probabilistic network models and the nine-family taxonomy")
body(doc, text=(
    "A probabilistic network model represents a system of N elements whose "
    "joint states follow a probability distribution built from pairwise "
    "interactions. The canonical construction assigns each configuration x an "
    "energy H(x) — lower energy meaning a more stable or plausible "
    "configuration — and distributes probability over configurations by the "
    "Boltzmann distribution. Interacting elements with aligned states "
    "contribute lower energy, so the degree of alignment in the system is "
    "governed by the strength of the interactions and by an alignment weight "
    "that scales how strongly energy differences translate into probability "
    "differences. Finnemann et al. (2026) organize the resulting model space "
    "into nine foundational families according to the representation of the "
    "elements: the −1/1 and 0/1 Ising models (bipolar and activation states), "
    "the Blume–Capel model (a distinguished neutral zero state), the Potts "
    "model (unordered categories), the Ordinal Model (ordered categories), and "
    "four continuous variants. Figure 1 summarizes the taxonomy. Choosing "
    "among them is the first theory-construction decision, and it is driven by "
    "the measurement level of the elements."
))
figure(doc, os.path.join(FIG, "fig_p2_model_family.png"), 6.4,
       cap="The nine foundational PNM families of Finnemann et al. (2026) and "
           "the position of the Ordinal Model (highlighted). The families differ "
           "in the representation of the elements; the Ordinal Model applies "
           "when elements are measured with ordered categories.", number=1)
body(doc, text=(
    "The Boltzmann construction rewards a paragraph of intuition, because "
    "it is the engine behind every result in this tutorial. Think of the "
    "energy H(x) as a landscape over the discrete space of joint "
    "configurations: valleys are coherent, mutually reinforcing states "
    "(high awareness with high gratitude and frequent prayer, in the case "
    "study below), ridges are incoherent ones. The alignment weight β is "
    "the steepness with which probability concentrates in the valleys: at "
    "β = 0 the system wanders uniformly over the landscape, and as β grows "
    "it spends its time in the deepest valleys. Interactions reshape the "
    "landscape — each edge carves a valley along the configurations in "
    "which the connected elements' intensities agree, or a ridge along "
    "those in which they conflict — and thresholds tilt the terrain "
    "element by element, category by category. Everything the model "
    "implies, from marginal distributions to regime changes, is a property "
    "of this landscape and of β. The partition function Z, the sum of "
    "e^{−βH} over all configurations, is the bookkeeping that turns "
    "relative depths into probabilities; it is also the reason exact "
    "computation explodes with network size, and therefore the reason this "
    "tutorial develops conditional distributions (which need no Z) for "
    "estimation and simulation."
))
h2(doc, "2.2 The Ordinal Model in brief")
body(doc, text=(
    "The Ordinal Model gives each element an ordered state space "
    "x_i ∈ {1, …, h_i}, combines an Ising-like interaction — the product of "
    "the elements' ordered values — with Potts-like category thresholds that "
    "switch on for the category an element currently occupies, and places the "
    "resulting energy in a Boltzmann distribution. Two features distinguish it "
    "from its neighbors in the taxonomy. Unlike the Potts model, the "
    "interaction uses the order of the categories, so configurations in which "
    "connected elements occupy nearby ranks are favored over configurations "
    "that merely match exactly. Unlike the Blume–Capel model, there is no "
    "quadratically penalized neutral state: a middle response category is an "
    "ordinary rank, not a structurally distinct condition of suspension. "
    "These are modeling commitments, not conveniences — a middle category "
    "that is substantively different from moderate endorsement (for example, "
    "\"no awareness of God\" versus \"moderate awareness\") calls for the "
    "Blume–Capel extension, and a measure whose categories are unordered "
    "calls for the Potts model (Finnemann et al., 2026)."
))
body(doc, text=(
    "What kinds of explanations can such a model support? Three classes of "
    "implied phenomena follow from the formalism and recur throughout the "
    "PNM literature. Alignment: with positive interactions, elements that "
    "influence one another tend to occupy states of matching intensity, so "
    "the system develops coherent configurations — the formal counterpart "
    "of the coherence that attitude researchers ascribe to belief systems "
    "and that clinicians observe in syndromes. Context sensitivity: "
    "external fields shift the category propensities of individual "
    "elements, and the interactions propagate those shifts, so contexts "
    "leave network-visible traces without being elements themselves. "
    "Regime changes: as coupling or alignment weight grows, the "
    "distribution of configurations can reorganize abruptly — the analogue "
    "of phase transitions — although whether a given psychological system "
    "displays such transitions is an empirical question, not a property to "
    "be presumed. For the Ordinal Model specifically, Finnemann et al. "
    "(2026) showed by simulation that alignment is undermined jointly by "
    "weak coupling and many categories, a result the package reproduces "
    "(Section 6.4). None of these phenomena requires a mean-field "
    "approximation to state; all of them require one to derive quantitatively "
    "— and for the Ordinal Model that derivation is still an open problem, "
    "which is why simulation carries the explanatory weight in this "
    "tutorial."
))
h2(doc, "2.3 The psychometric bridge")
body(doc, text=(
    "The Ordinal Model has an exact item-response-theoretic reading. As we "
    "derive in Section 3, the conditional distribution of one element given "
    "the others is a generalized partial credit model (GPCM; Muraki, 1992) in "
    "which the person ability is replaced by a network score — a weighted sum "
    "of the element's neighbors. This bridge, identified by Marsman et al. "
    "(2025), mirrors the classical result that the Ising model's conditionals "
    "are logistic models (Marsman et al., 2018), and it has three practical "
    "consequences. First, estimation can proceed through the conditionals "
    "(pseudo-likelihood), which is tractable. Second, the category thresholds "
    "inherit the interpretation of polytomous IRT intercepts: relative "
    "propensities of the categories, identified only up to within-element "
    "differences. Third, familiar IRT pathologies — sparse categories, "
    "extreme response styles, quasi-separation — reappear here and must be "
    "monitored. Table 1 summarizes the correspondence."
))
table(doc,
      ["PNM family", "State space", "Interaction term", "Psychometric counterpart",
       "Estimation software"],
      [
          ["−1/1 Ising", "{−1, +1}", "ω_ij x_i x_j", "logistic IRT (bipolar)",
           "IsingFit, mgm, easybgm"],
          ["0/1 Ising", "{0, 1}", "ω_ij x_i x_j", "logistic IRT (unipolar)",
           "IsingFit, mgm"],
          ["Blume–Capel", "{−1, 0, +1}", "ω_ij x_i x_j + δ x_i²",
           "multistate / IRT trees", "bgms"],
          ["Potts", "{1, …, h} unordered", "ω_ij I(x_i = x_j)",
           "nominal response model", "mgm (restricted)"],
          ["Ordinal", "{1, …, h} ordered", "ω_ij x_i x_j",
           "generalized partial credit", "bgms (R); ordinal-pnm (Python)"],
          ["Continuous variants", "bounded intervals", "ω_ij x_i x_j",
           "Gaussian graphical models", "psychonetrics"],
      ],
      cap="The discrete PNM families and their psychometric counterparts "
          "(after Finnemann et al., 2026; Marsman et al., 2025). This tutorial "
          "implements the Ordinal family.", number=1, font_size=8.0)
h2(doc, "2.4 What an Ordinal PNM is not")
body(doc, text=(
    "Because a mature Blume–Capel ecosystem exists in network psychometrics, "
    "it is worth stating explicitly what does not transfer. The Ordinal Model "
    "has no quadratic cost term, no zero–zero coordination mechanism, and no "
    "developed mean-field approximation — Finnemann et al. (2026) list the "
    "ordinal mean-field as an open problem, and the related general-spin "
    "mean-field theory (Waldorp et al., 2025) does not automatically apply. "
    "Consequently, analyses of ordinal systems rely on simulation rather than "
    "analytical mean-field equations, and claims about bistability or "
    "hysteresis must be demonstrated, not presumed. Software written for the "
    "Blume–Capel model — including estimators built around its parameterization "
    "— cannot be re-labeled for the Ordinal Model; the likelihoods differ. The "
    "ordinal-pnm package was written from the ordinal formulation directly, "
    "and its test suite enforces the distinction."
))

# ===========================================================================
# 3. MODEL SPECIFICATION AND IDENTIFICATION
# ===========================================================================
h1(doc, "3. Model Specification and Identification")
h2(doc, "3.1 State space")
body(doc, text="Each element i of a network of N elements carries an ordered state:")
add_equation(doc, omath(
    sub(r("x"), r("i")), r(" ∈ "),
    d(r("1, …, ") + sub(r("h"), r("i")), "{", "}")
), number="1")
body(doc, text=(
    "where h_i is the number of ordered categories of element i. The order is "
    "meaningful; the distances are not. Nevertheless, the numerical interaction "
    "function must be specified. Arbitrary strictly increasing nonlinear "
    "relabelings do not generally preserve this pairwise-product model or its "
    "implied probabilities; coding is therefore a substantive specification "
    "choice, revisited below."
))
h2(doc, "3.2 Energy function")
body(doc, text=(
    "Following the ordinal formulation of Finnemann et al. (2026, Equation 12), "
    "itself based on Marsman et al. (2025), the energy of a configuration is"
))
add_equation(doc, omath(
    r("H"), r("("), r("x"), r(")"), r(" = −J "),
    nary("∑", r("⟨i,j⟩"), r(""), sub(r("ω"), r("ij"))),
    r("v_i("), sub(r("x"), r("i")), r(") "),
    r("v_j("), sub(r("x"), r("j")), r(")"), r(" − "),
    nary("∑", r("i"), r(""),
         nary("∑", r("c=1"), sub(r("h"), r("i")), sub(r("α"), r("ic")))),
    r(" "), r("I"), d(r("") + sub(r("x"), r("i")) + r(" = c"))
), number="2")
body(doc, text=(
    "The first term is a bilinear pairwise interaction on the numeric scores "
    "v(x_i) and v(x_j). Its interpretation depends on the chosen coding: with "
    "centered scores, a positive weight favors same-sign deviations from the "
    "scale midpoint, whereas with raw positive codes a positive weight rewards "
    "larger numeric products and does not simply distinguish agreement from "
    "disagreement. The second term is Potts-like: a category-specific threshold "
    "α_ic is active exactly when element i occupies category c, so the "
    "thresholds act as relative category propensities. The interaction weights "
    "are symmetric (ω_ij = ω_ji), so the model represents undirected conditional "
    "dependence, not directed causation. An optional multiplier J scales the "
    "interaction term separately from the thresholds; it is a theoretical "
    "device rather than a separately estimable quantity, as Section 3.5 explains."
))
body(doc, text=(
    "A two-element example makes the machinery concrete. Take two elements "
    "with h = 3 categories each, a single interaction ω = .4, and thresholds "
    "α_1 = (.3, 0, −.3) for both. Using raw codes v(c)=c, the energy is "
    "H(x) = −ω x_1 x_2 − Σ_i α_{i,x_i}. Thus H(1,1) = −.4 −.3 −.3 = −1.0; "
    "H(1,3) = −1.2 −.3 +.3 = −1.2; and H(3,3) = −3.6 +.3 +.3 = −3.0. "
    "With β = 1, the joint-high configuration is exp(2) ≈ 7.39 times as "
    "probable as joint-low. The mixed (1,3) state has lower energy than "
    "(1,1) under raw coding because its numeric product is larger; raw coding "
    "must not be described as a pure agreement preference. Centered coding "
    "changes the interaction geometry and yields the more familiar "
    "same-side/opposite-side interpretation. The package computes such tables "
    "exactly (exact_distribution) for any small network, and we encourage "
    "readers to inspect them for their own specifications before fitting "
    "anything: the geometry of the energy surface is the theory."
))
h2(doc, "3.3 Equilibrium distribution")
body(doc, text="Configurations follow the Boltzmann distribution")
add_equation(doc, omath(
    r("P"), r("("), r("X"), r(" = x"), r(")"), r(" = "),
    frac(sup(r("e"), r("−βH(x)")), r("Z"))
), number="3")
add_equation(doc, omath(
    r("Z"), r(" = "),
    nary("∑", r("x ∈ Ω"), r(""), sup(r("e"), r("−βH(x)")))
), number="4")
body(doc, text=(
    "with the partition function Z summing over all configurations in Ω — "
    "there are the product of the h_i of them — and the alignment weight β ≥ 0 "
    "scaling how strongly energy differences shape probabilities. At β = 0 the "
    "distribution is uniform; as β grows, low-energy configurations dominate. "
    "In the attitude literature β has been interpreted as attention, and in "
    " depression research the interaction scale has been interpreted as "
    "connectivity; such interpretations require their own measurement "
    "arguments (Finnemann et al., 2026)."
))
h2(doc, "3.4 The conditional distribution and its GPCM form")
body(doc, text=(
    "Collecting the terms of the Boltzmann distribution that involve x_i "
    "yields the exact conditional of one element given the rest:"
))
add_equation(doc, omath(
    r("P"), d(r("") + sub(r("x"), r("i")) + r(" = c ∣ ") + sub(r("x"), r("−i"))),
    r(" = "),
    frac(
        r("exp") + d(r("β") + r("(") + r("J ") + sub(r("v"), r("i")) + d(r("c")) + r(" ") + sub(r("s"), r("i")) + r(" + ") + sub(r("α"), r("ic")) + r(")")),
        nary("∑", r("d=1"), sub(r("h"), r("i")),
             r("exp") + d(r("β") + r("(") + r("J ") + sub(r("v"), r("i")) + d(r("d")) + r(" ") + sub(r("s"), r("i")) + r(" + ") + sub(r("α"), r("id")) + r(")")))
)), number="5")
rich_p = doc.add_paragraph(); rich_p.alignment = 3
from docx_helpers import rich_text
rich_text(rich_p, [
    ("t", "with the network score "),
    ("m", omath(sub(r("s"), r("i")) + r(" = ") + nary("∑", r("j≠i"), r(""), sub(r("ω"), r("ij")) + sub(r("v"), r("j")) + d(sub(r("x"), r("j")))))),
    ("t", ". Under the estimation convention β = J = 1, Equation 5 reduces to a "
          "generalized partial credit model (Muraki, 1992)"),
])
add_equation(doc, omath(
    r("P"), d(r("") + sub(r("x"), r("i")) + r(" = c ∣ ") + sub(r("x"), r("−i"))),
    r(" ∝ exp"), d(sub(r("v"), r("i")) + d(r("c")) + r(" ") + sub(r("s"), r("i")) + r(" + ") + sub(r("α"), r("ic")))
), number="6")
body(doc, text=(
    "whose \"person\" parameter is the network score. Equation 5 is also the "
    "Glauber update rule used for simulation, and its logarithm summed over "
    "observations and elements is the pseudo-likelihood used for estimation — "
    "one formula driving dynamics, estimation, and interpretation. External "
    "contextual influences enter as shifts of the thresholds: replacing α_ic "
    "by α_ic + field shift changes the relative propensity of the categories "
    "without touching the interactions, which is how time of day, calendar "
    "effects, or experimental conditions are represented."
))
h2(doc, "3.5 Identification")
body(doc, text=(
    "Three identification and interpretation constraints discipline the model. "
    "First, threshold shift: "
    "adding a constant to all thresholds of an element leaves every "
    "conditional unchanged, so only within-element differences α_ic − α_id "
    "are identified; the canonical convention is Σ_c α_ic = 0. Second, scale "
    "confounding: the likelihood depends only on the products βJ (interactions) "
    "and β (thresholds), so β, J, and the overall parameter scale cannot be "
    "separated from single-group data; estimation fixes β = J = 1 and absorbs "
    "scale into the parameters. Third, coding: monotone rescalings of the "
    "category codes change the numerical meaning of the interaction weights. "
    "In the raw coding v(c) = c, all codes are positive, so a negative "
    "interaction pulls both elements toward low categories — it does not mean "
    "\"opposite extremes.\" Because ordinal distances are undefined, alternative "
    "codings can be investigated, but a nonlinear monotone recoding generally "
    "changes implied probabilities under this pairwise-product interaction; it "
    "is not an invariance transformation. The centered coding "
    "v(c) = 2(c−1)/(h−1) − 1 maps categories onto [−1, 1] and gives "
    "the familiar signed interpretation. The coding is an explicit, reported "
    "analysis decision, and Section 5 treats it as such. Table 2 summarizes "
    "the constraints."
))
table(doc,
      ["Constraint", "Consequence", "Package convention"],
      [
          ["Threshold shift invariance", "only α_ic − α_id identified",
           "Σ_c α_ic = 0 (canonicalize)"],
          ["β / J scale confounding", "β and J not separately estimable",
           "β = J = 1 in all estimators"],
          ["Coding dependence", "ω not comparable across codings",
           "coding argument ('raw' or 'centered'); report it"],
          ["Sparsity", "thresholds of rare categories weakly identified",
           "OrdinalData.sparse_categories() flags them"],
      ],
      cap="Identification constraints of the Ordinal PNM and the conventions "
          "used by ordinal-pnm.", number=2, font_size=8.5)

# ===========================================================================
# 4. THE PACKAGE
# ===========================================================================
h1(doc, "4. The ordinal-pnm Package")
h2(doc, "4.1 Installation")
code_block(doc, """# Extract the supplied ordinal-pnm-0.1.1 source archive, then install from its project root.
python -m pip install .            # or: pip install -e ".[dev]" for the test suite
pytest                      # 80 tests""", caption="Installing ordinal-pnm.")
body(doc, text=(
    "The package requires Python ≥ 3.9 with NumPy, SciPy, pandas, NetworkX, "
    "and Matplotlib, and installs from source. It has no compiled "
    "dependencies, which keeps installation deterministic across platforms."
))
h2(doc, "4.2 Architecture")
body(doc, text=(
    "Figure 2 shows the module layout. The design separates the mathematical "
    "core (models, exact probabilities, simulation) from the statistical "
    "machinery (estimation, diagnostics) and the user-facing layers "
    "(preprocessing, visualization). Every public function maps to a specific "
    "equation of Section 3, and the mapping is documented in the package "
    "docs/model_specification.md — a deliberate safeguard against the "
    "manuscript and the code drifting apart."
))
figure(doc, os.path.join(FIG, "fig_p2_architecture.png"), 6.3,
       cap="Architecture of ordinal-pnm. The mathematical core implements the "
           "equations of Section 3; the estimation layer implements the three "
           "estimators; preprocessing and visualization support the analysis "
           "workflow; and the test suite enforces mathematical fidelity "
           "(derivatives, stationarity, recovery).", number=2)
h2(doc, "4.3 The three estimators")
table(doc,
      ["Estimator", "Objective", "Solver", "Uncertainty", "Use case"],
      [
          ["fit_mple (ridge)", "pseudo-likelihood − λΣω²",
           "trust-region Newton (analytic Hessian)", "Wald SEs",
           "default estimation"],
          ["fit_mple (lasso, EBIC)", "pseudo-likelihood − λΣ|ω|",
           "accelerated proximal gradient; λ path by EBIC",
           "selection + refit", "edge selection"],
          ["fit_exact_mle", "exact likelihood", "Newton with exact gradients",
           "Wald SEs", "small networks; reference"],
          ["fit_bayes", "pseudo-posterior, Cauchy priors",
           "Laplace-preconditioned MH", "pseudo-posterior summaries",
           "uncertainty, small samples"],
      ],
      cap="The estimator family implemented in ordinal-pnm. All fix β = J = 1 "
          "and use canonical mean-zero thresholds.", number=3, font_size=8.0)
body(doc, text=(
    "Two implementation choices deserve explanation because they were forced "
    "by the mathematics. First, the pseudo-likelihood of this model is "
    "routinely ill-conditioned — condition numbers near 10⁴ arise from the "
    "different curvatures of the interaction and threshold blocks — so the "
    "estimators use trust-region Newton steps with the analytic Hessian "
    "rather than quasi-Newton methods, which stall on flat directions. "
    "Second, the lasso is solved by monotone accelerated proximal gradient. "
    "The smooth negative pseudo-likelihood is normalized by the number of "
    "conditional observations, backtracking selects a local Lipschitz constant, "
    "and soft-thresholding is applied only to edge weights. Convergence is "
    "checked from the proximal-gradient KKT residual; non-converged fits must "
    "not be treated as certified optima. The Bayesian sampler locates "
    "the pseudo-posterior mode by "
    "Newton iteration, forms a Laplace approximation, and runs "
    "Metropolis–Hastings chains that alternate covariance-preconditioned "
    "symmetric random-walk proposals with independence draws from the Laplace "
    "approximation. The independence moves include the Hastings correction "
    "q(current)/q(proposed); both transition types preserve the target "
    "pseudo-posterior."
))

# ===========================================================================
# 5. STEP-BY-STEP TUTORIAL
# ===========================================================================
h1(doc, "5. Step-by-Step Tutorial: A Daily Coping and Emotion Network")
h2(doc, "5.0 Data requirements")
body(doc, text=(
    "Before the walkthrough, the data conditions under which an Ordinal PNM "
    "analysis is meaningful. The model is identified from the conditionals "
    "of Equation 5, so what matters is the number of occasions on which the "
    "candidate elements are observed together, not the number of "
    "participants alone. Once-daily diaries resolve contemporaneous daily "
    "networks; within-day processes require multiple prompts per day; and "
    "planned-missingness designs that rotate item subsets — attractive for "
    "burden reduction — directly thin the co-occurrence count and must be "
    "planned against the identification needs. The recovery table of "
    "Section 6 gives concrete anchors for the resulting sample-size "
    "calculus: with six elements and five categories, edge RMSE falls from "
    ".136 at 250 joint observations to .037 at 4,000. In the single synthetic "
    "realization used at each sample size, 11–15 of 15 nominal 95% Wald "
    "intervals contained the corresponding true edge; this is a descriptive "
    "count, not an estimate of repeated-sampling coverage. Category counts "
    "matter as much as row counts: a five-point scale whose top category "
    "is observed twice leaves a threshold unidentified at any sample size. "
    "Finally, the model treats observations as draws from an equilibrium "
    "distribution — repeated occasions are the unit of analysis, and the "
    "design must justify conditional exchangeability or reinterpret the "
    "estimand accordingly."
))
body(doc, text=(
    "This section walks through a complete analysis. The running example "
    "concerns six daily-measured states, each rated on a five-point ordered "
    "scale: workload, worry, sleep quality, fatigue, positive affect, and "
    "negative affect. The data are synthetic — generated from a known Ordinal "
    "PNM so that the recovery can be judged — and the generation code is part "
    "of the example, so nothing is hidden. Figure 3 shows the workflow; each "
    "step below corresponds to a runnable code block."
))
figure(doc, os.path.join(FIG, "fig_p2_workflow.png"), 6.4,
       cap="The analysis workflow. Steps 1–3 are theory and data decisions; "
           "steps 4–7 are estimation and checking; step 8 is reporting. All "
           "steps are reproducible through explicit seeds and coding "
           "conventions.", number=3)
h2(doc, "Step 1. Articulate the question and choose the elements")
body(doc, text=(
    "An Ordinal PNM is appropriate when (a) the elements are measured with "
    "ordered categories, (b) the ordering is defensible, and (c) theory "
    "allows the elements' states to be interdependent. The coping example "
    "posits that daily worry is associated with same-day sleep quality and "
    "negative affect, that sleep quality is associated with fatigue and "
    "positive affect, and that workload contributes to worry and negative "
    "affect — contemporaneous conditional dependencies, not causal claims. "
    "Writing this down before fitting is not ceremony: the node set defines "
    "the estimand, and post hoc node selection is the ordinal analogue of "
    "garden-of-forking-paths analysis."
))
h2(doc, "Step 2. Simulate or load the data, and validate it")
code_block(doc, """import numpy as np
import pandas as pd
import ordinal_pnm as op

# --- the true (synthetic) model, with the centered coding ---------------
names = ["workload", "worry", "sleep_quality", "fatigue",
         "positive_affect", "negative_affect"]
omega = np.zeros((6, 6))
for i, j, w in [(0, 1, 0.5), (0, 5, 0.25), (1, 2, -0.45), (1, 5, 0.5),
                (2, 3, -0.5), (2, 4, 0.3), (3, 5, 0.4), (4, 5, -0.4)]:
    omega[i, j] = omega[j, i] = w
true_model = op.OrdinalPNM(names, 5, omega=omega,
                           thresholds=[0.35, 0.1, -0.1, -0.3, 0.1] * 6,
                           coding="centered")

# --- simulate equilibrium "observations" ---------------------------------
X = op.simulate_data(true_model, n_obs=1000, seed=66,
                     burn_in=1000, thin=10)
df = pd.DataFrame(X, columns=names)""", caption="Generating the synthetic "
    "worked-example data (examples run against ordinal-pnm 0.1.1).")
code_block(doc, """data = op.OrdinalData(df, n_categories=5)
print(data.report())
print(data.sparse_categories(min_count=5))""", caption="Validating the data.")
body(doc, text=(
    "OrdinalData validates that the codes are integers within 1..h, reports "
    "dropped incomplete rows (complete-case analysis), category counts, and "
    "sparse categories. Categories observed a handful of times have weakly "
    "identified thresholds — an IRT pathology inherited through the GPCM "
    "bridge — and should be merged (adjacent categories only, order "
    "preserved) or augmented with more data:"
))
code_block(doc, """# merging adjacent categories is allowed; reordering is not
merged = data.harmonize({"worry": {1: 1, 2: 1, 3: 2, 4: 3, 5: 3}})
# reverse coding must be an explicit, documented decision
reversed_ = data.reverse("sleep_quality")""", caption="Harmonization and "
    "reverse coding.")
h2(doc, "Step 3. Fix the coding and identification conventions")
body(doc, text=(
    "Because the theory includes negative dependencies (worry and sleep "
    "quality moving in opposite directions), the centered coding is the "
    "appropriate default for this example; under the raw coding a negative "
    "edge would instead pull both elements toward low categories. The coding "
    "is passed to every estimator and recorded in the saved model. "
    "Identification decisions are fixed by the package (β = J = 1; mean-zero "
    "thresholds) and should be stated in the report."
))
h2(doc, "Step 4. Fit the model")
code_block(doc, """fit = op.fit_mple(df, penalty="lasso", lambda_=None,
                  refit_selected=True, coding="centered")
print(fit.summary())
print(fit.edge_table())        # estimates, SEs, z-values
print(fit.threshold_table())   # canonical thresholds with SEs""", caption=(
    "Fitting with the EBIC-lasso and an unpenalized refit on the selected "
    "edges."))
body(doc, text=(
    "With lambda_=None, the lasso penalty is selected along a path by the "
    "extended BIC computed on the pseudo-likelihood — the ordinal analogue "
    "of the eLasso procedure for the Ising model (van Borkulo et al., 2014) — "
    "and refit_selected=True refits without penalty on the retained edges. "
    "For this data set the procedure retained exactly the eight edges of the "
    "generating model with correct signs (edge RMSE = .064). A ridge fit "
    "(penalty='ridge', lambda_=1) is the default when selection is not "
    "desired. Figure 4 shows the estimated network."
))
figure(doc, os.path.join(FIG, "fig_coping_network.png"), 5.9,
       cap="The estimated coping/emotion network for the worked example "
           "(synthetic data; EBIC-lasso with refit; centered coding). Red "
           "edges are positive, blue edges negative; width is proportional "
           "to |ω|. Edge signs are interpretable as alignment versus "
           "opposition under the centered coding.", number=4)
body(doc, text=(
    "Reading the edge table requires the identification discipline of "
    "Section 3.5. In the worked example, the estimated worry–sleep quality "
    "edge is −.62 (true −.45) with a standard error of roughly .07: under "
    "the centered coding, worry one unit above its typical level predicts a "
    "lower sleep-quality state, conditionally on all other elements. The "
    "estimated worry–negative-affect edge is +.58 (true +.5): the two rise "
    "together. The null edges — workload–sleep quality, worry–fatigue, and "
    "so on — were zeroed by the selection step, and the two weak edges of "
    "the generating model (workload–negative affect .25, sleep–positive "
    "affect .3) were recovered at .24 and .29. The overall edge RMSE of "
    ".064 comes mostly from mild shrinkage of the strong edges, an expected "
    "lasso artifact that the unpenalized refit removes. When reporting, "
    "magnitudes should be interpreted within the chosen coding only, and "
    "edge 'importance' claims should be tempered by the stability analysis "
    "of Step 7 — a single-sample edge ordering can be noisy even when the "
    "signs are stable."
))
h2(doc, "Step 5. Inspect thresholds and category propensities")
body(doc, text=(
    "The threshold profile of an element describes its relative category "
    "propensities: positive α_ic raise the probability of category c "
    "ceteris paribus, negative values lower it. Figure 5 shows the fitted "
    "profiles. Remembering the identification constraint — only differences "
    "within an element are meaningful — the profiles are best read as the "
    "shape of each element's baseline distribution, which the interactions "
    "then modulate through the network score."
))
figure(doc, os.path.join(FIG, "fig_coping_thresholds.png"), 6.0,
       cap="Fitted category thresholds (mean-zero per element) for the worked "
           "example. Only within-element differences are identified; the "
           "profiles show the relative propensity of each ordered category.",
       number=5)
h2(doc, "Step 6. Quantify uncertainty")
code_block(doc, """bayes = op.fit_bayes(df, n_iter=2500, burn_in=1000,
                    n_chains=3, seed=8, coding="centered")
print(bayes.summary())               # R-hat, ESS, acceptance
print(bayes.posterior_summary())     # means, SDs, quantiles per parameter
print(bayes.edge_table())            # posterior means + 95% CrIs""", caption=(
    "Bayesian estimation of the pseudo-posterior."))
body(doc, text=(
    "The Bayesian route adds pseudo-posterior summaries: for the validation "
    "study of Section 6, three chains of 3,000 iterations (burn-in 1,000) "
    "reached split-R-hat ≤ 1.002, effective sample sizes above 3,700, and an "
    "edge RMSE of .067 at n = 1,000. The priors — Cauchy(0, 0.5) on edges, "
    "normal on threshold differences — shrink small interactions without "
    "excluding large ones, following Marsman et al. (2025). Trace plots "
    "(op.plot_trace) provide the usual visual convergence checks."
))
h2(doc, "Step 7. Check stability and predictive performance")
code_block(doc, """stab = op.bootstrap_edge_stability(df, op.fit_mple, n_boot=50,
                               seed=3, penalty="lasso",
                               lambda_=None, coding="centered")
rows = op.compare_fits(df, fit_ridge, fit_lasso,
                       names=["ridge", "lasso-EBIC"])
score = op.heldout_logscore(df, fit.model, seed=5)""", caption=(
    "Bootstrap stability, pseudo-likelihood information criteria, and "
    "held-out conditional log-scores."))
body(doc, text=(
    "Bootstrap stability reports, for every candidate edge, the proportion of "
    "resampled refits in which it is selected and keeps its sign — the "
    "ordinal analogue of edge-stability checks in Gaussian network analysis. "
    "compare_fits computes pseudo-likelihood AIC and BIC (they are "
    "conditional-likelihood criteria and are reported as such), and "
    "heldout_logscore evaluates the average log conditional on held-out "
    "rows: in the validation study, fitted models scored about −.95 versus "
    "−1.61 for a null model, quantifying the predictive value of the edges. "
    "For the worked example, all three true-strong edges showed selection "
    "stability of 1.00 with stable signs."
))
h2(doc, "Step 7b. Explore theory-relevant scenarios")
body(doc, text=(
    "Fitting is only half of the theory-construction workflow; the other "
    "half asks what the estimated model implies. Two tools serve this. "
    "First, context fields: a linear field applied to one element's "
    "thresholds shifts its category propensities, and the equilibrium "
    "response of every other element traces how the change propagates — the "
    "formal version of asking, for example, what happens to the rest of the "
    "network on high-workload days. Second, alignment sweeps: varying the "
    "alignment weight and the number of categories maps the regimes in "
    "which the system can be coherent at all. Both are simulation tools "
    "about the estimated model; their outputs are theoretical statements, "
    "and figures derived from them should be labeled as such."
))
code_block(doc, """# equilibrium response of all elements to a field on 'workload'
resp = op.context_response(fit.model, "workload",
                           field_strengths=np.linspace(-1.5, 1.5, 7),
                           n_samples=1200, burn_in=1000, seed=7)
op.plot_context_response({**resp, "node_names": names})

# regime map: alignment as a function of beta and h
sweep = op.alignment_sweep(beta_values=(0.5, 1, 2, 4),
                           h_values=(2, 4, 6, 10),
                           n_samples=600, burn_in=500, seed=11)
op.plot_alignment_sweep(sweep)""", caption="Theory exploration with the "
    "fitted model: external-field responses and alignment regimes.")
h2(doc, "Step 8. Report")
bullets(doc, [
    "node definitions, coding direction, and the number of categories per "
    "element, including any harmonization;",
    "the coding of the interaction term (raw or centered) and the "
    "identification conventions (β = J = 1; mean-zero thresholds);",
    "the estimator, penalty, and selection rule, with convergence status;",
    "edge estimates with uncertainty (standard errors or credible "
    "intervals), and threshold profiles with the sparse-category report;",
    "stability and predictive checks;",
    "seeds and software version, and a clear statement of which results are "
    "simulations.",
])

h2(doc, "Step 9. Interpret with discipline")
body(doc, text=(
    "Interpretation is where formal models earn or lose their meaning, and "
    "four rules keep it honest. First, edges are conditional dependencies "
    "at the level of ordered states: a positive worry–negative-affect edge "
    "means that, holding the other four elements fixed, higher worry "
    "raises the probability of higher negative-affect categories — it does "
    "not mean worry causes negative affect, and it does not survive "
    "unmeasured confounders. Second, magnitudes live inside the chosen "
    "coding: the same fitted network implies different counterfactual "
    "probabilities under raw and centered codings, so 'how strong' "
    "questions should be answered with implied probabilities "
    "(conditional_probs answers them for any conditioning configuration), "
    "not with raw coefficient comparisons. Third, thresholds are profiles, "
    "not levels: the identified content of α_i is the shape of the "
    "element's baseline category propensities, and comparisons of "
    "thresholds across elements are meaningless. Fourth, the alignment "
    "weight and interaction multiplier are not traits: β = 1 is a "
    "convention, and reading attention, commitment, or religiosity into "
    "it requires a measurement argument that the model does not supply. "
    "Within these rules, the payoff is a network whose every quantity has "
    "a probability statement behind it — what the model says, exactly, "
    "about the system's configurations, contexts, and coherence."
))

# ===========================================================================
# 6. SOFTWARE VALIDATION
# ===========================================================================
h1(doc, "6. Simulation-Based Validation of the Software")
body(doc, text=(
    "A methods tutorial should demonstrate that its machinery works. Four "
    "validation fronts are reported here; all numbers come from the archived "
    "validation script (paper/tools/run_validation.py) with fixed seeds."
))
body(doc, text=(
    "Why validate the software itself, rather than only the science built "
    "with it? Because numerical methods fail silently: an analytic gradient "
    "with a sign error still produces estimates, a sampler with the wrong "
    "stationary distribution still produces draws, and a lasso that misses "
    "the optimum still selects edges. The validation strategy is therefore "
    "adversarial — each component is checked against an independent "
    "computation of the same quantity: derivatives against finite "
    "differences, samplers against exact enumeration on small networks "
    "where enumeration is possible, the pseudo-likelihood estimator against "
    "the exact likelihood, and recovery against known generating "
    "parameters. All checks are automated in the test suite, so they run "
    "on every change to the codebase, and the numbers below are the "
    "recorded outputs of that suite together with the archived validation "
    "study."
))
h2(doc, "6.1 Derivatives")
body(doc, text=(
    "The analytic gradient and Hessian of the log pseudo-likelihood were "
    "compared with central finite differences at random parameter values "
    "across multiple data sets. Maximum absolute deviations were below "
    "10⁻⁴ of the gradient scale (typically ~10⁻⁶), and the Hessian matched "
    "to within 5 × 10⁻³ of its scale. These checks run in the automated test "
    "suite on every build."
))
doc.add_page_break()  # keep the table caption, header, and data rows together
h2(doc, "6.2 Sampler stationarity")
stat = V["A_stationarity"]
rows = [[s["nodes"], s["h"], f"{s['gibbs_config_tv']:.3f}",
         f"{s['mh_config_tv']:.3f}", f"{s['gibbs_marginal_tv']:.3f}",
         f"{s['mh_acceptance']:.2f}"] for s in stat]
table(doc,
      ["Elements", "Categories h", "Gibbs config. TV", "MH config. TV",
       "Gibbs marginal TV", "MH acceptance"],
      rows,
      cap="Stationarity of the samplers: total-variation (TV) distance between "
          "40,000 sampled draws and the exactly enumerated distribution, for "
          "three random models. Both samplers recover the equilibrium.",
      number=4, font_size=8.5)
h2(doc, "6.3 Parameter recovery")
rec = V["B_recovery_mple"]
rows = [[row["n_obs"], f"{row['edge_rmse']:.3f}", f"{row['edge_bias_mean']:+.3f}",
         f"{row['edge_coverage_95']}/{row['n_edges']}",
         (f"{row['threshold_diff_rmse']:.3f}"
          if row.get("threshold_diff_rmse") is not None and
             np.isfinite(row["threshold_diff_rmse"]) else "—")]
        for row in rec]
table(doc,
      ["n observations", "edge RMSE", "mean edge bias",
       "True edges inside 95% intervals (of 15)",
       "threshold-diff. RMSE"],
      rows,
      cap="Recovery of the interaction weights by penalized pseudo-likelihood "
          "(ridge, λ = 1) from synthetic six-element, five-category networks. "
          "One synthetic dataset was analyzed at each sample size; the interval "
          "column reports a descriptive count among 15 edges, not a repeated-"
          "sampling coverage estimate. Threshold recovery is restricted to "
          "categories observed at least 100 times; rare-category thresholds "
          "are weakly identified.",
      number=5, font_size=8.5)
figure(doc, os.path.join(FIG, "fig_recovery_mple.png"), 5.2,
       cap="Edge recovery at n = 2,000 (ridge; error bars are 95% Wald "
           "intervals). Synthetic data from the validation study.", number=6)
body(doc, text=(
    "Recovery improves from an RMSE of .136 at n = 250 to .037 at n = 4,000, "
    "with small average bias in these synthetic realizations. The number of "
    "nominal 95% Wald intervals covering their true edge parameter ranged "
    "from 11 to 15 of 15 across these five single-dataset runs; because the "
    "simulation was not repeated across independent datasets at each n, these "
    "counts should not be interpreted as empirical coverage rates. "
    "Exact maximum likelihood and the pseudo-likelihood estimator agreed on "
    "edge weights to within .000241 at n = 3,000 for three-element networks, "
    "supporting the pseudo-likelihood as the routine estimator. The "
    "Bayesian pseudo-posterior at n = 1,000 reached R-hat ≤ 1.002 and ESS ≥ "
    "3,778 with an edge RMSE of .067. Together these results characterize the "
    "machinery, not any particular application: they show what sample sizes "
    "the estimators need, not that psychological data follow the model."
))
h2(doc, "6.4 Alignment dynamics")
body(doc, text=(
    "For theory exploration, the package reproduces the ordinal alignment "
    "dynamics reported in the source taxonomy: across alignment weights β ∈ "
    "{.5, .8, 1, 1.5, 2, 4} and category counts h ∈ {2, 4, 6, 10, 14}, "
    "alignment — the maximum absolute centered mean state — is undermined "
    "jointly by low β and many categories, and complete at high β (Figure "
    "7). The practical reading for applied researchers: the coherence a "
    "network can display depends jointly on effective coupling and on how "
    "finely the response scale differentiates states; a seven-category "
    "measure is harder to align than a binary one at equal coupling."
))
figure(doc, os.path.join(FIG, "fig_alignment_sweep.png"), 5.8,
       cap="Alignment of the Ordinal PNM across alignment weight β and number "
           "of ordered categories h (synthetic data; ten-element random "
           "networks; centered coding). The pattern reproduces the "
           "ordinal-model dynamics of Finnemann et al. (2026).", number=7)
body(doc, text=(
    "The alignment table rewards a close look because it quantifies a "
    "measurement-design trade-off that is easy to state and easy to miss. "
    "At β = .5, a two-category network aligned at .65 while a "
    "fourteen-category network aligned at .18: fine-grained scales dilute "
    "coupling, because each element's state must climb more rungs for the "
    "interaction energy to accumulate. At β = 4 all networks aligned fully. "
    "Between these regimes — for example, β = 1.5 with h = 10, alignment "
    ".36 — lies a region where the same theoretical coupling produces "
    "qualitatively different coherence depending on the response format. "
    "For questionnaire design this cuts both ways: a seven-point scale "
    "preserves graded information but demands either stronger couplings or "
    "larger samples for the network to organize measurably, whereas a "
    "coarse scale displays alignment more readily but discards intensity. "
    "The sweep tool lets researchers price this trade-off for their own "
    "parameters before committing to a response format."
))

# ===========================================================================
# 7. CASE STUDY
# ===========================================================================
h1(doc, "7. Case Study: Momentary Religious and Spiritual States")
body(doc, text=(
    "The framework that motivated this tutorial is the study of momentary "
    "religious and spiritual (R/S) states — awareness of God, closeness to "
    "the divine, daily spiritual experiences, gratitude and prayer, positive "
    "religious coping, and meaning — as an interacting system rather than a "
    "static trait (the companion \"Act of God\" manuscript). The scoping "
    "review in that manuscript found substantial within-person variation "
    "(41–74% of variance in the studies reporting partitioning) and "
    "context-sensitive fluctuations tied to time of day, religious calendars, "
    "and activities, but predominantly concurrent analyses and heterogeneous "
    "ordinal measures — precisely the setting for which the Ordinal Model "
    "was selected from the taxonomy."
))
body(doc, text=(
    "The companion paper's didactic case configuration is reproduced by "
    "examples/act_of_god_example.py in the package. Three analyses "
    "illustrate theory exploration. First, the hypothesized network (seven "
    "edges connecting awareness, closeness, spiritual experiences, gratitude, "
    "coping, and meaning) was used to simulate 800 synthetic observations, "
    "which the EBIC-lasso estimator recovered with an edge RMSE of .083 — "
    "all hypothesized edges retained with correct signs (Figure 8). Second, "
    "external fields formalize context: a linear field on the awareness "
    "element shifts its category propensities, and the coupled elements "
    "respond through their interactions — the formal counterpart of the "
    "context effects documented empirically. Third, up/down field sweeps "
    "across moderate and strong couplings (ω up to 1.1, β up to 3) showed "
    "reversible responses (maximum gap ≤ .001): no hysteresis emerged under "
    "any explored regime, because single-site samplers mix small networks "
    "freely. That negative result is reported deliberately — path "
    "dependence is an empirical hypothesis to be tested with suitable data, "
    "not a property to be presumed from the model family."
))
figure(doc, os.path.join(FIG, "fig_aog_recovery.png"), 5.4,
       cap="Case study: recovery of the hypothesized R/S network from "
           "synthetic data (EBIC-lasso with refit; n = 800; centered "
           "coding). The demonstration closes the loop between theory, "
           "simulation, and estimation within the model world; it is not "
           "evidence about real R/S systems.", number=8)
body(doc, text=(
    "A methodological note on the case study's place in this tutorial. The "
    "companion manuscript develops the substantive theory — why these six "
    "elements, why ordered states, why context enters as fields rather "
    "than nodes — and derives eight falsifiable predictions; this tutorial "
    "deliberately repeats only the computational skeleton. The division of "
    "labor is also a demonstration of reproducibility practice: both "
    "papers draw their validation numbers from the same archived script "
    "and the same package version, so an inconsistency between them would "
    "be a bug rather than a disagreement. Readers adapting the framework "
    "to their own domains — emotion dynamics, symptom networks, "
    "organizational behavior, educational measurement — need only the "
    "skeleton: the node definitions, the coding decision, the estimation "
    "workflow of Section 5, and the honesty about what is simulated."
))
body(doc, text=(
    "The case study also illustrates the general-purpose design: nothing in "
    "the package references spirituality; the application supplies node "
    "names, thresholds, and a context schedule, and the mathematics is the "
    "same as in the coping example of Section 5."
))

# ===========================================================================
# 8. PRACTICAL RECOMMENDATIONS
# ===========================================================================
h1(doc, "8. Practical Recommendations and Troubleshooting")
h2(doc, "8.1 Recommendations")
bullets(doc, [
    "Choose the base model by measurement level: ordered categories → "
    "Ordinal; substantively distinct neutral state → Blume–Capel; unordered "
    "categories → Potts; binary → Ising.",
    "Decide the coding before fitting and report it; use the centered coding "
    "when negative edges are theorized as opposition.",
    "Check the category frequencies; merge adjacent sparse categories or "
    "collect more data before interpreting their thresholds.",
    "Prefer the EBIC-lasso with refit for edge selection and the Bayesian "
    "route when uncertainty matters; report convergence diagnostics.",
    "Treat β, J, and threshold levels as unidentified; interpret edge "
    "magnitudes within the chosen coding only.",
    "Label simulations as simulations; keep empirical and theoretical claims "
    "separate in text and figures.",
    "Archive seeds, software version, and the full energy specification.",
])
body(doc, text=(
    "Three of these recommendations deserve elaboration because they are "
    "the ones reviewers will probe. On coding: the choice between raw and "
    "centered codings is not cosmetic — it changes what a negative edge "
    "means — and the honest response to uncertainty about it is a reported "
    "sensitivity analysis, refitting under the alternative coding and "
    "comparing the implied probabilities rather than the raw parameter "
    "values, which are not comparable across codings. On sparsity: "
    "thresholds of categories observed fewer than roughly a hundred times "
    "drift freely, and their estimates should not be interpreted or plotted "
    "without a sparsity flag; the package reports them automatically. On "
    "simulation labeling: every figure derived from the model rather than "
    "from data should say so in its caption, and every simulation should "
    "report the full energy specification, the parameter grid, the update "
    "mechanism, the burn-in and sampling lengths, and the seeds. The "
    "reporting checklist of the companion package documentation operationalizes "
    "these requirements."
))
h2(doc, "8.2 Troubleshooting")
table(doc,
      ["Symptom", "Likely cause", "Remedy"],
      [
          ["Edge estimates blow up (|ω| > 10)",
           "quasi-separation in the conditionals",
           "the refit falls back to a mild ridge automatically; collect more "
           "data or merge categories"],
          ["Thresholds of some categories drift",
           "categories rarely or never observed",
           "OrdinalData.sparse_categories(); merge adjacent categories"],
          ["Optimizer reports non-convergence",
           "severe ill-conditioning",
           "use the Newton-based estimators (default); check category counts"],
          ["R-hat above 1.01",
           "too few iterations or over-shrunk sampler",
           "increase n_iter; inspect trace plots (plot_trace)"],
          ["Negative edges behave unexpectedly",
           "raw coding semantics",
           "switch to centered coding; re-run as sensitivity analysis"],
          ["Model fits but predicts poorly",
           "wrong node set or coding",
           "held-out logscore; compare_fits; revisit theory"],
      ],
      cap="Common issues and remedies.", number=6, font_size=8.5)

# ===========================================================================
# 9. LIMITATIONS
# ===========================================================================
h1(doc, "9. Limitations")
body(doc, text=(
    "The model and the software have boundaries that users should know. The "
    "Ordinal Model has no mean-field approximation; analyses of implied "
    "dynamics rely on simulation. The Boltzmann distribution is an "
    "equilibrium model: it describes a system whose parameters change slowly "
    "relative to its settling time, and momentary psychological systems may "
    "violate this; update steps in the samplers are algorithmic units, not "
    "clock time. The estimators are pseudo-likelihood-based, so standard "
    "errors and information criteria are conditional-likelihood quantities; "
    "the Bayesian sampler targets the pseudo-posterior. Interactions are "
    "undirected and contemporaneous — no temporal lags, no directed edges, "
    "no higher-order interactions. Exact computation is limited to networks "
    "with enumerable configuration spaces (roughly half a million "
    "configurations by default). Sparse categories and quasi-separation "
    "behave as in polytomous IRT and require the monitoring described above. "
    "Finally, hysteresis did not appear in any simulation we ran; claims of "
    "path dependence need evidence beyond the base model."
))

# ===========================================================================
# 10. SOFTWARE AVAILABILITY AND REPRODUCIBILITY
# ===========================================================================
h1(doc, "10. Software Availability and Reproducibility")
body(doc, text=(
    "ordinal-pnm 0.1.1 is open source under the MIT license, with "
    "installation instructions, full documentation (mathematical background, "
    "model-specification-to-API mapping, tutorial, API reference, and a "
    "limitations document), examples including the worked case of this "
    "tutorial, continuous-integration workflows for tests and linting, "
    "citation metadata (CITATION.cff), and 80 automated tests. For peer review, "
    "the source archive, test suite, and synthetic validation artifacts are "
    "supplied as supplementary files; the public versioned repository and "
    "persistent archive DOI should be added before publication. The validation "
    "study of Section 6 is reproduced by paper/tools/run_validation.py with "
    "fixed seeds, and its outputs (results JSON and all figures) are "
    "included in the source archive. The companion \"Act of God\" manuscript "
    "uses the same package and reports the same validation numbers, so the "
    "applied and methodological papers cannot drift apart silently. Version "
    "0.1.1 is the release described here; the changelog records the API "
    "surface, and semantic versioning governs future changes."
))

# ===========================================================================
# 11. CONCLUSION
# ===========================================================================
h1(doc, "11. Conclusion")
body(doc, text=(
    "Several extensions are natural next steps for the software and the "
    "methodology. A mean-field theory for the Ordinal Model — the open "
    "problem identified by Finnemann et al. (2026) — would replace "
    "simulation with analysis for large systems; the general-spin results "
    "of Waldorp et al. (2025) are the closest starting point, and the "
    "package's exact machinery provides the small-network ground truth "
    "against which any approximation must be validated. Temporal "
    "extensions — lagged ordinal conditionals, time-varying fields with "
    "explicit schedules — would connect the equilibrium model to the "
    "non-equilibrium systems that momentary assessment actually observes. "
    "Mixed measurement levels (ordinal elements alongside binary or "
    "continuous ones) and person-specific networks with hierarchical "
    "shrinkage are straightforward elaborations of the estimation layer. "
    "None of these are required for the analyses this tutorial "
    "demonstrates; all of them inherit the identification discipline "
    "established here."
))
body(doc, text=(
    "Ordinal responses are the lingua franca of psychological measurement, "
    "and the Ordinal PNM gives them a formal network theory with an exact "
    "item-response-theoretic reading. This tutorial presented the model's "
    "mathematics with its identification constraints, a validated open-source "
    "Python implementation with three estimators, a complete analysis "
    "workflow on a general worked example, and a transparent account of what "
    "the machinery can recover. The barrier to using formal ordinal network "
    "models is now a matter of theory and measurement — choosing defensible "
    "elements, codings, and validation designs — rather than of software. "
    "We look forward to applications beyond the domains that motivated this "
    "work."
))

# ===========================================================================
# DISCUSSION OF FUTURE DIRECTIONS (merged into conclusion)
# ===========================================================================

# ===========================================================================
# REFERENCES
# ===========================================================================
h1(doc, "References")
refs = [
    "Besag, J. (1975). Statistical analysis of non-lattice data. Journal of "
    "the Royal Statistical Society: Series D (The Statistician), 24(3), "
    "179–195.",
    "Borsboom, D., Deserno, M. K., Rhemtulla, M., Epskamp, S., Fried, E. I., "
    "McNally, R. J., Robinaugh, D. J., Perugini, M., Dalege, J., Costantini, "
    "G., Isvoranu, A.-M., Wysocki, A. C., van Borkulo, C. D., van Bork, R., & "
    "Waldorp, L. J. (2021). Network analysis of multivariate data in "
    "psychological science. Nature Reviews Methods Primers, 1, Article 58.",
    "Cramer, A. O. J., van Borkulo, C. D., Giltay, E. J., van der Maas, "
    "H. L. J., Kendler, K. S., Scheffer, M., & Borsboom, D. (2016). Major "
    "depression as a complex dynamic system. PLoS One, 11(12), Article "
    "e0167490.",
    "Dalege, J., Borsboom, D., van Harreveld, F., van den Berg, H., Conner, "
    "M., & van der Maas, H. L. J. (2016). Toward a formalized account of "
    "attitudes: The causal attitude network (CAN) model. Psychological "
    "Review, 123(1), 2–22.",
    "Finnemann, A., Waldorp, L., Borsboom, D., Marsman, M., & van der Maas, "
    "H. L. J. (2026). A theory-construction methodology for network theories "
    "in psychology. Psychological Methods. Advance online publication. "
    "https://doi.org/10.1037/met0000829",
    "Haslbeck, J. M. B., & Waldorp, L. J. (2020). mgm: Estimating time-varying "
    "mixed graphical models in high-dimensional data with missing "
    "observations. arXiv preprint arXiv:1510.06871.",
    "Marsman, M., Borsboom, D., Kruis, J., Epskamp, S., van Bork, R., "
    "Waldorp, L. J., van der Maas, H. L. J., & Maris, G. (2018). An "
    "introduction to network psychometrics: Relating Ising network models to "
    "item response theory models. Multivariate Behavioral Research, 53(1), "
    "15–35.",
    "Marsman, M., & Haslbeck, J. M. B. (2023). Bayesian analysis of the "
    "ordinal Markov random field [PsyArXiv preprint]. "
    "https://doi.org/10.31234/osf.io/ukwrf",
    "Marsman, M., van den Bergh, D., & Haslbeck, J. M. B. (2025). Bayesian "
    "analysis of the ordinal Markov random field. Psychometrika, 90(1), "
    "146–182. https://doi.org/10.1017/psy.2024.4",
    "Muraki, E. (1992). A generalized partial credit model: Application of an "
    "EM algorithm. Applied Psychological Measurement, 16(2), 159–176.",
    "van Borkulo, C. D., Borsboom, D., Epskamp, S., Blanken, T. F., Boschloo, "
    "L., Schoevers, R. A., & Waldorp, L. J. (2014). A new method for "
    "constructing networks from binary data. Scientific Reports, 4, Article "
    "5918.",
    "Waldorp, L., Pham, T., & van der Maas, H. L. J. (2025). Mean-field theory "
    "of the general-spin Ising model. The European Physical Journal B, 98(10), "
    "Article 216.",
]
from docx.shared import Inches
for ref in refs:
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Inches(-0.5)
    p.paragraph_format.left_indent = Inches(0.5)
    p.paragraph_format.line_spacing = 2.0
    p.alignment = 0  # WD_ALIGN_PARAGRAPH.LEFT
    p.add_run(ref)

OUTPUT_DIR = os.environ.get("ORDINAL_PNM_OUTPUT_DIR", os.path.abspath(os.path.join(HERE, "..", "..", "dist")))
os.makedirs(OUTPUT_DIR, exist_ok=True)
doc.save(os.path.join(OUTPUT_DIR, "Ordinal_PNM_Tutorial_Corrected.docx"))
print("Paper 2 saved")
