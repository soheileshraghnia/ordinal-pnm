"""ordinal_pnm — Ordinal Probabilistic Network Models for psychology.

An open-source Python package for specifying, simulating, estimating, and
validating **Ordinal Probabilistic Network Models (Ordinal PNMs)**: networks
of elements whose states are *ordered categorical* variables
(Likert-type items, graded ratings, ordered intensity codings).

The package implements the Ordinal Model of the nine-model taxonomy of
probabilistic network models (PNMs) of Finnemann, Waldorp, Borsboom, Marsman,
and van der Maas (2026, *Psychological Methods*), following the ordinal
formulation of Marsman, van den Bergh, and Haslbeck (2025, *Psychometrika*).

Quick start
-----------
>>> import numpy as np
>>> import ordinal_pnm as op
>>> model = op.OrdinalPNM(["worry", "sleep", "mood"], n_categories=5)
>>> data = op.simulate_data(model, n_obs=500, seed=1)   # exchange for real data
>>> fit = op.fit_mple(data, penalty="ridge", lambda_=1.0)
>>> print(fit.edge_table().head())

The model is *general purpose*: it applies to any set of ordinal variables,
not only to the spirituality/religiosity application for which it was first
developed (see the accompanying *Act of God* manuscript and tutorial).
"""
from .exceptions import (
    ComputationLimitError,
    DataValidationError,
    EstimationError,
    IdentificationError,
    ModelSpecificationError,
    OrdinalPNMError,
)
from .models import CENTERED_CODING, RAW_CODING, OrdinalPNM, value_map
from .preprocessing import OrdinalData
from .probabilities import (
    configuration_count,
    configuration_index,
    exact_distribution,
    exact_log_partition,
    exact_marginals,
    exact_pairwise_expectations,
    gpcm_view,
    index_to_configuration,
    iter_configurations,
)
from .simulation import (
    SimulationResult,
    alignment_sweep,
    context_hysteresis,
    context_response,
    random_model,
    rescale_states,
    sample_gibbs,
    sample_metropolis,
    simulate_data,
)
from .estimation import BayesFit, ExactMLEFit, MPLEFit, fit_bayes, fit_exact_mle, fit_mple
from .diagnostics import (
    bootstrap_edge_stability,
    compare_fits,
    effective_sample_size,
    heldout_logscore,
    marginal_tv,
    split_rhat,
    tv_distance,
)
from .visualization import (
    plot_alignment_sweep,
    plot_category_probabilities,
    plot_context_hysteresis,
    plot_context_response,
    plot_network,
    plot_recovery,
    plot_thresholds,
    plot_trace,
)

__version__ = "0.1.1"

__all__ = [
    "OrdinalPNM",
    "OrdinalData",
    "RAW_CODING",
    "CENTERED_CODING",
    "value_map",
    # exact computations
    "exact_distribution",
    "exact_log_partition",
    "exact_marginals",
    "exact_pairwise_expectations",
    "configuration_count",
    "iter_configurations",
    "configuration_index",
    "index_to_configuration",
    "gpcm_view",
    # simulation
    "sample_gibbs",
    "sample_metropolis",
    "simulate_data",
    "SimulationResult",
    "alignment_sweep",
    "context_response",
    "context_hysteresis",
    "rescale_states",
    "random_model",
    # estimation
    "fit_mple",
    "fit_exact_mle",
    "fit_bayes",
    "MPLEFit",
    "ExactMLEFit",
    "BayesFit",
    # diagnostics
    "split_rhat",
    "effective_sample_size",
    "tv_distance",
    "marginal_tv",
    "bootstrap_edge_stability",
    "heldout_logscore",
    "compare_fits",
    # visualization
    "plot_network",
    "plot_thresholds",
    "plot_category_probabilities",
    "plot_trace",
    "plot_recovery",
    "plot_alignment_sweep",
    "plot_context_response",
    "plot_context_hysteresis",
    # errors
    "OrdinalPNMError",
    "ModelSpecificationError",
    "DataValidationError",
    "EstimationError",
    "IdentificationError",
    "ComputationLimitError",
    "__version__",
]
