"""Exceptions raised by :mod:`ordinal_pnm`."""


class OrdinalPNMError(Exception):
    """Base class for all ordinal_pnm errors."""


class ModelSpecificationError(OrdinalPNMError):
    """Raised when an OrdinalPNM model is specified inconsistently."""


class DataValidationError(OrdinalPNMError):
    """Raised when supplied data violate the assumptions of ordinal data."""


class EstimationError(OrdinalPNMError):
    """Raised when estimation fails (non-convergence, bad inputs, ...)."""


class IdentificationError(ModelSpecificationError):
    """Raised when a specification is not identified (e.g., beta and J both free)."""


class ComputationLimitError(OrdinalPNMError):
    """Raised when an exact computation exceeds the configured size limit."""
