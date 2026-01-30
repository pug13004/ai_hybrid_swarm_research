"""
Plugins module initialization
"""

from . import compression
from . import ensembling
from . import self_supervised
from . import feature_engineering

__all__ = ["compression", "ensembling", "self_supervised", "feature_engineering"]