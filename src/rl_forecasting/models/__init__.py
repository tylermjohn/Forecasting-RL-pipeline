"""
Model interfaces for forecasting.
"""

from .base import BaseForecaster, ForecastPrediction, extract_probability
from .llama_forecaster import LlamaForecaster

__all__ = [
    "BaseForecaster",
    "ForecastPrediction",
    "extract_probability",
    "LlamaForecaster",
]
