"""
Forecasting RL Pipeline

A model-agnostic reinforcement learning pipeline for training
forecasting models on prediction markets.
"""

__version__ = "0.1.0"

from .main import ForecastingPipeline
from .models import BaseForecaster, LlamaForecaster, ForecastPrediction
from .data_sources import (
    DataSource,
    ForecastQuestion,
    ManifoldDataSource,
    MetaculusDataSource,
)
from .training import RewardType, RewardCalculator, ForecastingRLTrainer
from .utils import QuestionFilter, filter_by_category

__all__ = [
    "ForecastingPipeline",
    "BaseForecaster",
    "LlamaForecaster",
    "ForecastPrediction",
    "DataSource",
    "ForecastQuestion",
    "ManifoldDataSource",
    "MetaculusDataSource",
    "RewardType",
    "RewardCalculator",
    "ForecastingRLTrainer",
    "QuestionFilter",
    "filter_by_category",
]
