"""
Model-agnostic forecaster interface.
Works with any language model from 1B to 70B+ parameters.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any
from dataclasses import dataclass


@dataclass
class ForecastPrediction:
    """
    Standardized prediction output from any model.
    """
    question_id: str
    probability: float  # 0.0 to 1.0
    reasoning: str = ""  # Optional: model's reasoning
    confidence: float = 1.0  # Optional: model's confidence in its prediction
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

        # Validate probability
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError(f"Probability must be between 0 and 1, got {self.probability}")


class BaseForecaster(ABC):
    """
    Abstract base class for forecasting models.
    Implement this interface to make your model work with the pipeline.

    This design allows you to:
    - Use any model (local or API-based)
    - Switch models without changing the pipeline
    - Compare different models easily
    - Scale from 1B to 70B+ parameters
    """

    def __init__(self, model_name: str, **kwargs):
        """
        Initialize the forecaster.

        Args:
            model_name: Identifier for the model (e.g., "meta-llama/Llama-3.2-3B")
            **kwargs: Model-specific configuration
        """
        self.model_name = model_name
        self.config = kwargs

    @abstractmethod
    def predict(
        self,
        question: str,
        context: str = "",
        **kwargs
    ) -> ForecastPrediction:
        """
        Generate a forecast for a question.

        Args:
            question: The question to forecast
            context: Additional context (description, background info, etc.)
            **kwargs: Model-specific parameters (temperature, max_tokens, etc.)

        Returns:
            ForecastPrediction with probability and optional reasoning
        """
        pass

    @abstractmethod
    def batch_predict(
        self,
        questions: list[tuple[str, str]],
        **kwargs
    ) -> list[ForecastPrediction]:
        """
        Generate forecasts for multiple questions (for efficiency).

        Args:
            questions: List of (question, context) tuples
            **kwargs: Model-specific parameters

        Returns:
            List of ForecastPrediction objects
        """
        pass

    @abstractmethod
    def update_with_feedback(
        self,
        predictions: list[ForecastPrediction],
        outcomes: list[bool],
        rewards: list[float]
    ):
        """
        Update the model based on prediction outcomes (RL training step).

        Args:
            predictions: List of predictions made by this model
            outcomes: List of actual outcomes (True/False for binary)
            rewards: List of reward values (e.g., negative Brier scores)
        """
        pass

    @abstractmethod
    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        pass

    @abstractmethod
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        pass

    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the model.
        Useful for logging and tracking experiments.
        """
        return {
            "model_name": self.model_name,
            "config": self.config,
            "class": self.__class__.__name__,
        }


def extract_probability(text: str) -> float:
    """
    Helper function to extract probability from model output.
    Handles various formats:
    - "75%" -> 0.75
    - "0.75" -> 0.75
    - "probability: 0.8" -> 0.8
    - etc.
    """
    import re

    # Remove any markdown formatting
    text = text.strip().replace("*", "").replace("`", "")

    # Look for percentage format
    percent_match = re.search(r'(\d+(?:\.\d+)?)\s*%', text)
    if percent_match:
        return float(percent_match.group(1)) / 100.0

    # Look for decimal format (0.0 to 1.0)
    decimal_match = re.search(r'(?:probability|chance|likelihood)?\s*:?\s*(\d\.\d+)', text.lower())
    if decimal_match:
        return float(decimal_match.group(1))

    # Look for standalone decimal
    decimal_match = re.search(r'\b(0\.\d+|1\.0+)\b', text)
    if decimal_match:
        return float(decimal_match.group(1))

    # Look for standalone integer (assume percentage)
    int_match = re.search(r'\b(\d{1,2})\b', text)
    if int_match:
        val = int(int_match.group(1))
        if 0 <= val <= 100:
            return val / 100.0

    # Default to 0.5 if nothing found
    return 0.5
