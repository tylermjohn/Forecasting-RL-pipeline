"""
Reward functions for forecasting RL.
"""

import numpy as np
from typing import List
from enum import Enum


class RewardType(Enum):
    """Types of reward functions available."""
    BRIER = "brier"
    LOG_SCORE = "log_score"
    CALIBRATION = "calibration"
    COMBINED = "combined"


def brier_score(prediction: float, outcome: bool) -> float:
    """
    Brier score (lower is better).
    Standard scoring rule for probabilistic forecasts.

    Formula: (prediction - outcome)^2
    Range: [0, 1] where 0 is perfect

    For RL, we return negative Brier score (higher is better).

    Args:
        prediction: Forecasted probability (0.0 to 1.0)
        outcome: Actual outcome (True/False)

    Returns:
        Negative Brier score (higher is better)
    """
    outcome_val = 1.0 if outcome else 0.0
    brier = (prediction - outcome_val) ** 2
    return -brier  # Negative because RL wants higher rewards


def log_score(prediction: float, outcome: bool, epsilon: float = 1e-10) -> float:
    """
    Logarithmic scoring rule (higher is better).
    Rewards confident correct predictions more than Brier score.

    Formula: log(prediction) if outcome is True, else log(1 - prediction)
    Range: (-inf, 0] where 0 is perfect

    Args:
        prediction: Forecasted probability (0.0 to 1.0)
        outcome: Actual outcome (True/False)
        epsilon: Small value to prevent log(0)

    Returns:
        Log score (higher is better)
    """
    # Clip prediction to avoid log(0)
    prediction = np.clip(prediction, epsilon, 1 - epsilon)

    if outcome:
        return np.log(prediction)
    else:
        return np.log(1 - prediction)


def calibration_score(
    predictions: List[float],
    outcomes: List[bool],
    num_bins: int = 10
) -> float:
    """
    Calibration score: measures how well-calibrated predictions are.

    A well-calibrated forecaster's predictions should match empirical frequencies.
    E.g., of all predictions at 70%, approximately 70% should resolve True.

    Args:
        predictions: List of forecasted probabilities
        outcomes: List of actual outcomes
        num_bins: Number of bins for calibration curve

    Returns:
        Negative calibration error (higher is better)
    """
    if len(predictions) != len(outcomes):
        raise ValueError("Predictions and outcomes must have same length")

    if len(predictions) < num_bins:
        # Not enough data for binning
        return 0.0

    # Convert outcomes to 0/1
    outcomes_np = np.array([1.0 if o else 0.0 for o in outcomes])
    predictions_np = np.array(predictions)

    # Create bins
    bins = np.linspace(0, 1, num_bins + 1)
    bin_errors = []

    for i in range(num_bins):
        # Find predictions in this bin
        in_bin = (predictions_np >= bins[i]) & (predictions_np < bins[i + 1])

        if not in_bin.any():
            continue

        # Calculate average prediction and actual frequency in this bin
        avg_prediction = predictions_np[in_bin].mean()
        actual_frequency = outcomes_np[in_bin].mean()

        # Bin error (absolute difference)
        bin_error = abs(avg_prediction - actual_frequency)
        bin_errors.append(bin_error)

    # Overall calibration error (mean absolute error across bins)
    if not bin_errors:
        return 0.0

    calibration_error = np.mean(bin_errors)
    return -calibration_error  # Negative because we want higher rewards


def combined_reward(
    prediction: float,
    outcome: bool,
    all_predictions: List[float] = None,
    all_outcomes: List[bool] = None,
    brier_weight: float = 0.6,
    log_weight: float = 0.3,
    calibration_weight: float = 0.1
) -> float:
    """
    Combined reward function using multiple metrics.

    Args:
        prediction: Current prediction
        outcome: Current outcome
        all_predictions: All predictions so far (for calibration)
        all_outcomes: All outcomes so far (for calibration)
        brier_weight: Weight for Brier score
        log_weight: Weight for log score
        calibration_weight: Weight for calibration score

    Returns:
        Combined reward (higher is better)
    """
    reward = 0.0

    # Brier score component
    reward += brier_weight * brier_score(prediction, outcome)

    # Log score component
    reward += log_weight * log_score(prediction, outcome)

    # Calibration component (if we have history)
    if all_predictions and all_outcomes and len(all_predictions) >= 10:
        cal_score = calibration_score(all_predictions, all_outcomes)
        reward += calibration_weight * cal_score

    return reward


class RewardCalculator:
    """
    Stateful reward calculator that tracks history for calibration.
    """

    def __init__(self, reward_type: RewardType = RewardType.BRIER):
        self.reward_type = reward_type
        self.prediction_history = []
        self.outcome_history = []

    def calculate_reward(self, prediction: float, outcome: bool) -> float:
        """
        Calculate reward for a single prediction.
        Automatically tracks history for calibration.
        """
        # Add to history
        self.prediction_history.append(prediction)
        self.outcome_history.append(outcome)

        # Calculate reward based on type
        if self.reward_type == RewardType.BRIER:
            return brier_score(prediction, outcome)

        elif self.reward_type == RewardType.LOG_SCORE:
            return log_score(prediction, outcome)

        elif self.reward_type == RewardType.CALIBRATION:
            if len(self.prediction_history) < 10:
                # Not enough data, use Brier as fallback
                return brier_score(prediction, outcome)
            return calibration_score(
                self.prediction_history,
                self.outcome_history
            )

        elif self.reward_type == RewardType.COMBINED:
            return combined_reward(
                prediction,
                outcome,
                self.prediction_history,
                self.outcome_history
            )

        else:
            raise ValueError(f"Unknown reward type: {self.reward_type}")

    def calculate_batch_rewards(
        self,
        predictions: List[float],
        outcomes: List[bool]
    ) -> List[float]:
        """Calculate rewards for a batch of predictions."""
        return [
            self.calculate_reward(pred, outcome)
            for pred, outcome in zip(predictions, outcomes)
        ]

    def get_statistics(self) -> dict:
        """Get statistics about prediction performance."""
        if not self.prediction_history:
            return {}

        outcomes_np = np.array([1.0 if o else 0.0 for o in self.outcome_history])
        predictions_np = np.array(self.prediction_history)

        avg_brier = np.mean([(p - o) ** 2 for p, o in zip(predictions_np, outcomes_np)])

        return {
            "num_predictions": len(self.prediction_history),
            "avg_prediction": float(predictions_np.mean()),
            "avg_outcome": float(outcomes_np.mean()),
            "avg_brier_score": float(avg_brier),
            "calibration_error": float(-calibration_score(
                self.prediction_history,
                self.outcome_history
            )) if len(self.prediction_history) >= 10 else None,
        }

    def reset(self):
        """Reset history."""
        self.prediction_history = []
        self.outcome_history = []
