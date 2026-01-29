"""
Main forecasting pipeline orchestrator.
Coordinates data collection, prediction, and training.
"""

import asyncio
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any
import logging

from .data_sources import (
    DataSource,
    ForecastQuestion,
    ResolutionStatus,
    ManifoldDataSource,
    MetaculusDataSource,
)
from .models import BaseForecaster, ForecastPrediction
from .training import ForecastingRLTrainer, RewardType
from .utils import QuestionFilter, rank_questions_by_quality
import argparse
import sys


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ForecastingPipeline:
    """
    Automated forecasting and RL training pipeline.
    Model-agnostic: works with any forecaster implementation.
    """

    def __init__(
        self,
        model_name: str,
        platforms: List[str] = None,
        reward_type: RewardType = RewardType.BRIER,
        question_filter: QuestionFilter = None,
        output_dir: str = "./forecasting_output",
        max_questions_per_day: int = 50,
        training_batch_size: int = 8,
        days_until_resolution: int = 7,
    ):
        """
        Initialize the forecasting pipeline.

        Args:
            model_name: HuggingFace model identifier (model-agnostic)
            platforms: List of platforms to use (e.g., ["manifold", "metaculus"])
            reward_type: Reward function to use
            question_filter: Filter for selecting questions
            output_dir: Directory for storing predictions and checkpoints
            max_questions_per_day: Maximum questions to predict per day
            training_batch_size: Batch size for RL training
            days_until_resolution: Only fetch questions resolving within N days
        """
        self.model_name = model_name
        self.reward_type = reward_type
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)

        # Initialize data sources
        self.platforms = platforms or ["manifold"]
        self.data_sources: Dict[str, DataSource] = {}

        for platform in self.platforms:
            if platform == "manifold":
                self.data_sources[platform] = ManifoldDataSource()
            elif platform == "metaculus":
                self.data_sources[platform] = MetaculusDataSource()
            else:
                logger.warning(f"Unknown platform: {platform}")

        # Initialize question filter
        self.question_filter = question_filter or QuestionFilter(
            max_days_until_resolution=days_until_resolution
        )

        # Configuration
        self.max_questions_per_day = max_questions_per_day
        self.training_batch_size = training_batch_size
        self.days_until_resolution = days_until_resolution

        # Storage for active predictions
        self.active_predictions: Dict[str, Dict[str, Any]] = {}
        self._load_active_predictions()

        # Initialize RL trainer (lazy loading)
        self._rl_trainer = None

    @property
    def rl_trainer(self) -> ForecastingRLTrainer:
        """Lazy load RL trainer."""
        if self._rl_trainer is None:
            self._rl_trainer = ForecastingRLTrainer(
                model_name=self.model_name,
                reward_type=self.reward_type,
                batch_size=self.training_batch_size,
            )
        return self._rl_trainer

    async def fetch_questions(self) -> List[ForecastQuestion]:
        """
        Fetch new questions from all platforms.

        Returns:
            List of filtered, high-quality questions
        """
        all_questions = []

        for platform, source in self.data_sources.items():
            try:
                logger.info(f"Fetching questions from {platform}...")
                questions = await source.fetch_questions(
                    max_days_until_resolution=self.days_until_resolution,
                    limit=self.max_questions_per_day
                )
                all_questions.extend(questions)
                logger.info(f"Found {len(questions)} questions from {platform}")
            except Exception as e:
                logger.error(f"Error fetching from {platform}: {e}")

        # Filter questions
        filtered = self.question_filter.filter(all_questions)
        logger.info(f"Filtered to {len(filtered)} high-quality questions")

        # Rank by quality
        ranked = rank_questions_by_quality(filtered)

        # Limit total questions
        return ranked[:self.max_questions_per_day]

    async def make_predictions(
        self,
        questions: List[ForecastQuestion],
        forecaster: BaseForecaster
    ) -> List[ForecastPrediction]:
        """
        Make predictions for a list of questions.

        Args:
            questions: Questions to predict
            forecaster: Model to use for predictions

        Returns:
            List of predictions
        """
        logger.info(f"Making predictions for {len(questions)} questions...")

        predictions = []

        for question in questions:
            try:
                # Make prediction
                pred = forecaster.predict(
                    question=question.title,
                    context=question.description
                )
                pred.question_id = question.id

                predictions.append(pred)

                # Store active prediction
                self.active_predictions[question.id] = {
                    "question": question.__dict__,
                    "prediction": pred.__dict__,
                    "timestamp": datetime.now().isoformat(),
                    "resolved": False,
                }

            except Exception as e:
                logger.error(f"Error predicting for question {question.id}: {e}")

        self._save_active_predictions()
        logger.info(f"Made {len(predictions)} predictions")

        return predictions

    async def check_resolutions(self) -> List[Dict[str, Any]]:
        """
        Check if any active predictions have resolved.

        Returns:
            List of resolved predictions with outcomes
        """
        resolved = []

        for question_id, pred_data in list(self.active_predictions.items()):
            if pred_data["resolved"]:
                continue

            platform = pred_data["question"]["platform"]
            source = self.data_sources.get(platform)

            if not source:
                continue

            try:
                # Check if resolved
                question = await source.check_resolution(question_id)

                if question and question.resolution_status == ResolutionStatus.RESOLVED:
                    # Extract outcome
                    outcome = question.resolution_value

                    if isinstance(outcome, bool):
                        # Binary resolution
                        resolved_data = {
                            "question_id": question_id,
                            "question": pred_data["question"],
                            "prediction": pred_data["prediction"],
                            "outcome": outcome,
                            "resolution_time": question.resolve_time.isoformat(),
                        }
                        resolved.append(resolved_data)

                        # Mark as resolved
                        pred_data["resolved"] = True
                        pred_data["outcome"] = outcome

            except Exception as e:
                logger.error(f"Error checking resolution for {question_id}: {e}")

        if resolved:
            self._save_active_predictions()
            logger.info(f"Found {len(resolved)} newly resolved questions")

        return resolved

    async def train_on_resolved(
        self,
        resolved: List[Dict[str, Any]]
    ) -> Dict[str, float]:
        """
        Train the model on resolved predictions.

        Args:
            resolved: List of resolved predictions

        Returns:
            Training metrics
        """
        if not resolved:
            return {}

        logger.info(f"Training on {len(resolved)} resolved predictions...")

        # Prepare data
        predictions = [
            ForecastPrediction(**r["prediction"])
            for r in resolved
        ]
        questions = [r["question"]["title"] for r in resolved]
        contexts = [r["question"]["description"] for r in resolved]
        outcomes = [r["outcome"] for r in resolved]

        # Train
        metrics = self.rl_trainer.train_on_resolved_questions(
            predictions=predictions,
            questions=questions,
            contexts=contexts,
            outcomes=outcomes
        )

        logger.info(f"Training metrics: {metrics}")
        return metrics

    async def run_iteration(
        self,
        forecaster: BaseForecaster
    ) -> Dict[str, Any]:
        """
        Run one iteration of the pipeline:
        1. Fetch new questions
        2. Make predictions
        3. Check resolutions
        4. Train on resolved questions

        Args:
            forecaster: Model to use for predictions

        Returns:
            Iteration statistics
        """
        stats = {
            "timestamp": datetime.now().isoformat(),
            "new_questions": 0,
            "new_predictions": 0,
            "newly_resolved": 0,
            "training_metrics": {},
        }

        # Fetch and predict on new questions
        questions = await self.fetch_questions()
        stats["new_questions"] = len(questions)

        if questions:
            predictions = await self.make_predictions(questions, forecaster)
            stats["new_predictions"] = len(predictions)

        # Check resolutions
        resolved = await self.check_resolutions()
        stats["newly_resolved"] = len(resolved)

        # Train if we have enough resolved questions
        if len(resolved) >= self.training_batch_size:
            metrics = await self.train_on_resolved(resolved)
            stats["training_metrics"] = metrics

            # Save checkpoint
            checkpoint_path = self.output_dir / f"checkpoint_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            self.rl_trainer.save_checkpoint(str(checkpoint_path))
            logger.info(f"Saved checkpoint to {checkpoint_path}")

        # Log statistics
        self._log_iteration_stats(stats)

        return stats

    def _load_active_predictions(self):
        """Load active predictions from disk."""
        path = self.output_dir / "active_predictions.json"
        if path.exists():
            with open(path, "r") as f:
                self.active_predictions = json.load(f)

    def _save_active_predictions(self):
        """Save active predictions to disk."""
        path = self.output_dir / "active_predictions.json"
        with open(path, "w") as f:
            json.dump(self.active_predictions, f, indent=2, default=str)

    def _log_iteration_stats(self, stats: Dict[str, Any]):
        """Log iteration statistics."""
        log_path = self.output_dir / "iteration_log.jsonl"
        with open(log_path, "a") as f:
            f.write(json.dumps(stats, default=str) + "\n")

    def get_statistics(self) -> Dict[str, Any]:
        """Get overall pipeline statistics."""
        total_predictions = len(self.active_predictions)
        resolved_count = sum(1 for p in self.active_predictions.values() if p["resolved"])
        pending_count = total_predictions - resolved_count

        return {
            "total_predictions": total_predictions,
            "resolved": resolved_count,
            "pending": pending_count,
            "platforms": self.platforms,
            "model": self.model_name,
            "reward_type": self.reward_type.value,
        }

def main():
    parser = argparse.ArgumentParser(description="RL Forecasting Pipeline")
    parser.add_argument("--model", type=str, default="gpt2", help="Model name or path")
    parser.add_argument("--platforms", nargs="+", default=["manifold"], help="Platforms to use (manifold, metaculus)")
    parser.add_argument("--output-dir", type=str, default="./forecasting_output", help="Output directory")
    parser.add_argument("--max-questions", type=int, default=50, help="Max questions per day")
    parser.add_argument("--run-loop", action="store_true", help="Run in a continuous loop")
    
    args = parser.parse_args()
    
    pipeline = ForecastingPipeline(
        model_name=args.model,
        platforms=args.platforms,
        output_dir=args.output_dir,
        max_questions_per_day=args.max_questions
    )
    
    # We need to instantiate a forecaster model passed to run_iteration
    # For now, we'll import LlamaForecaster if model is llama-like, or BaseForecaster
    # Note: absolute import here or relative if package
    from .models.llama_forecaster import LlamaForecaster
    forecaster = LlamaForecaster(model_name=args.model) 
    
    loop = asyncio.get_event_loop()
    
    if args.run_loop:
        logger.info("Starting continuous loop...")
        while True:
            loop.run_until_complete(pipeline.run_iteration(forecaster))
            # Sleep for some time (e.g. 1 hour)
            import time
            time.sleep(3600)
    else:
        logger.info("Running single iteration...")
        stats = loop.run_until_complete(pipeline.run_iteration(forecaster))
        print(json.dumps(stats, indent=2, default=str))

if __name__ == "__main__":
    main()
