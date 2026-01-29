"""
Reinforcement learning trainer for forecasting models.
Uses TRL (Transformer Reinforcement Learning) library.
"""

import torch
from typing import List, Dict, Any
from dataclasses import dataclass
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead
from transformers import AutoTokenizer
import numpy as np

from ..models import ForecastPrediction
from .rewards import RewardCalculator, RewardType


@dataclass
class TrainingBatch:
    """A batch of predictions with their outcomes."""
    question_ids: List[str]
    questions: List[str]
    contexts: List[str]
    predictions: List[float]
    outcomes: List[bool]
    rewards: List[float]
    query_tensors: List[torch.Tensor] = None
    response_tensors: List[torch.Tensor] = None


class ForecastingRLTrainer:
    """
    RL trainer for forecasting models.
    Uses PPO (Proximal Policy Optimization) algorithm.
    """

    def __init__(
        self,
        model_name: str,
        reward_type: RewardType = RewardType.BRIER,
        learning_rate: float = 1.41e-5,
        batch_size: int = 8,
        mini_batch_size: int = 2,
        gradient_accumulation_steps: int = 1,
        ppo_epochs: int = 4,
        device: str = "auto",
        **kwargs
    ):
        """
        Initialize RL trainer.

        Args:
            model_name: HuggingFace model identifier
            reward_type: Type of reward function to use
            learning_rate: Learning rate for PPO
            batch_size: Batch size for training
            mini_batch_size: Mini-batch size for PPO updates
            gradient_accumulation_steps: Gradient accumulation steps
            ppo_epochs: Number of PPO epochs per batch
            device: Device to use
        """
        self.model_name = model_name
        self.reward_calculator = RewardCalculator(reward_type)

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Create model with value head for PPO
        self.model = AutoModelForCausalLMWithValueHead.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )

        # PPO configuration
        self.ppo_config = PPOConfig(
            learning_rate=learning_rate,
            batch_size=batch_size,
            mini_batch_size=mini_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            ppo_epochs=ppo_epochs,
            optimize_cuda_cache=True,
            **kwargs
        )

        # Create PPO trainer
        self.ppo_trainer = PPOTrainer(
            config=self.ppo_config,
            model=self.model,
            tokenizer=self.tokenizer,
        )

        self.training_history = []

    def _create_prompt(self, question: str, context: str = "") -> str:
        """Create forecasting prompt (same as in LlamaForecaster)."""
        prompt = f"""You are an expert forecaster. Your task is to estimate the probability that the following event will occur.

Question: {question}

"""
        if context:
            prompt += f"""Context:
{context}

"""

        prompt += """Please provide your forecast as a percentage between 0% and 100%.

Your forecast: """
        return prompt

    def prepare_batch(self, batch: TrainingBatch) -> TrainingBatch:
        """
        Prepare a batch for training by tokenizing prompts.
        """
        query_tensors = []

        for question, context in zip(batch.questions, batch.contexts):
            prompt = self._create_prompt(question, context)

            # Tokenize
            tokens = self.tokenizer.encode(prompt, return_tensors="pt")
            query_tensors.append(tokens.squeeze())

        batch.query_tensors = query_tensors
        return batch

    def train_step(self, batch: TrainingBatch) -> Dict[str, float]:
        """
        Perform a single training step on a batch.

        Args:
            batch: Training batch with predictions and outcomes

        Returns:
            Training metrics
        """
        # Prepare batch (tokenize)
        batch = self.prepare_batch(batch)

        # Convert rewards to tensors
        reward_tensors = [
            torch.tensor([reward], dtype=torch.float)
            for reward in batch.rewards
        ]

        # If we don't have response tensors, we need to generate them
        # For now, we'll use a simplified approach
        # In practice, you'd want to save the actual model outputs during prediction

        # Perform PPO update
        stats = self.ppo_trainer.step(
            batch.query_tensors,
            batch.response_tensors or [],
            reward_tensors
        )

        # Calculate additional metrics
        avg_reward = np.mean(batch.rewards)
        avg_prediction = np.mean(batch.predictions)
        accuracy = np.mean([
            (pred > 0.5) == outcome
            for pred, outcome in zip(batch.predictions, batch.outcomes)
        ])

        metrics = {
            "avg_reward": float(avg_reward),
            "avg_prediction": float(avg_prediction),
            "accuracy": float(accuracy),
            **stats
        }

        self.training_history.append(metrics)
        return metrics

    def train_on_resolved_questions(
        self,
        predictions: List[ForecastPrediction],
        questions: List[str],
        contexts: List[str],
        outcomes: List[bool]
    ) -> Dict[str, float]:
        """
        Train on a set of resolved questions.

        Args:
            predictions: Model predictions
            questions: Question texts
            contexts: Question contexts
            outcomes: Actual outcomes

        Returns:
            Training metrics
        """
        # Calculate rewards
        rewards = self.reward_calculator.calculate_batch_rewards(
            [p.probability for p in predictions],
            outcomes
        )

        # Create training batch
        batch = TrainingBatch(
            question_ids=[p.question_id for p in predictions],
            questions=questions,
            contexts=contexts,
            predictions=[p.probability for p in predictions],
            outcomes=outcomes,
            rewards=rewards
        )

        # Train
        metrics = self.train_step(batch)

        # Add reward statistics
        reward_stats = self.reward_calculator.get_statistics()
        metrics.update(reward_stats)

        return metrics

    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

        # Save training history
        import json
        with open(f"{path}/training_history.json", "w") as f:
            json.dump(self.training_history, f, indent=2)

    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        self.model = AutoModelForCausalLMWithValueHead.from_pretrained(path)
        self.tokenizer = AutoTokenizer.from_pretrained(path)

        # Load training history
        import json
        try:
            with open(f"{path}/training_history.json", "r") as f:
                self.training_history = json.load(f)
        except FileNotFoundError:
            pass

    def get_training_stats(self) -> Dict[str, Any]:
        """Get overall training statistics."""
        if not self.training_history:
            return {}

        recent = self.training_history[-10:]  # Last 10 batches

        return {
            "total_batches": len(self.training_history),
            "recent_avg_reward": np.mean([b["avg_reward"] for b in recent]),
            "recent_accuracy": np.mean([b["accuracy"] for b in recent]),
            "reward_trend": "improving" if len(self.training_history) > 1 and
                recent[-1]["avg_reward"] > self.training_history[0]["avg_reward"]
                else "declining",
        }
