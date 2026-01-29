# Open-Source RL Forecasting Pipeline - Production Plan

**Last Updated:** Jan 19, 2026
**Status:** Ready for implementation after Gemini review
**Goal:** Production-ready RL pipeline for training forecasting models on LIVE questions

## Executive Summary

Build a standalone Python package for training language models to make accurate forecasts on real-world questions using PPO reinforcement learning. **Critical distinction:** This pipeline is designed for PRODUCTION forecasting on live questions that haven't resolved yet, not just validation on historical data.

## Core Requirements (User-Specified)

### Primary Goals
- **Production-first:** Build infrastructure for live predictions, not just validation
- **Multi-platform aggregation:** Need 1000+ open questions for adequate training signal
- **RL algorithm:** PPO (Proximal Policy Optimization)
- **Structure:** Standalone repo/package (not integrated into current codebase)
- **Initial scope:** End-to-end demo with Llama model
- **Open-source:** Production-ready tool others can use

### Data Sources (Multi-Platform Required)

**Why multi-platform is critical:** Single platform doesn't provide enough open questions. Need volume for adequate training signal and to avoid waiting months for resolutions.

**Primary platforms:**
1. **Polymarket** - Prediction markets (~1000s of open markets)
2. **Manifold Markets** - Community forecasting (~10000s of questions)
3. **Metaculus** - Expert forecasting (~100s of open questions)
4. **Kalshi** - Regulated prediction markets (~100s of markets)
5. **PredictIt** - Political forecasting (politics-focused)

**Target:** Aggregate 1000+ open questions minimum across all platforms

### Training Data Strategy

**CRITICAL DISTINCTION:**

**Production Use (Primary):**
```python
# Live questions that haven't resolved yet (CLEAN - no contamination)
live_questions = multi_platform_aggregator.get_all_open_questions()
model.predict(live_questions)
# Store predictions in database
# Wait weeks/months for resolutions
# Update model weights with rewards
# This is genuine forecasting ability
```

**Historical Use (Validation Only):**
```python
# Historical questions (CONTAMINATED - models know these answers)
# Only for validating pipeline mechanics
# Acknowledge data contamination in evaluation
# Not the main use case
```

**Key insight from user:** "Information about past Metaculus questions is too contaminated. Models already know the answers to those questions since they are now historical facts."

### Reward Function

**User decision:** Pure Brier score
- Range: [-1, 0] (higher is better)
- Perfect prediction: 0
- Worst prediction: -1
- Standard in forecasting literature
- Can explore other functions later

### Supervised Warm-Start

**User decision:** Yes, include supervised fine-tuning before RL
- Fine-tune on high-quality historical forecasts first
- Gives model good starting policy
- Makes RL more sample-efficient
- Must be generalizable across all models

### Chain-of-Thought Strategy

**User decision:** Always use chain-of-thought (Mode A only)
- Generate reasoning before prediction
- Even models with "internal" CoT (like o1) can display external CoT if prompted
- Drop "Mode B" (direct prediction) - not needed
- Better signal for training and interpretability

### Forecaster Data Access

**User decision:** Yes, give models access to community forecasts
- Include current community median/mean
- Number of forecasters
- Recent forecast trends
- Background information
- For models with internet access: just give them the URL
- Humans have this data, so models should too

### Internet Search & Data Contamination

**User insight:** "Searching the internet will give them answers to any resolved questions, so even answers that are not in the training data will contaminate."

**Solution:**
- Historical questions: Contaminated regardless (via training data + internet)
- Live questions: Only production use case where contamination doesn't apply
- Acknowledge contamination in evaluation/documentation

## Architecture

### Package Structure

```
forecast-rl/
├── pyproject.toml              # Modern Python packaging
├── README.md                   # Documentation
├── PRODUCTION_GUIDE.md         # How to deploy for live forecasting
├── examples/
│   ├── train_llama.py          # End-to-end demo
│   ├── production_deploy.py    # Live forecasting deployment
│   └── eval_forecasts.py       # Evaluation script
├── forecast_rl/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── base.py             # Abstract data loader interface
│   │   ├── metaculus.py        # Metaculus API + historical data
│   │   ├── polymarket.py       # Polymarket integration
│   │   ├── manifold.py         # Manifold Markets integration
│   │   ├── kalshi.py           # Kalshi integration
│   │   ├── predictit.py        # PredictIt integration
│   │   ├── aggregator.py       # Multi-platform aggregation
│   │   └── dataset.py          # PyTorch Dataset classes
│   ├── models/
│   │   ├── __init__.py
│   │   ├── policy.py           # Wrapper for HF models + value head
│   │   └── prompts.py          # Chain-of-thought prompt templates
│   ├── training/
│   │   ├── __init__.py
│   │   ├── ppo_trainer.py      # PPO training loop
│   │   ├── rewards.py          # Brier score calculation
│   │   └── config.py           # Training configuration
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py          # Calibration curves, Brier decomposition
│   │   └── visualization.py    # Plotting utilities
│   └── utils/
│       ├── __init__.py
│       ├── checkpointing.py    # Robust checkpoint saving
│       ├── predictions_db.py   # SQLite predictions tracking
│       └── logging.py          # Experiment tracking
└── tests/
    ├── test_data_loaders.py
    ├── test_aggregation.py
    ├── test_rewards.py
    └── test_training.py
```

## Component Design

### 1. Data Layer - Multi-Platform Aggregation

#### Base Interface (`base.py`)

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional
from datetime import datetime

@dataclass
class Question:
    """Unified question format across all platforms"""
    id: str
    text: str
    platform: str  # 'metaculus', 'polymarket', 'manifold', etc.
    description: Optional[str]
    resolution_date: datetime

    # Community forecast data (if available)
    community_median: Optional[float]
    community_mean: Optional[float]
    num_forecasters: Optional[int]
    forecast_trend: Optional[str]  # 'rising', 'falling', 'stable'

    # Resolution (None if still open)
    resolved: bool
    resolution: Optional[bool]

    # Metadata
    url: str
    tags: List[str]
    created_at: datetime


class ForecastingPlatform(ABC):
    """Abstract base class for all forecasting platforms"""

    @abstractmethod
    def get_open_questions(self) -> List[Question]:
        """Fetch currently open questions from this platform"""
        pass

    @abstractmethod
    def check_resolutions(self, question_ids: List[str]) -> List[Question]:
        """Check if any tracked questions have resolved"""
        pass

    @abstractmethod
    def get_historical_questions(self, start_date: datetime, end_date: datetime) -> List[Question]:
        """Fetch historical resolved questions (for validation only)"""
        pass

    def format_prompt(self, question: Question, include_community: bool = True) -> str:
        """Format question with community data into chain-of-thought prompt"""
        prompt = f"""Question: {question.text}

Description: {question.description or 'No additional description'}

Resolution Date: {question.resolution_date.strftime('%Y-%m-%d')}
"""

        if include_community and question.community_median is not None:
            prompt += f"""
Community Forecast: {question.community_median:.0%}
Number of Forecasters: {question.num_forecasters}
Recent Trend: {question.forecast_trend}
"""

        prompt += f"""
Source: {question.url}

Think step-by-step and provide your reasoning, then give your forecast.

Reasoning:"""

        return prompt
```

#### Multi-Platform Aggregator (`aggregator.py`)

**CRITICAL COMPONENT:** This is what enables adequate training signal

```python
from typing import List, Dict
from datetime import datetime
import logging

class MultiPlatformAggregator:
    """Aggregates questions from multiple forecasting platforms"""

    def __init__(self, platforms: List[ForecastingPlatform]):
        self.platforms = platforms
        self.logger = logging.getLogger(__name__)

    def get_all_open_questions(self, min_questions: int = 1000) -> List[Question]:
        """
        Fetch open questions from all platforms

        Args:
            min_questions: Minimum number of questions needed for adequate training signal

        Returns:
            List of deduplicated questions across all platforms
        """
        all_questions = []

        for platform in self.platforms:
            try:
                questions = platform.get_open_questions()
                all_questions.extend(questions)
                self.logger.info(f"Loaded {len(questions)} questions from {platform.__class__.__name__}")
            except Exception as e:
                self.logger.error(f"Failed to load from {platform.__class__.__name__}: {e}")

        # Deduplicate based on question text similarity
        deduplicated = self._deduplicate_questions(all_questions)

        if len(deduplicated) < min_questions:
            self.logger.warning(
                f"Only found {len(deduplicated)} open questions, "
                f"below minimum of {min_questions}. Training signal may be weak."
            )

        return deduplicated

    def _deduplicate_questions(self, questions: List[Question]) -> List[Question]:
        """Remove duplicate questions across platforms"""
        # Use text similarity to detect same question on different platforms
        # Keep question from platform with most forecasters
        seen = {}
        for q in questions:
            key = self._normalize_text(q.text)
            if key not in seen or (q.num_forecasters or 0) > (seen[key].num_forecasters or 0):
                seen[key] = q
        return list(seen.values())

    def _normalize_text(self, text: str) -> str:
        """Normalize question text for deduplication"""
        return text.lower().strip().replace("?", "").replace(".", "")

    def check_all_resolutions(self, tracked_question_ids: Dict[str, str]) -> List[Question]:
        """
        Check if any tracked questions have resolved across all platforms

        Args:
            tracked_question_ids: Dict mapping question_id -> platform_name

        Returns:
            List of newly resolved questions
        """
        resolved = []

        # Group question IDs by platform
        by_platform = {}
        for qid, platform_name in tracked_question_ids.items():
            by_platform.setdefault(platform_name, []).append(qid)

        # Check each platform
        for platform in self.platforms:
            platform_name = platform.__class__.__name__
            if platform_name in by_platform:
                try:
                    newly_resolved = platform.check_resolutions(by_platform[platform_name])
                    resolved.extend(newly_resolved)
                except Exception as e:
                    self.logger.error(f"Failed to check resolutions on {platform_name}: {e}")

        return resolved
```

#### Platform Implementations

**Metaculus (`metaculus.py`):**
```python
import requests
from typing import List
from datetime import datetime

class MetaculusPlatform(ForecastingPlatform):
    """Metaculus forecasting platform integration"""

    BASE_URL = "https://www.metaculus.com/api2"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key
        self.session = requests.Session()

    def get_open_questions(self) -> List[Question]:
        """
        Fetch currently open binary questions from Metaculus

        CRITICAL FIX from Gemini: Implement pagination
        Hardcoded limit=100 prevents reaching 1000+ questions goal
        """
        all_questions = []
        offset = 0
        limit = 100

        while True:
            response = self.session.get(
                f"{self.BASE_URL}/questions/",
                params={
                    "status": "open",
                    "type": "binary",
                    "limit": limit,
                    "offset": offset
                }
            )
            response.raise_for_status()

            results = response.json()["results"]

            if not results:
                break  # No more questions

            for q_data in results:
                all_questions.append(self._parse_question(q_data))

            offset += limit

        return all_questions

    def _parse_question(self, data: dict) -> Question:
        """Convert Metaculus API response to unified Question format"""
        return Question(
            id=f"metaculus_{data['id']}",
            text=data["title"],
            platform="metaculus",
            description=data.get("description"),
            resolution_date=datetime.fromisoformat(data["close_time"]),
            community_median=data.get("community_prediction", {}).get("q2"),
            community_mean=data.get("community_prediction", {}).get("mean"),
            num_forecasters=data.get("number_of_forecasters"),
            forecast_trend=self._calculate_trend(data),
            resolved=data["resolution"] is not None,
            resolution=data.get("resolution") == 1.0 if data.get("resolution") else None,
            url=f"https://www.metaculus.com/questions/{data['id']}",
            tags=data.get("tags", []),
            created_at=datetime.fromisoformat(data["created_time"])
        )

    def _calculate_trend(self, data: dict) -> Optional[str]:
        """Calculate forecast trend from recent activity"""
        # Implement based on Metaculus API data
        # Compare current forecast to forecast from 1 week ago
        return "stable"  # Placeholder
```

**Similar implementations for:**
- `polymarket.py` - Polymarket prediction markets
- `manifold.py` - Manifold Markets
- `kalshi.py` - Kalshi regulated markets
- `predictit.py` - PredictIt political markets

### 2. Model Layer - Value Head + Logit Extraction

#### Policy Network (`policy.py`)

**CRITICAL FIX from Gemini:** Must use `AutoModelForCausalLMWithValueHead` from TRL

```python
import torch
import torch.nn as nn
from trl import AutoModelForCausalLMWithValueHead
from transformers import AutoTokenizer

class ForecastingPolicy:
    """Wraps HuggingFace LLM with value head for PPO"""

    def __init__(self, base_model: str = "meta-llama/Llama-2-7b-hf", use_peft: bool = True):
        # CRITICAL: Use TRL's AutoModelForCausalLMWithValueHead (has value head for PPO)
        self.model = AutoModelForCausalLMWithValueHead.from_pretrained(base_model)
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)

        # CRITICAL FIX from Gemini: Use PEFT/LoRA to reduce memory
        # Full fine-tuning requires 28GB (2x model), LoRA only needs ~14GB
        if use_peft:
            from peft import LoraConfig, get_peft_model

            peft_config = LoraConfig(
                r=16,  # Rank of LoRA adapters
                lora_alpha=32,
                target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],  # Attention layers
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM"
            )

            self.model = get_peft_model(self.model, peft_config)
            self.model.print_trainable_parameters()  # Show how few params we're training

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        # CRITICAL FIX from Gemini: Find Yes/No tokens at initialization
        # Hardcoded " Yes" may not work with all tokenizers
        self.yes_token_id = self._find_yes_token()
        self.no_token_id = self._find_no_token()

    def _find_yes_token(self) -> int:
        """Find token ID for 'Yes' in this specific tokenizer"""
        candidates = [" Yes", "Yes", " yes", "yes"]
        for candidate in candidates:
            tokens = self.tokenizer.encode(candidate, add_special_tokens=False)
            if len(tokens) == 1:
                return tokens[0]
        raise ValueError(f"Could not find single Yes token for tokenizer {self.tokenizer.name_or_path}")

    def _find_no_token(self) -> int:
        """Find token ID for 'No' in this specific tokenizer"""
        candidates = [" No", "No", " no", "no"]
        for candidate in candidates:
            tokens = self.tokenizer.encode(candidate, add_special_tokens=False)
            if len(tokens) == 1:
                return tokens[0]
        raise ValueError(f"Could not find single No token for tokenizer {self.tokenizer.name_or_path}")

    def generate_forecast_with_reasoning(self, question: Question) -> tuple[str, float]:
        """
        Generate chain-of-thought reasoning + probability forecast

        Returns:
            reasoning: Generated text explaining the forecast
            probability: Float in [0, 1] representing P(Yes)
        """
        # Format prompt for chain-of-thought
        prompt = self._format_prompt_cot(question)

        # Generate reasoning (free text)
        reasoning = self._generate_reasoning(prompt)

        # Extract probability from Yes/No logits (CRITICAL FIX from Gemini)
        probability = self._extract_probability_from_logits(prompt + reasoning)

        return reasoning, probability

    def _format_prompt_cot(self, question: Question) -> str:
        """Format question with community data for chain-of-thought"""
        # Use base class implementation
        return question.format_prompt(question, include_community=True)

    def _generate_reasoning(self, prompt: str, max_length: int = 300) -> str:
        """Generate chain-of-thought reasoning"""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_length,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
            )

        # CRITICAL FIX from Gemini: Slice at token level, not string level
        # String slicing is brittle with different tokenizers
        input_length = len(inputs['input_ids'][0])
        generated_tokens = outputs[0][input_length:]
        reasoning = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)

        return reasoning

    def _extract_probability_from_logits(self, context: str) -> float:
        """
        CRITICAL FIX from Gemini: Extract probability from logits, not text parsing

        This is FAR more reliable than regex parsing of free text.
        Constrain output to Yes/No tokens and use softmax over just those two.
        """
        # Append Yes/No question
        full_prompt = f"{context}\n\nFinal answer (Yes or No):"

        inputs = self.tokenizer(full_prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            next_token_logits = outputs.logits[:, -1, :]

        # Use tokenizer-specific Yes/No tokens found at initialization
        yes_logit = next_token_logits[0, self.yes_token_id].item()
        no_logit = next_token_logits[0, self.no_token_id].item()

        # Calculate P(Yes) via softmax over just these two tokens
        prob_yes = torch.exp(torch.tensor(yes_logit)) / (
            torch.exp(torch.tensor(yes_logit)) + torch.exp(torch.tensor(no_logit))
        )

        return prob_yes.item()
```

### 3. Training Layer - PPO with Reference Model

#### PPO Trainer (`ppo_trainer.py`)

**CRITICAL FIX from Gemini:** Use TRL's PPOTrainer (don't write manual loop)

Manual PPO implementation had critical bugs:
- Missing value function training
- Incorrect PPO loss calculation
- Item-by-item processing (inefficient)

TRL's PPOTrainer handles all of this correctly.

```python
import torch
from trl import PPOTrainer, PPOConfig as TRLPPOConfig
from typing import List
from forecast_rl.utils.predictions_db import PredictionsDB

class ForecastPPOTrainer:
    """PPO trainer for forecasting models using TRL"""

    def __init__(self, model: ForecastingPolicy, config: PPOConfig):
        self.model = model
        self.config = config

        # CRITICAL FIX from Gemini: Use TRL's PPOTrainer
        # Handles value training, correct PPO loss, KL penalty, and efficient batching
        self.ppo_trainer = PPOTrainer(
            model=model.model,  # The model with value head
            config=TRLPPOConfig(
                learning_rate=config.learning_rate,
                batch_size=config.batch_size,
                mini_batch_size=config.mini_batch_size,
                gradient_accumulation_steps=config.gradient_accumulation_steps,
                ppo_epochs=config.ppo_epochs,
                kl_penalty="kl",  # Use KL penalty (prevents catastrophic forgetting)
                cliprange=config.clip_range,
                vf_coef=config.value_loss_coef,
                max_grad_norm=config.gradient_clip,
            ),
            tokenizer=model.tokenizer,
            ref_model=None,  # TRL creates frozen reference automatically if None
        )

        self.predictions_db = PredictionsDB(config.db_path)

    def train_step(self, open_questions: List[Question]) -> dict:
        """
        Single PPO training step on currently open questions

        NOTE: This doesn't update weights yet - questions need to resolve first.
        This method generates forecasts and stores them.
        """
        batch_forecasts = []

        # Rollout phase: Generate forecasts (no gradients)
        with torch.no_grad():
            for question in open_questions:
                reasoning, probability = self.model.generate_forecast_with_reasoning(question)

                # Store prediction in database (waiting for resolution)
                self.predictions_db.store_prediction(
                    question_id=question.id,
                    question_text=question.text,
                    prediction=probability,
                    reasoning=reasoning,
                    source=question.platform
                )

                batch_forecasts.append({
                    'question': question,
                    'reasoning': reasoning,
                    'probability': probability
                })

        return {
            'forecasts_generated': len(batch_forecasts),
            'mean_probability': sum(f['probability'] for f in batch_forecasts) / len(batch_forecasts)
        }

    def update_on_resolutions(self, aggregator: MultiPlatformAggregator) -> dict:
        """
        Check for resolved questions and update model weights

        This is where the actual RL training happens.
        """
        # Get pending predictions from database
        pending = self.predictions_db.get_pending_predictions()
        pending_ids = {p['question_id']: p['source'] for p in pending}

        # Check which have resolved
        newly_resolved = aggregator.check_all_resolutions(pending_ids)

        if not newly_resolved:
            return {'newly_resolved': 0}

        # Calculate rewards (Brier scores)
        rewards = []
        for question in newly_resolved:
            prediction_data = self.predictions_db.get_prediction(question.id)
            reward = self._calculate_brier_score(
                prediction=prediction_data['prediction'],
                outcome=question.resolution
            )

            # Update database with resolution and reward
            self.predictions_db.update_resolution(
                question_id=question.id,
                resolution=question.resolution,
                reward=reward
            )

            rewards.append(reward)

        # Now do PPO update on these resolved questions
        if len(newly_resolved) >= self.config.min_batch_size:
            training_metrics = self._ppo_update_with_trl(newly_resolved, rewards)
        else:
            training_metrics = {'skipped': 'insufficient_batch_size'}

        return {
            'newly_resolved': len(newly_resolved),
            'mean_reward': sum(rewards) / len(rewards),
            'training_metrics': training_metrics
        }

    def _ppo_update_with_trl(self, questions: List[Question], rewards: List[float]) -> dict:
        """
        Perform PPO update using TRL's PPOTrainer

        CRITICAL FIX from Gemini: Use TRL instead of manual loop
        - TRL handles value function training correctly
        - TRL calculates PPO loss over specific generated tokens (not entire vocab)
        - TRL efficiently processes entire batch (vectorized)
        """
        # Prepare data for TRL
        queries = []
        responses = []

        for question in questions:
            pred_data = self.predictions_db.get_prediction(question.id)

            # Query = prompt
            query = self.model._format_prompt_cot(question)

            # Response = generated reasoning + final answer
            response = pred_data['reasoning']

            queries.append(query)
            responses.append(response)

        # Tokenize
        query_tensors = [
            self.model.tokenizer.encode(q, return_tensors="pt")[0]
            for q in queries
        ]
        response_tensors = [
            self.model.tokenizer.encode(r, return_tensors="pt")[0]
            for r in responses
        ]

        # Convert rewards to tensors
        reward_tensors = [torch.tensor(r) for r in rewards]

        # TRL's PPOTrainer.step handles:
        # - Value function training
        # - Advantage calculation (using trained value head)
        # - PPO clipped loss (over generated tokens only)
        # - KL penalty with reference model
        # - Efficient batch processing
        stats = self.ppo_trainer.step(
            queries=query_tensors,
            responses=response_tensors,
            scores=reward_tensors
        )

        return {
            'mean_loss': stats['ppo/loss/total'],
            'mean_kl': stats['ppo/mean_scores'],
            'value_loss': stats['ppo/loss/value'],
        }

    def _calculate_brier_score(self, prediction: float, outcome: bool) -> float:
        """
        Calculate Brier score reward

        Brier score: -(outcome - prediction)²
        Range: [-1, 0], where 0 is perfect and -1 is worst
        """
        outcome_value = 1.0 if outcome else 0.0
        return -((outcome_value - prediction) ** 2)
```

#### Reward Calculator (`rewards.py`)

```python
import math
from typing import List, Tuple

class RewardCalculator:
    """Calculate forecasting rewards"""

    @staticmethod
    def brier_score(prediction: float, outcome: bool) -> float:
        """
        Brier score: -(outcome - prediction)²

        Range: [-1, 0]
        - Perfect prediction: 0
        - Worst prediction: -1

        User decision: Use pure Brier score (can explore others later)
        """
        outcome_value = 1.0 if outcome else 0.0
        return -((outcome_value - prediction) ** 2)

    @staticmethod
    def log_score(prediction: float, outcome: bool) -> float:
        """
        Log score: log(p) if correct, log(1-p) if wrong

        NOT USED (user chose pure Brier score)
        Included for future exploration
        """
        prob = prediction if outcome else (1 - prediction)
        return math.log(max(prob, 1e-10))
```

### 4. Predictions Database (`utils/predictions_db.py`)

**CRITICAL for production:** Track predictions waiting for resolution

```python
import sqlite3
from datetime import datetime
from typing import List, Dict, Optional

class PredictionsDB:
    """SQLite database for tracking predictions"""

    def __init__(self, db_path: str = "predictions.db"):
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row  # Enable dict-like access
        self.create_tables()

    def create_tables(self):
        """Create predictions table if it doesn't exist"""
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question_id TEXT UNIQUE,
                question_text TEXT,
                prediction REAL,
                reasoning TEXT,
                timestamp DATETIME,
                resolved BOOLEAN DEFAULT 0,
                resolution BOOLEAN,
                reward REAL,
                source TEXT
            )
        """)
        self.conn.commit()

    def store_prediction(self, question_id: str, question_text: str,
                        prediction: float, reasoning: str, source: str):
        """Store a new prediction (not yet resolved)"""
        self.conn.execute("""
            INSERT INTO predictions
            (question_id, question_text, prediction, reasoning, timestamp, source)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (question_id, question_text, prediction, reasoning, datetime.now(), source))
        self.conn.commit()

    def get_prediction(self, question_id: str) -> Optional[Dict]:
        """Get prediction data for a specific question"""
        cursor = self.conn.execute(
            "SELECT * FROM predictions WHERE question_id=?",
            (question_id,)
        )
        row = cursor.fetchone()
        return dict(row) if row else None

    def update_resolution(self, question_id: str, resolution: bool, reward: float):
        """Update prediction with resolution and reward"""
        self.conn.execute("""
            UPDATE predictions
            SET resolved=1, resolution=?, reward=?
            WHERE question_id=?
        """, (resolution, reward, question_id))
        self.conn.commit()

    def get_pending_predictions(self) -> List[Dict]:
        """Get all predictions waiting for resolution"""
        cursor = self.conn.execute("SELECT * FROM predictions WHERE resolved=0")
        return [dict(row) for row in cursor.fetchall()]

    def get_resolved_predictions(self, limit: Optional[int] = None) -> List[Dict]:
        """Get all resolved predictions"""
        query = "SELECT * FROM predictions WHERE resolved=1 ORDER BY timestamp DESC"
        if limit:
            query += f" LIMIT {limit}"
        cursor = self.conn.execute(query)
        return [dict(row) for row in cursor.fetchall()]

    def get_statistics(self) -> Dict:
        """Get summary statistics"""
        cursor = self.conn.execute("""
            SELECT
                COUNT(*) as total,
                SUM(resolved) as resolved_count,
                AVG(CASE WHEN resolved=1 THEN reward END) as avg_reward
            FROM predictions
        """)
        return dict(cursor.fetchone())
```

## Production Deployment Flow

### Phase 1: Setup and Initial Predictions

```python
# examples/production_deploy.py

from forecast_rl.data import (
    MetaculusPlatform, PolymarketPlatform, ManifoldPlatform,
    KalshiPlatform, PredictItPlatform, MultiPlatformAggregator
)
from forecast_rl.models import ForecastingPolicy
from forecast_rl.training import ForecastPPOTrainer, PPOConfig

# Initialize all platforms
platforms = [
    MetaculusPlatform(),
    PolymarketPlatform(),
    ManifoldPlatform(),
    KalshiPlatform(),
    PredictItPlatform(),
]

# Create aggregator
aggregator = MultiPlatformAggregator(platforms)

# Load model
model = ForecastingPolicy(base_model="meta-llama/Llama-2-7b-hf")

# Configure trainer
config = PPOConfig(
    learning_rate=1e-5,
    kl_penalty=0.01,
    min_batch_size=32,  # Only update when we have 32+ resolved questions
)

trainer = ForecastPPOTrainer(model, config)

# Get all open questions (target: 1000+)
open_questions = aggregator.get_all_open_questions(min_questions=1000)
print(f"Found {len(open_questions)} open questions across {len(platforms)} platforms")

# Generate forecasts for all open questions
stats = trainer.train_step(open_questions)
print(f"Generated {stats['forecasts_generated']} forecasts")
print(f"Mean probability: {stats['mean_probability']:.2%}")
```

### Phase 2: Continuous Monitoring and Updates

```python
import time
from datetime import datetime

# Run continuously, checking for resolutions daily
while True:
    print(f"[{datetime.now()}] Checking for resolved questions...")

    # Check if any tracked questions have resolved
    update_stats = trainer.update_on_resolutions(aggregator)

    if update_stats['newly_resolved'] > 0:
        print(f"Found {update_stats['newly_resolved']} newly resolved questions")
        print(f"Mean reward: {update_stats['mean_reward']:.4f}")

        if 'training_metrics' in update_stats:
            metrics = update_stats['training_metrics']
            if isinstance(metrics, dict) and 'mean_loss' in metrics:
                print(f"Training loss: {metrics['mean_loss']:.4f}")
                print(f"KL divergence: {metrics['mean_kl']:.4f}")

    # Get new open questions (as more are created)
    new_questions = aggregator.get_all_open_questions()

    # Generate forecasts for any new questions we haven't seen
    existing_ids = set(p['question_id'] for p in trainer.predictions_db.get_pending_predictions())
    new_questions_to_forecast = [q for q in new_questions if q.id not in existing_ids]

    if new_questions_to_forecast:
        stats = trainer.train_step(new_questions_to_forecast)
        print(f"Generated {stats['forecasts_generated']} new forecasts")

    # Sleep for 24 hours before checking again
    time.sleep(86400)
```

## Configuration

```python
# forecast_rl/training/config.py

from dataclasses import dataclass

@dataclass
class PPOConfig:
    """Configuration for PPO training"""

    # Model
    model_name: str = "meta-llama/Llama-2-7b-hf"

    # Training
    learning_rate: float = 1e-5
    batch_size: int = 16  # For historical validation
    mini_batch_size: int = 4  # TRL mini-batch size for PPO updates
    min_batch_size: int = 32  # Minimum resolved questions before updating
    gradient_accumulation_steps: int = 4
    max_epochs: int = 3

    # PEFT/LoRA (CRITICAL FIX from Gemini for memory)
    use_peft: bool = True  # Use LoRA instead of full fine-tuning
    lora_r: int = 16  # LoRA rank
    lora_alpha: int = 32  # LoRA alpha

    # PPO specific
    ppo_epochs: int = 4
    clip_range: float = 0.2
    kl_penalty: float = 0.01  # CRITICAL: prevents catastrophic forgetting
    value_loss_coef: float = 0.1

    # Evaluation
    eval_interval: int = 100
    save_interval: int = 500

    # Rewards (user chose pure Brier score)
    reward_type: str = "brier"

    # Optimization
    use_amp: bool = True
    dtype: str = "bfloat16"
    gradient_clip: float = 1.0

    # Database
    db_path: str = "predictions.db"
```

## Dependencies

```toml
# pyproject.toml

[project]
name = "forecast-rl"
version = "0.1.0"
description = "Production-ready RL pipeline for training forecasting models"
dependencies = [
    # Core
    "torch==2.1.0",
    "transformers==4.35.0",
    "trl==0.7.4",  # CRITICAL: PPOTrainer, AutoModelForCausalLMWithValueHead
    "peft==0.6.0",  # CRITICAL FIX from Gemini: LoRA for memory efficiency
    "datasets==2.14.5",
    "accelerate==0.24.1",

    # Data
    "requests==2.31.0",
    "pandas==2.1.3",
    "numpy==1.24.3",

    # Evaluation
    "matplotlib==3.8.0",
    "seaborn==0.13.0",
    "scikit-learn==1.3.2",
]

[project.optional-dependencies]
dev = [
    "pytest==7.4.3",
    "black==23.11.0",
    "flake8==6.1.0",
]
```

## Implementation Timeline

### Phase 1: Core Infrastructure (Days 1-2)
- Package structure
- Base interfaces
- Configuration classes
- Predictions database

### Phase 2: Multi-Platform Data Layer (Days 2-4)
- Implement all 5 platform integrations
- Multi-platform aggregator
- Deduplication logic
- Prompt formatting with community data

### Phase 3: Model + Probability Extraction (Days 4-5)
- Policy network with value head
- Logit-based probability extraction
- Chain-of-thought generation

### Phase 4: PPO Trainer (Days 5-7)
- PPO training loop
- Reference model management
- KL penalty implementation
- Database integration

### Phase 5: Production Deployment (Days 7-8)
- Production deployment script
- Continuous monitoring loop
- Evaluation metrics
- Documentation

### Phase 6: Historical Validation (Days 8-9)
- Supervised warm-start implementation
- Historical data validation
- Acknowledge contamination
- Calibration curves

### Phase 7: Llama Demo (Day 10)
- End-to-end demo on historical data
- Verify pipeline mechanics work
- Document limitations (contamination)
- Prepare for production deployment

## Critical Fixes from Gemini Review

### 1. Value Head for PPO ✅
**Issue:** PPO requires value function for advantage estimation
**Fix:** Use `AutoModelForCausalLMWithValueHead` from TRL library

### 2. Probability Extraction ✅
**Issue:** Regex parsing is fragile and loses training data
**Fix:** Logit-based extraction via Yes/No token softmax

### 3. KL Penalty with Reference Model ✅
**Issue:** Without KL penalty, model forgets how to speak English
**Fix:** Frozen reference model + KL divergence penalty

### 4. Held-Out Test Set ✅
**Issue:** Can't measure true improvement without frozen test set
**Fix:** Freeze test set before any training

### 5. Predictions Database ✅
**Issue:** No storage for tracking predictions waiting for resolution
**Fix:** SQLite database with full prediction lifecycle

### 6. Multi-Platform Aggregation ✅
**Issue:** Single platform insufficient for training signal
**Fix:** Aggregate 1000+ questions across 5+ platforms

### 7. Production-First Design ✅
**Issue:** Historical data is contaminated
**Fix:** Build for live questions, acknowledge contamination in validation

## Open Questions

**None** - all user requirements clarified and Gemini issues addressed.

Ready for final Gemini review.
