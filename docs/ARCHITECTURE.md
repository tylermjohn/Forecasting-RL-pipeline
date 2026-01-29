# Forecasting Pipeline Architecture

## Overview

This is a **model-agnostic** reinforcement learning pipeline for training forecasting models on prediction markets. It works with any language model from 1B to 70B+ parameters.

## Design Principles

1. **Model Agnostic**: Works with any model through the `BaseForecaster` interface
2. **Platform Agnostic**: Supports multiple prediction markets through unified API
3. **Low Compute**: Optimized for running on consumer hardware
4. **Automated**: Can run continuously with minimal intervention
5. **Extensible**: Easy to add new models, platforms, or reward functions

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────┐
│                  Forecasting Pipeline                   │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  ┌──────────────┐  ┌──────────────┐  ┌─────────────┐  │
│  │   Manifold   │  │  Metaculus   │  │ Polymarket  │  │
│  │  (API Data)  │  │  (API Data)  │  │ (API Data)  │  │
│  └──────┬───────┘  └──────┬───────┘  └──────┬──────┘  │
│         │                 │                  │          │
│         └─────────────────┴──────────────────┘          │
│                           │                             │
│                    ┌──────▼──────┐                      │
│                    │ Data Sources │                     │
│                    │  (Unified)   │                     │
│                    └──────┬───────┘                     │
│                           │                             │
│                    ┌──────▼──────┐                      │
│                    │   Filters   │                      │
│                    │  (Quality)   │                     │
│                    └──────┬───────┘                     │
│                           │                             │
│         ┌─────────────────┴─────────────────┐           │
│         │                                   │           │
│  ┌──────▼──────┐                   ┌────────▼───────┐  │
│  │   Model     │                   │  Predictions   │  │
│  │ (Any size)  │ ───────────────>  │   Storage      │  │
│  │ 1B - 70B+   │                   └────────┬───────┘  │
│  └─────────────┘                            │          │
│                                              │          │
│                                    ┌─────────▼───────┐  │
│                                    │   Resolution    │  │
│                                    │    Checking     │  │
│                                    └─────────┬───────┘  │
│                                              │          │
│                                    ┌─────────▼───────┐  │
│                                    │  RL Training    │  │
│                                    │  (PPO/TRL)      │  │
│                                    └─────────────────┘  │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

## Components

### 1. Data Sources (`data_sources/`)

**Purpose**: Fetch and normalize questions from multiple platforms

**Key Classes**:
- `DataSource`: Abstract base class
- `ManifoldDataSource`: Manifold Markets implementation
- `MetaculusDataSource`: Metaculus implementation
- `ForecastQuestion`: Unified question representation

**Design**:
- Each platform implements the same interface
- Questions are normalized to a common format
- Platform-specific details are abstracted away

### 2. Models (`models/`)

**Purpose**: Model-agnostic forecasting interface

**Key Classes**:
- `BaseForecaster`: Abstract forecaster interface
- `LlamaForecaster`: Llama implementation
- `ForecastPrediction`: Standardized prediction format

**Design**:
- Works with ANY model through simple interface
- Easy to add new models (GPT, Claude, custom, etc.)
- Predictions are always in standard format

**Example: Adding a New Model**:
```python
class GPTForecaster(BaseForecaster):
    def predict(self, question, context):
        # Your implementation
        return ForecastPrediction(...)
```

### 3. Training (`training/`)

**Purpose**: RL training with multiple reward functions

**Key Classes**:
- `RewardCalculator`: Computes rewards from outcomes
- `ForecastingRLTrainer`: PPO-based RL trainer

**Reward Functions**:
- **Brier Score**: Standard scoring rule (default)
- **Log Score**: Rewards confident correct predictions
- **Calibration**: Measures prediction calibration
- **Combined**: Weighted combination of above

**Design**:
- Uses TRL library for stability
- PPO algorithm for sample efficiency
- Tracks training history and metrics

### 4. Filtering (`utils/`)

**Purpose**: Select high-quality training questions

**Key Classes**:
- `QuestionFilter`: Configurable quality filter
- Category-specific filters (sports, economics, tech)

**Heuristics**:
- **Clean resolution**: Clear objective criteria
- **Engagement**: Minimum traders/volume
- **Timing**: Fast resolution for quick feedback
- **Content**: Avoid subjective/compound questions

**Design**:
- Extensible filter system
- Ranking by training value
- Category-specific presets

### 5. Pipeline (`pipeline/`)

**Purpose**: Orchestrate the entire process

**Key Classes**:
- `ForecastingPipeline`: Main coordinator

**Flow**:
1. Fetch questions from platforms
2. Filter for quality
3. Make predictions with model
4. Store predictions
5. Check for resolutions
6. Calculate rewards
7. Update model with RL
8. Save checkpoints

**Design**:
- Fully automated
- Handles errors gracefully
- Tracks all predictions
- Saves progress continuously

## Key Design Decisions

### Model Agnosticism

The pipeline never imports specific model libraries directly. Instead:

```python
# ❌ Bad: Pipeline depends on specific model
from transformers import LlamaForCausalLM

# ✅ Good: Pipeline uses abstract interface
from models import BaseForecaster
```

This means you can:
- Swap 1B → 3B → 70B models with no code changes
- Compare models easily
- Use API-based models (GPT-4, Claude)
- Mix different model types

### Reward Functions

Three reward types with different properties:

| Reward Type   | Best For                  | Properties               |
|---------------|---------------------------|--------------------------|
| Brier         | General forecasting       | Standard, well-studied   |
| Log Score     | High confidence scenarios | Rewards bold predictions |
| Calibration   | Long-term accuracy        | Improves over time       |
| Combined      | Balanced performance      | Best overall             |

### Training Strategy

**Cold Start Problem**: Models need baseline forecasting ability

**Solutions**:
1. Start with capable base model (Llama 3B+)
2. Optional: Pre-train on historical data
3. Use simple questions first (sports, weather)
4. Gradually add complex questions

**Training Loop**:
```python
while True:
    questions = fetch_new_questions()
    predictions = model.predict(questions)
    store_predictions(predictions)

    resolved = check_resolutions()
    if len(resolved) >= batch_size:
        rewards = calculate_rewards(resolved)
        model.update(rewards)  # RL step
        save_checkpoint()

    sleep(24 hours)
```

## Performance Characteristics

### Compute Requirements

| Model Size | Memory    | Inference Time | Training Time |
|------------|-----------|----------------|---------------|
| 1B         | ~2 GB     | 1-2 sec/pred   | ~5 min/batch  |
| 3B         | ~6 GB     | 2-3 sec/pred   | ~10 min/batch |
| 8B         | ~16 GB    | 5-10 sec/pred  | ~30 min/batch |

**Optimizations**:
- 8-bit quantization (50% memory reduction)
- 4-bit quantization (75% memory reduction)
- Batch processing
- Caching

### Data Efficiency

**Questions Needed**:
- **Minimum**: 50-100 resolved questions
- **Good**: 500-1000 resolved questions
- **Excellent**: 5000+ resolved questions

**Time to Resolution**:
- Sports: 1-2 days
- Weather: 1-7 days
- Economics: 7-30 days
- Long-term: 30+ days

**Recommendation**: Start with fast-resolving categories

## Extension Points

### Adding New Platforms

1. Implement `DataSource` interface
2. Add to `data_sources/` directory
3. Register in pipeline

```python
class NewPlatformDataSource(DataSource):
    async def fetch_questions(self, ...):
        # Implementation
        pass
```

### Adding New Models

1. Implement `BaseForecaster` interface
2. Add to `models/` directory

```python
class NewModelForecaster(BaseForecaster):
    def predict(self, question, context):
        # Implementation
        return ForecastPrediction(...)
```

### Adding New Reward Functions

1. Add function to `training/rewards.py`
2. Add to `RewardType` enum

```python
def new_reward(prediction, outcome):
    # Implementation
    return reward_value
```

## Future Enhancements

### Planned Features

1. **Multi-modal inputs**: Images, charts, news articles
2. **Ensemble predictions**: Combine multiple models
3. **Active learning**: Prioritize uncertain questions
4. **Meta-learning**: Learn to learn from feedback
5. **Explanation generation**: Why did the model predict X?

### Advanced Training

1. **Curriculum learning**: Progress from easy to hard
2. **Transfer learning**: Pre-train on related tasks
3. **Multi-task**: Forecast multiple question types
4. **Adversarial training**: Robustness to edge cases

## References

- TRL Library: https://github.com/huggingface/trl
- Manifold API: https://docs.manifold.markets/api
- Metaculus API: https://www.metaculus.com/api/
- Brier Score: https://en.wikipedia.org/wiki/Brier_score
- PPO Algorithm: https://arxiv.org/abs/1707.06347
