# Forecasting RL Pipeline

A model-agnostic reinforcement learning pipeline for training forecasting models on prediction markets.

## Architecture

The pipeline is designed to work with any language model (1B to 70B+) through a clean interface.

### Components

1. **Data Sources** (`data_sources/`)
   - Manifold Markets scraper
   - Metaculus API wrapper
   - Polymarket data fetcher
   - Generic platform interface

2. **Model Interface** (`models/`)
   - Abstract forecaster class
   - Model-agnostic prediction interface
   - Support for local and API-based models

3. **RL Training** (`training/`)
   - Reward calculation (Brier, log score, calibration)
   - TRL-based training loop
   - Prediction storage and tracking

4. **Pipeline** (`pipeline/`)
   - Automated question collection
   - Resolution checking
   - Training orchestration

## Quick Start

```python
from forecasting_pipeline import ForecastingPipeline
from forecasting_pipeline.models import LlamaForecaster

# Initialize with any model
model = LlamaForecaster(model_name="meta-llama/Llama-3.2-3B")

# Create pipeline
pipeline = ForecastingPipeline(
    model=model,
    platforms=["manifold", "metaculus"],
    resolution_days=7
)

# Run automated training
pipeline.run(days=30)
```

## Features

- ✅ Model-agnostic interface
- ✅ Multiple data sources
- ✅ Automated resolution tracking
- ✅ Multiple reward functions
- ✅ Low compute requirements
- ✅ Easy to extend

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

Edit `config.yaml` to customize:
- Model settings
- Data sources
- Training parameters
- Reward functions
