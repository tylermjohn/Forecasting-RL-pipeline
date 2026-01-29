# RL Forecasting Pipeline

A comprehensive Reinforcement Learning (RL) pipeline for training language models on forecasting questions from platforms like Manifold and Metaculus.

## Features

- **Multi-Platform Support**: Fetch questions from Manifold and Metaculus markets.
- **Model-Agnostic**: Compatible with any Hugging Face causal language model (e.g., Llama 2, Mistral).
- **RL Training**: Optimization using PPO (Proximal Policy Optimization) via the `trl` library.
- **Automated Workflow**: Fetch -> Predict -> Monitor -> Resolve -> Train loop.
- **Extensible**: Modular design for adding new data sources or reward functions.

## Installation

```bash
git clone https://github.com/yourusername/rl-forecasting-pipeline.git
cd rl-forecasting-pipeline
pip install -e .
```

## Usage

### CLI

Run the pipeline using the command-line interface:

```bash
# Run a single iteration
rl-forecasting --model "meta-llama/Llama-2-7b-hf" --max-questions 20

# Run in a continuous loop
rl-forecasting --run-loop --model "meta-llama/Llama-2-7b-hf"
```

### Python API

```python
import asyncio
from rl_forecasting import ForecastingPipeline, LlamaForecaster

async def main():
    pipeline = ForecastingPipeline(
        model_name="meta-llama/Llama-2-7b-hf",
        platforms=["manifold"]
    )
    
    forecaster = LlamaForecaster(model_name="meta-llama/Llama-2-7b-hf")
    
    # Run one cycle
    stats = await pipeline.run_iteration(forecaster)
    print(stats)

if __name__ == "__main__":
    asyncio.run(main())
```

## Structure

- `src/rl_forecasting`: Main package source code.
  - `data_sources/`: Modules for fetching market data.
  - `models/`: Forecaster implementations.
  - `training/`: RL training logic (PPO).
  - `utils/`: Helper utilities.
- `docs/`: Detailed documentation and design notes.

## Configuration

The pipeline can be configured via `config.yaml` (if used) or CLI arguments.
Ensure you have necessary API keys (if applicable) set in your environment or `.env` file.

## License

MIT
