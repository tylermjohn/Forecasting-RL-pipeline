"""
Example: Compare different models on the same questions.
Demonstrates the model-agnostic design.
"""

import asyncio
from typing import List
from forecasting_pipeline import (
    ForecastingPipeline,
    LlamaForecaster,
    ForecastQuestion,
    ForecastPrediction,
)


async def compare_models_example():
    """
    Compare different model sizes on the same questions.
    Shows how easy it is to swap models!
    """
    print("=" * 60)
    print("Model Comparison Example")
    print("=" * 60)

    # Define models to compare
    models = [
        ("meta-llama/Llama-3.2-1B", "Llama 1B"),
        ("meta-llama/Llama-3.2-3B", "Llama 3B"),
        # Add more as needed:
        # ("meta-llama/Meta-Llama-3-8B", "Llama 8B"),
    ]

    # Fetch questions (just once)
    print("\n1. Fetching questions from Manifold...")
    pipeline = ForecastingPipeline(
        model_name="dummy",  # Won't be used for fetching
        platforms=["manifold"],
        max_questions_per_day=10,
    )

    questions = await pipeline.fetch_questions()
    print(f"   Found {len(questions)} questions")

    if not questions:
        print("   No questions found. Exiting.")
        return

    # Test each model
    results = {}

    for model_name, display_name in models:
        print(f"\n2. Testing {display_name}...")

        # Create forecaster
        forecaster = LlamaForecaster(
            model_name=model_name,
            load_in_8bit=True,
        )

        # Make predictions
        predictions = []
        for q in questions[:5]:  # Test on first 5 questions
            try:
                pred = forecaster.predict(q.title, q.description)
                predictions.append(pred)
                print(f"   - {q.title[:50]}... → {pred.probability:.1%}")
            except Exception as e:
                print(f"   - Error: {e}")

        results[display_name] = predictions

    # Compare predictions
    print("\n3. Comparison:")
    print("-" * 60)

    for i, q in enumerate(questions[:5]):
        print(f"\nQuestion {i+1}: {q.title[:60]}...")

        for display_name in [name for _, name in models]:
            if display_name in results and i < len(results[display_name]):
                prob = results[display_name][i].probability
                print(f"  {display_name:15s}: {prob:.1%}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    asyncio.run(compare_models_example())
