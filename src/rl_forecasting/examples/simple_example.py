"""
Simple example: Run the forecasting pipeline manually.
Good for testing and understanding the components.
"""

import asyncio
from forecasting_pipeline import (
    ForecastingPipeline,
    LlamaForecaster,
    RewardType,
    QuestionFilter,
)


async def main():
    """
    Simple manual pipeline run.
    """
    print("=" * 60)
    print("Forecasting Pipeline - Simple Example")
    print("=" * 60)

    # Create a forecaster (model-agnostic!)
    # You can swap this for any model: 1B, 3B, 8B, 70B, etc.
    print("\n1. Initializing Llama 3.2 3B forecaster...")
    forecaster = LlamaForecaster(
        model_name="meta-llama/Llama-3.2-3B",
        load_in_8bit=True,  # Use 8-bit for low compute
    )

    # Create a question filter
    print("\n2. Setting up question filter...")
    question_filter = QuestionFilter(
        min_traders=5,
        max_days_until_resolution=7,
        binary_only=True,
    )

    # Create the pipeline
    print("\n3. Creating forecasting pipeline...")
    pipeline = ForecastingPipeline(
        model_name="meta-llama/Llama-3.2-3B",
        platforms=["manifold"],  # Start with just Manifold
        reward_type=RewardType.BRIER,
        question_filter=question_filter,
        output_dir="./forecast_output",
        max_questions_per_day=20,
    )

    # Fetch questions
    print("\n4. Fetching questions from Manifold...")
    questions = await pipeline.fetch_questions()
    print(f"   Found {len(questions)} high-quality questions")

    if questions:
        print("\n   Example question:")
        q = questions[0]
        print(f"   - Title: {q.title}")
        print(f"   - Resolves: {q.resolve_time}")
        print(f"   - Traders: {q.num_traders}")

    # Make predictions
    print("\n5. Making predictions...")
    if questions:
        predictions = await pipeline.make_predictions(questions[:5], forecaster)
        print(f"   Made {len(predictions)} predictions")

        print("\n   Example prediction:")
        p = predictions[0]
        print(f"   - Probability: {p.probability:.1%}")
        print(f"   - Reasoning: {p.reasoning[:100]}...")

    # Check resolutions
    print("\n6. Checking for resolved questions...")
    resolved = await pipeline.check_resolutions()
    print(f"   Found {len(resolved)} newly resolved questions")

    # Train if we have resolved questions
    if len(resolved) >= 3:
        print("\n7. Training on resolved questions...")
        metrics = await pipeline.train_on_resolved(resolved)
        print(f"   Training metrics:")
        print(f"   - Average reward: {metrics.get('avg_reward', 'N/A')}")
        print(f"   - Accuracy: {metrics.get('accuracy', 'N/A'):.1%}")

    # Show statistics
    print("\n8. Pipeline statistics:")
    stats = pipeline.get_statistics()
    for key, value in stats.items():
        print(f"   - {key}: {value}")

    print("\n" + "=" * 60)
    print("Example complete!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
