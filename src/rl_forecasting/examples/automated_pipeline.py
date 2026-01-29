"""
Automated pipeline: Runs continuously, checking for new questions
and resolutions daily.
"""

import asyncio
from datetime import datetime
import logging
from forecasting_pipeline import (
    ForecastingPipeline,
    LlamaForecaster,
    RewardType,
    QuestionFilter,
)


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


async def run_continuous_pipeline(
    model_name: str = "meta-llama/Llama-3.2-3B",
    check_interval_hours: int = 24,
    max_iterations: int = None,
):
    """
    Run the forecasting pipeline continuously.

    Args:
        model_name: Model to use (can be any size!)
        check_interval_hours: Hours between iterations
        max_iterations: Maximum iterations (None = infinite)
    """
    logger.info("Starting automated forecasting pipeline")
    logger.info(f"Model: {model_name}")
    logger.info(f"Check interval: {check_interval_hours} hours")

    # Initialize forecaster
    logger.info("Loading model...")
    forecaster = LlamaForecaster(
        model_name=model_name,
        load_in_8bit=True,
    )

    # Create pipeline
    pipeline = ForecastingPipeline(
        model_name=model_name,
        platforms=["manifold", "metaculus"],
        reward_type=RewardType.COMBINED,  # Use combined reward
        question_filter=QuestionFilter(
            min_traders=5,
            max_days_until_resolution=7,
            binary_only=True,
        ),
        output_dir="./automated_forecast_output",
        max_questions_per_day=50,
        training_batch_size=8,
    )

    iteration = 0
    while max_iterations is None or iteration < max_iterations:
        iteration += 1
        logger.info(f"\n{'='*60}")
        logger.info(f"Iteration {iteration} - {datetime.now()}")
        logger.info(f"{'='*60}")

        try:
            # Run one iteration
            stats = await pipeline.run_iteration(forecaster)

            # Log results
            logger.info(f"Iteration {iteration} results:")
            logger.info(f"  - New questions: {stats['new_questions']}")
            logger.info(f"  - New predictions: {stats['new_predictions']}")
            logger.info(f"  - Newly resolved: {stats['newly_resolved']}")

            if stats['training_metrics']:
                logger.info(f"  - Training metrics:")
                for key, value in stats['training_metrics'].items():
                    logger.info(f"    * {key}: {value}")

            # Show overall statistics
            overall_stats = pipeline.get_statistics()
            logger.info(f"\nOverall statistics:")
            logger.info(f"  - Total predictions: {overall_stats['total_predictions']}")
            logger.info(f"  - Resolved: {overall_stats['resolved']}")
            logger.info(f"  - Pending: {overall_stats['pending']}")

        except Exception as e:
            logger.error(f"Error in iteration {iteration}: {e}", exc_info=True)

        # Wait until next iteration
        if max_iterations is None or iteration < max_iterations:
            sleep_seconds = check_interval_hours * 3600
            logger.info(f"\nSleeping for {check_interval_hours} hours...")
            logger.info(f"Next iteration at: {datetime.now()}")
            await asyncio.sleep(sleep_seconds)

    logger.info("\n" + "="*60)
    logger.info("Pipeline completed")
    logger.info("="*60)


async def main():
    """
    Main entry point.

    This will run continuously:
    1. Every 24 hours, fetch new questions
    2. Make predictions
    3. Check for resolutions
    4. Train on resolved questions
    5. Save checkpoints
    """
    # Run for 30 days (30 iterations with 24 hour interval)
    # Set max_iterations=None to run indefinitely
    await run_continuous_pipeline(
        model_name="meta-llama/Llama-3.2-3B",
        check_interval_hours=24,
        max_iterations=30,  # Run for 30 days
    )


if __name__ == "__main__":
    asyncio.run(main())
