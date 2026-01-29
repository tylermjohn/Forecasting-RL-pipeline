"""
Manifold Markets data source implementation.
"""

import aiohttp
from datetime import datetime, timedelta
from typing import List, Optional
from .base import DataSource, ForecastQuestion, QuestionType, ResolutionStatus


class ManifoldDataSource(DataSource):
    """
    Manifold Markets API client.
    Docs: https://docs.manifold.markets/api
    """

    BASE_URL = "https://api.manifold.markets/v0"

    def __init__(self, api_key: Optional[str] = None):
        super().__init__(api_key)

    async def fetch_questions(
        self,
        max_days_until_resolution: int = 7,
        limit: int = 100,
        **kwargs
    ) -> List[ForecastQuestion]:
        """
        Fetch questions from Manifold Markets.

        Filters for:
        - Binary questions (cleanest resolution)
        - Questions with close times within N days
        - Active markets with trading activity
        """
        questions = []

        # Calculate date range
        now = datetime.now()
        max_close = now + timedelta(days=max_days_until_resolution)

        async with aiohttp.ClientSession() as session:
            # Manifold API endpoint for markets
            url = f"{self.BASE_URL}/markets"

            params = {
                "limit": limit * 2,  # Fetch extra to filter later
                "sort": "close-date",
                "filter": "open",  # Only open markets
            }

            async with session.get(url, params=params) as response:
                if response.status != 200:
                    raise Exception(f"Manifold API error: {response.status}")

                data = await response.json()

                for market in data:
                    # Only binary questions for now
                    if market.get("outcomeType") != "BINARY":
                        continue

                    # Parse close time
                    close_time_ms = market.get("closeTime")
                    if not close_time_ms:
                        continue

                    close_time = datetime.fromtimestamp(close_time_ms / 1000)

                    # Filter by close time
                    if close_time > max_close:
                        continue

                    # Create standardized question
                    question = ForecastQuestion(
                        id=market["id"],
                        platform="manifold",
                        url=market.get("url", ""),
                        title=market.get("question", ""),
                        description=market.get("description", ""),
                        question_type=QuestionType.BINARY,
                        created_at=datetime.fromtimestamp(
                            market.get("createdTime", 0) / 1000
                        ),
                        close_time=close_time,
                        resolve_time=close_time,  # Assume resolves at close
                        resolution_status=ResolutionStatus.OPEN,
                        current_probability=market.get("probability"),
                        num_traders=market.get("uniqueBettorCount", 0),
                        volume=market.get("volume", 0.0),
                        tags=market.get("tags", []),
                        resolution_criteria=market.get("description", ""),
                    )

                    questions.append(question)

                    if len(questions) >= limit:
                        break

        return questions

    async def check_resolution(self, question_id: str) -> Optional[ForecastQuestion]:
        """
        Check if a Manifold market has resolved.
        """
        async with aiohttp.ClientSession() as session:
            url = f"{self.BASE_URL}/market/{question_id}"

            async with session.get(url) as response:
                if response.status != 200:
                    return None

                market = await response.json()

                # Check if resolved
                is_resolved = market.get("isResolved", False)
                if not is_resolved:
                    return None

                # Parse resolution
                resolution = market.get("resolution")
                if resolution is None:
                    return None

                # Convert Manifold resolution to bool
                resolution_value = None
                if resolution == "YES":
                    resolution_value = True
                elif resolution == "NO":
                    resolution_value = False
                elif resolution == "CANCEL":
                    status = ResolutionStatus.CANCELLED
                else:
                    # Probabilistic resolution
                    try:
                        resolution_value = float(resolution)
                    except:
                        return None

                # Create updated question
                question = ForecastQuestion(
                    id=market["id"],
                    platform="manifold",
                    url=market.get("url", ""),
                    title=market.get("question", ""),
                    description=market.get("description", ""),
                    question_type=QuestionType.BINARY,
                    created_at=datetime.fromtimestamp(
                        market.get("createdTime", 0) / 1000
                    ),
                    close_time=datetime.fromtimestamp(
                        market.get("closeTime", 0) / 1000
                    ),
                    resolve_time=datetime.fromtimestamp(
                        market.get("resolutionTime", 0) / 1000
                    ),
                    resolution_status=ResolutionStatus.RESOLVED
                    if resolution != "CANCEL"
                    else ResolutionStatus.CANCELLED,
                    resolution_value=resolution_value,
                    current_probability=market.get("probability"),
                    num_traders=market.get("uniqueBettorCount", 0),
                    volume=market.get("volume", 0.0),
                    tags=market.get("tags", []),
                    resolution_criteria=market.get("description", ""),
                )

                return question

    async def submit_forecast(
        self, question_id: str, probability: float
    ) -> bool:
        """
        Submit a bet on Manifold (requires API key).
        This is optional - for actual trading, not just training.
        """
        if not self.api_key:
            return False

        # Implementation for submitting bets
        # Left as exercise - requires betting logic
        return False

    def filter_clean_questions(
        self, questions: List[ForecastQuestion]
    ) -> List[ForecastQuestion]:
        """
        Manifold-specific filtering for clean questions.
        """
        clean = []
        for q in questions:
            # Base checks
            if not q.is_clean_resolution():
                continue

            # Manifold-specific: require some trading activity
            if q.num_traders < 5:
                continue

            # Require reasonable probability (not 99% or 1%)
            if q.current_probability:
                if q.current_probability < 0.05 or q.current_probability > 0.95:
                    continue

            # Description should be substantial
            if len(q.description) < 100:
                continue

            clean.append(q)

        return clean
