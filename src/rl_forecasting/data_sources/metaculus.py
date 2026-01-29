"""
Metaculus data source implementation.
"""

import aiohttp
from datetime import datetime, timedelta
from typing import List, Optional
from .base import DataSource, ForecastQuestion, QuestionType, ResolutionStatus


class MetaculusDataSource(DataSource):
    """
    Metaculus API client.
    Docs: https://www.metaculus.com/api/
    """

    BASE_URL = "https://www.metaculus.com/api2"

    def __init__(self, api_key: Optional[str] = None):
        super().__init__(api_key)

    async def fetch_questions(
        self,
        max_days_until_resolution: int = 7,
        limit: int = 100,
        **kwargs
    ) -> List[ForecastQuestion]:
        """
        Fetch questions from Metaculus.

        Note: Metaculus API structure may differ from Manifold.
        This is a best-effort implementation based on typical API patterns.
        """
        questions = []

        # Calculate date range
        now = datetime.now()
        max_resolve = now + timedelta(days=max_days_until_resolution)

        async with aiohttp.ClientSession() as session:
            # Metaculus questions endpoint
            url = f"{self.BASE_URL}/questions/"

            params = {
                "limit": limit * 2,
                "status": "open",
                "order_by": "resolve_time",
            }

            headers = {}
            if self.api_key:
                headers["Authorization"] = f"Token {self.api_key}"

            async with session.get(url, params=params, headers=headers) as response:
                if response.status != 200:
                    raise Exception(f"Metaculus API error: {response.status}")

                data = await response.json()
                results = data.get("results", [])

                for question_data in results:
                    # Parse question type
                    q_type = question_data.get("possibilities", {}).get("type")
                    if q_type == "binary":
                        question_type = QuestionType.BINARY
                    elif q_type == "continuous":
                        question_type = QuestionType.NUMERIC
                    else:
                        continue  # Skip other types for now

                    # Parse resolution time
                    resolve_time_str = question_data.get("resolve_time")
                    if not resolve_time_str:
                        continue

                    try:
                        resolve_time = datetime.fromisoformat(
                            resolve_time_str.replace("Z", "+00:00")
                        )
                    except:
                        continue

                    # Filter by resolution time
                    if resolve_time > max_resolve:
                        continue

                    # Parse close time
                    close_time_str = question_data.get("close_time")
                    if close_time_str:
                        close_time = datetime.fromisoformat(
                            close_time_str.replace("Z", "+00:00")
                        )
                    else:
                        close_time = resolve_time

                    # Get current prediction
                    prediction = question_data.get("community_prediction")
                    if isinstance(prediction, dict) and question_type == QuestionType.BINARY:
                        current_prob = prediction.get("y", [0.5])[0]
                    else:
                        current_prob = None

                    # Create standardized question
                    question = ForecastQuestion(
                        id=str(question_data["id"]),
                        platform="metaculus",
                        url=question_data.get("url", ""),
                        title=question_data.get("title", ""),
                        description=question_data.get("description", ""),
                        question_type=question_type,
                        created_at=datetime.fromisoformat(
                            question_data.get("created_time", "").replace("Z", "+00:00")
                        ),
                        close_time=close_time,
                        resolve_time=resolve_time,
                        resolution_status=ResolutionStatus.OPEN,
                        current_probability=current_prob,
                        num_traders=question_data.get("number_of_predictions", 0),
                        volume=0.0,  # Metaculus doesn't have volume
                        tags=question_data.get("tags", []),
                        resolution_criteria=question_data.get("resolution_criteria", ""),
                    )

                    questions.append(question)

                    if len(questions) >= limit:
                        break

        return questions

    async def check_resolution(self, question_id: str) -> Optional[ForecastQuestion]:
        """
        Check if a Metaculus question has resolved.
        """
        async with aiohttp.ClientSession() as session:
            url = f"{self.BASE_URL}/questions/{question_id}/"

            headers = {}
            if self.api_key:
                headers["Authorization"] = f"Token {self.api_key}"

            async with session.get(url, headers=headers) as response:
                if response.status != 200:
                    return None

                question_data = await response.json()

                # Check if resolved
                resolution = question_data.get("resolution")
                if resolution is None:
                    return None

                # Parse resolution value
                resolution_value = None
                status = ResolutionStatus.RESOLVED

                q_type = question_data.get("possibilities", {}).get("type")
                if q_type == "binary":
                    if resolution == 1:
                        resolution_value = True
                    elif resolution == 0:
                        resolution_value = False
                    elif resolution == -1:
                        status = ResolutionStatus.CANCELLED
                    else:
                        resolution_value = float(resolution)
                    question_type = QuestionType.BINARY
                else:
                    resolution_value = float(resolution)
                    question_type = QuestionType.NUMERIC

                # Create updated question
                resolve_time_str = question_data.get("resolve_time", "")
                close_time_str = question_data.get("close_time", "")

                question = ForecastQuestion(
                    id=str(question_data["id"]),
                    platform="metaculus",
                    url=question_data.get("url", ""),
                    title=question_data.get("title", ""),
                    description=question_data.get("description", ""),
                    question_type=question_type,
                    created_at=datetime.fromisoformat(
                        question_data.get("created_time", "").replace("Z", "+00:00")
                    ),
                    close_time=datetime.fromisoformat(
                        close_time_str.replace("Z", "+00:00")
                    ) if close_time_str else datetime.now(),
                    resolve_time=datetime.fromisoformat(
                        resolve_time_str.replace("Z", "+00:00")
                    ) if resolve_time_str else datetime.now(),
                    resolution_status=status,
                    resolution_value=resolution_value,
                    num_traders=question_data.get("number_of_predictions", 0),
                    tags=question_data.get("tags", []),
                    resolution_criteria=question_data.get("resolution_criteria", ""),
                )

                return question

    async def submit_forecast(
        self, question_id: str, probability: float
    ) -> bool:
        """
        Submit a forecast to Metaculus (requires API key).
        """
        if not self.api_key:
            return False

        # Implementation for submitting predictions
        # Left as exercise - requires Metaculus prediction format
        return False

    def filter_clean_questions(
        self, questions: List[ForecastQuestion]
    ) -> List[ForecastQuestion]:
        """
        Metaculus-specific filtering for clean questions.
        """
        clean = []
        for q in questions:
            # Base checks
            if not q.is_clean_resolution():
                continue

            # Metaculus-specific: require resolution criteria
            if not q.resolution_criteria:
                continue

            # Require some community engagement
            if q.num_traders < 10:
                continue

            # Skip questions with very short descriptions
            if len(q.description) < 200:
                continue

            clean.append(q)

        return clean
