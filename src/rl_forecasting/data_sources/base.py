"""
Base classes for prediction market data sources.
Provides a uniform interface for different platforms.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, List
from enum import Enum


class QuestionType(Enum):
    """Type of forecasting question."""
    BINARY = "binary"
    MULTIPLE_CHOICE = "multiple_choice"
    NUMERIC = "numeric"
    DATE = "date"


class ResolutionStatus(Enum):
    """Status of question resolution."""
    OPEN = "open"
    RESOLVED = "resolved"
    CANCELLED = "cancelled"


@dataclass
class ForecastQuestion:
    """
    Standardized representation of a forecasting question.
    Model-agnostic format that works across platforms.
    """
    # Identification
    id: str
    platform: str
    url: str

    # Question details
    title: str
    description: str
    question_type: QuestionType

    # Timing
    created_at: datetime
    close_time: datetime
    resolve_time: Optional[datetime] = None

    # Resolution
    resolution_status: ResolutionStatus = ResolutionStatus.OPEN
    resolution_value: Optional[bool | float | str] = None
    resolution_criteria: str = ""

    # Market data
    current_probability: Optional[float] = None
    num_traders: int = 0
    volume: float = 0.0

    # Metadata for filtering
    tags: List[str] = None
    category: str = ""

    def __post_init__(self):
        if self.tags is None:
            self.tags = []

    def days_until_resolution(self) -> float:
        """Calculate days until expected resolution."""
        if self.resolve_time:
            delta = self.resolve_time - datetime.now()
            return delta.total_seconds() / 86400
        return float('inf')

    def is_clean_resolution(self) -> bool:
        """
        Heuristic for whether this question has clean resolution criteria.
        Override in subclasses for platform-specific logic.
        """
        # Basic checks
        if not self.resolution_criteria:
            return False

        # Binary questions are generally cleaner
        if self.question_type != QuestionType.BINARY:
            return False

        # Should have clear timing
        if not self.resolve_time:
            return False

        return True


class DataSource(ABC):
    """
    Abstract base class for prediction market data sources.
    Implement this interface for each platform (Manifold, Metaculus, etc.)
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key

    @abstractmethod
    async def fetch_questions(
        self,
        max_days_until_resolution: int = 7,
        limit: int = 100,
        **kwargs
    ) -> List[ForecastQuestion]:
        """
        Fetch questions from the platform.

        Args:
            max_days_until_resolution: Only fetch questions resolving within N days
            limit: Maximum number of questions to fetch
            **kwargs: Platform-specific filters

        Returns:
            List of standardized ForecastQuestion objects
        """
        pass

    @abstractmethod
    async def check_resolution(self, question_id: str) -> Optional[ForecastQuestion]:
        """
        Check if a question has resolved and fetch resolution data.

        Args:
            question_id: Platform-specific question identifier

        Returns:
            Updated ForecastQuestion if resolved, None otherwise
        """
        pass

    @abstractmethod
    async def submit_forecast(
        self,
        question_id: str,
        probability: float
    ) -> bool:
        """
        Submit a forecast to the platform (optional, for actual trading).

        Args:
            question_id: Platform-specific question identifier
            probability: Forecast probability (0.0 to 1.0)

        Returns:
            Success status
        """
        pass

    def filter_clean_questions(
        self,
        questions: List[ForecastQuestion]
    ) -> List[ForecastQuestion]:
        """
        Filter for questions with clean resolution criteria.
        Can be overridden for platform-specific logic.
        """
        return [q for q in questions if q.is_clean_resolution()]
