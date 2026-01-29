"""
Filtering heuristics for selecting good training questions.
"""

from typing import List, Callable
from ..data_sources import ForecastQuestion, QuestionType
import re


class QuestionFilter:
    """
    Configurable filter for selecting high-quality training questions.
    """

    def __init__(
        self,
        min_traders: int = 5,
        min_description_length: int = 100,
        max_days_until_resolution: int = 7,
        require_resolution_criteria: bool = True,
        avoid_extreme_probabilities: bool = True,
        extreme_threshold: float = 0.05,
        binary_only: bool = True,
        min_volume: float = 0.0,
    ):
        """
        Initialize question filter with quality thresholds.

        Args:
            min_traders: Minimum number of traders/forecasters
            min_description_length: Minimum description length
            max_days_until_resolution: Maximum days until resolution
            require_resolution_criteria: Whether to require explicit criteria
            avoid_extreme_probabilities: Filter out 99%/1% questions
            extreme_threshold: Threshold for extreme probabilities (0.05 = avoid <5% or >95%)
            binary_only: Only allow binary questions
            min_volume: Minimum trading volume (if available)
        """
        self.min_traders = min_traders
        self.min_description_length = min_description_length
        self.max_days_until_resolution = max_days_until_resolution
        self.require_resolution_criteria = require_resolution_criteria
        self.avoid_extreme_probabilities = avoid_extreme_probabilities
        self.extreme_threshold = extreme_threshold
        self.binary_only = binary_only
        self.min_volume = min_volume

    def filter(self, questions: List[ForecastQuestion]) -> List[ForecastQuestion]:
        """
        Filter questions based on quality criteria.

        Args:
            questions: List of questions to filter

        Returns:
            Filtered list of high-quality questions
        """
        filtered = []

        for q in questions:
            if self._passes_all_checks(q):
                filtered.append(q)

        return filtered

    def _passes_all_checks(self, q: ForecastQuestion) -> bool:
        """Check if a question passes all quality checks."""

        # Check question type
        if self.binary_only and q.question_type != QuestionType.BINARY:
            return False

        # Check trader count
        if q.num_traders < self.min_traders:
            return False

        # Check description length
        if len(q.description) < self.min_description_length:
            return False

        # Check resolution timing
        days_until = q.days_until_resolution()
        if days_until > self.max_days_until_resolution:
            return False

        # Check resolution criteria
        if self.require_resolution_criteria and not q.resolution_criteria:
            return False

        # Check for extreme probabilities
        if self.avoid_extreme_probabilities and q.current_probability is not None:
            if (q.current_probability < self.extreme_threshold or
                q.current_probability > (1 - self.extreme_threshold)):
                return False

        # Check volume
        if q.volume < self.min_volume:
            return False

        # Additional quality checks
        if not self._has_clear_resolution(q):
            return False

        if self._contains_problematic_content(q):
            return False

        return True

    def _has_clear_resolution(self, q: ForecastQuestion) -> bool:
        """
        Check if question has clear resolution criteria.
        """
        # Must have resolution time
        if not q.resolve_time:
            return False

        # Check for clear date/deadline in description
        text = (q.title + " " + q.description).lower()

        # Good indicators of clear resolution
        good_indicators = [
            "by " + r"\d{4}",  # by 2026
            r"\d{1,2}/\d{1,2}/\d{2,4}",  # date format
            "before",
            "after",
            "will.*announce",
            "official",
            "according to",
        ]

        has_good_indicator = any(
            re.search(pattern, text) for pattern in good_indicators
        )

        # Bad indicators of unclear resolution
        bad_indicators = [
            "subjective",
            "in my opinion",
            "probably",
            "might",
            "could be considered",
            "up to interpretation",
        ]

        has_bad_indicator = any(indicator in text for indicator in bad_indicators)

        return has_good_indicator and not has_bad_indicator

    def _contains_problematic_content(self, q: ForecastQuestion) -> bool:
        """
        Check for content that makes questions bad for training.
        """
        text = (q.title + " " + q.description).lower()

        # Problematic patterns
        problematic = [
            # Personal/subjective
            "my portfolio",
            "my prediction",
            "i will",
            "i think",

            # Compound questions
            "and/or",
            "at least one of",

            # Conditional questions
            "if and only if",
            "conditional on",
            "assuming",

            # Meta-questions
            "this market",
            "resolves yes if",
            "resolves n/a",

            # Too vague
            "something",
            "anything",
            "someone",
        ]

        return any(pattern in text for pattern in problematic)


def create_sport_filter() -> QuestionFilter:
    """Create a filter optimized for sports questions (fast resolution)."""
    return QuestionFilter(
        min_traders=3,  # Lower threshold for sports
        min_description_length=50,
        max_days_until_resolution=3,  # Sports resolve quickly
        require_resolution_criteria=False,  # Often implicit
        avoid_extreme_probabilities=False,  # Sports can be lopsided
        binary_only=True,
        min_volume=0.0,
    )


def create_economic_filter() -> QuestionFilter:
    """Create a filter optimized for economic indicator questions."""
    return QuestionFilter(
        min_traders=10,  # Higher quality threshold
        min_description_length=200,
        max_days_until_resolution=30,  # Monthly releases
        require_resolution_criteria=True,
        avoid_extreme_probabilities=True,
        binary_only=True,
        min_volume=100.0,
    )


def create_technology_filter() -> QuestionFilter:
    """Create a filter optimized for technology/product launch questions."""
    return QuestionFilter(
        min_traders=5,
        min_description_length=150,
        max_days_until_resolution=14,
        require_resolution_criteria=True,
        avoid_extreme_probabilities=True,
        binary_only=True,
        min_volume=0.0,
    )


def filter_by_category(
    questions: List[ForecastQuestion],
    category: str
) -> List[ForecastQuestion]:
    """
    Filter questions by category and apply appropriate filter.

    Args:
        questions: List of questions
        category: Category name ("sports", "economics", "technology", etc.)

    Returns:
        Filtered questions
    """
    # Select appropriate filter
    if category.lower() == "sports":
        filter_obj = create_sport_filter()
    elif category.lower() in ["economics", "economic"]:
        filter_obj = create_economic_filter()
    elif category.lower() in ["technology", "tech"]:
        filter_obj = create_technology_filter()
    else:
        # Default filter
        filter_obj = QuestionFilter()

    # Filter by category tag
    category_questions = [
        q for q in questions
        if category.lower() in [tag.lower() for tag in q.tags] or
           category.lower() in q.category.lower()
    ]

    # Apply quality filter
    return filter_obj.filter(category_questions)


def rank_questions_by_quality(
    questions: List[ForecastQuestion],
    weights: dict = None
) -> List[ForecastQuestion]:
    """
    Rank questions by training quality.

    Args:
        questions: List of questions
        weights: Dict of feature weights for scoring

    Returns:
        Questions sorted by quality (best first)
    """
    if weights is None:
        weights = {
            "num_traders": 1.0,
            "description_length": 0.5,
            "days_until_resolution": -0.3,  # Negative: prefer sooner
            "volume": 0.2,
        }

    def score_question(q: ForecastQuestion) -> float:
        score = 0.0

        score += weights.get("num_traders", 0) * q.num_traders
        score += weights.get("description_length", 0) * (len(q.description) / 100)
        score += weights.get("days_until_resolution", 0) * q.days_until_resolution()
        score += weights.get("volume", 0) * (q.volume / 1000)

        # Bonus for having resolution criteria
        if q.resolution_criteria:
            score += 10

        # Penalty for extreme probabilities
        if q.current_probability:
            centrality = 1 - abs(q.current_probability - 0.5)
            score += 5 * centrality

        return score

    return sorted(questions, key=score_question, reverse=True)
