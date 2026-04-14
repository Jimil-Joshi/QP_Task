"""Date utility functions for the project."""
from datetime import datetime
from typing import Optional


def format_date(date_obj: datetime) -> str:
    """Format a date object to ISO 8601 string."""
    return date_obj.isoformat()


def calculate_age(birth_year: int, current_year: int) -> int:
    """Calculate age given birth year and current year."""
    if birth_year > current_year:
        raise ValueError("Birth year cannot be in the future")
    return current_year - birth_year


def parse_date(date_string: str) -> Optional[datetime]:
    """Safely parse a date string."""
    try:
        return datetime.fromisoformat(date_string)
    except ValueError:
        return None
