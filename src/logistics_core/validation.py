"""Common validation functions for logistics operations."""

import math
import re


def validate_identifier(identifier: str) -> str:
    """Validate a database, schema or table identifier."""

    if not isinstance(identifier, str):
        raise ValueError("Identifier must be a string.")

    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", identifier):
        raise ValueError(f"Invalid identifier: {identifier}")

    return identifier


def validate_non_negative(value: float) -> float:
    """Validate quantities, distances and transportation costs."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Value must be numeric.")

    if not math.isfinite(value):
        raise ValueError("Value must be finite.")

    if value < 0:
        raise ValueError("Value cannot be negative.")

    return value


def validate_probability(probability: float) -> float:
    """Validate a machine learning prediction probability."""

    validate_non_negative(probability)

    if probability > 1:
        raise ValueError("Probability must be between 0 and 1.")

    return probability