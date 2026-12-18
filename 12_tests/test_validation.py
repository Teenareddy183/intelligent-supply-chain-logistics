import pytest

from logistics_core.validation import (
    validate_identifier,
    validate_non_negative,
    validate_probability,
)


# Database identifier validation

@pytest.mark.parametrize(
    "identifier",
    ["logistics_catalog", "silver", "shipments", "gold_analytics"],
)
def test_valid_identifier(identifier):
    assert validate_identifier(identifier) == identifier


@pytest.mark.parametrize(
    "identifier",
    ["123table", "invalid table", "", "table-name", None],
)
def test_invalid_identifier(identifier):
    with pytest.raises(ValueError):
        validate_identifier(identifier)


# Inventory and transportation cost validation

@pytest.mark.parametrize("value", [0, 100, 1500.50])
def test_valid_non_negative(value):
    assert validate_non_negative(value) == value


@pytest.mark.parametrize(
    "value",
    [-1, -500, None, "100", float("nan"), float("inf"), True],
)
def test_invalid_non_negative(value):
    with pytest.raises(ValueError):
        validate_non_negative(value)


# ML prediction probability validation

@pytest.mark.parametrize("probability", [0, 0.25, 0.85, 1])
def test_valid_probability(probability):
    assert validate_probability(probability) == probability


@pytest.mark.parametrize(
    "probability",
    [-0.1, 1.5, None, "0.85", float("nan")],
)
def test_invalid_probability(probability):
    with pytest.raises(ValueError):
        validate_probability(probability)