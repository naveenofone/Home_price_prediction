"""Unit tests for the pure input validation helper."""
import pytest
from app import validate_prediction_input

VALID = {
    "area_sqft": 1200, "bedrooms": 2, "bathrooms": 2, "age_years": 5,
    "floors": 3, "parking": 1, "balcony": 1, "distance_to_city_km": 8,
    "nearby_schools": 3, "nearby_hospitals": 2, "location": "Hyderabad",
    "property_type": "Apartment", "furnished_status": "Furnished",
    "property_facing": "East",
}

def test_valid_prediction_input():
    validate_prediction_input(VALID)

@pytest.mark.parametrize("key,value", [("area_sqft", 0), ("bedrooms", -1),
    ("distance_to_city_km", float("nan")), ("nearby_schools", 101)])
def test_rejects_invalid_numeric_values(key, value):
    data = dict(VALID, **{key: value})
    with pytest.raises(ValueError):
        validate_prediction_input(data)

def test_rejects_unknown_category():
    with pytest.raises(ValueError):
        validate_prediction_input(dict(VALID, location="Unknown City"))
