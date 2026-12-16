import pytest

from src.utils.cities import ACTIVE_CITIES, CITIES, get_city


def test_get_city_is_case_and_space_insensitive():
    assert get_city("  KARACHI ").key == "karachi"


def test_unknown_city_gives_a_clear_error():
    with pytest.raises(ValueError, match="Unknown city"):
        get_city("atlantis")


def test_active_cities_all_exist_and_have_sane_coordinates():
    for key in ACTIVE_CITIES:
        city = CITIES[key]
        assert city.key == key
        assert -90 <= city.latitude <= 90 and -180 <= city.longitude <= 180