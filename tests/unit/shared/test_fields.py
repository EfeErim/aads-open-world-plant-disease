import pytest

from aads.shared.fields import bool_field


def test_bool_field_reads_booleans_and_falls_back_to_the_default():
    assert bool_field({"enabled": False}, "enabled", True) is False
    assert bool_field({"enabled": True}, "enabled", False) is True
    assert bool_field({}, "enabled", True) is True


def test_bool_field_keeps_the_plain_conversion_for_null_and_numbers():
    assert bool_field({"enabled": None}, "enabled", True) is False
    assert bool_field({"enabled": 1}, "enabled", False) is True


@pytest.mark.parametrize("text", ["false", "False", "0", ""])
def test_bool_field_rejects_strings_instead_of_reading_them_as_true(text):
    with pytest.raises(TypeError, match="enabled must be a JSON boolean"):
        bool_field({"enabled": text}, "enabled", False)
