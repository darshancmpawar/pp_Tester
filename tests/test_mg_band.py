"""The headcount input: client MG in bands, the same in training and in predict()."""
import ml_core


def test_band_edges_belong_to_the_lower_band():
    assert [ml_core.mg_band(m) for m in (40, 60, 61, 80, 81, 120, 121, 160, 161, 300)] == \
        ["0", "0", "1", "1", "2", "2", "3", "3", "4", "4"]
    assert ml_core.mg_band(None) == "0"


def test_a_client_can_set_its_own_edges():
    from client_logic import get_logic
    edges = get_logic("tekion").mg_bands
    assert [ml_core.mg_band(m, edges) for m in (210, 300, 301, 700, 950)] == ["0", "0", "1", "2", "3"]


def test_train_from_must_be_a_date_or_empty():
    import pytest
    ml_core.validate_params({"train_from": ""}, "t")
    ml_core.validate_params({"train_from": "2025-01-01"}, "t")
    with pytest.raises(ValueError, match="train_from"):
        ml_core.validate_params({"train_from": "Jan 2025"}, "t")
