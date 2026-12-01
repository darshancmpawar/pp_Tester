"""Calendar inputs (TUNING_GUIDE B6): the month and the part of the month, used only when the calendar setting is on."""
import pytest

import ml_core


def test_month_part_splits_the_month_in_three():
    assert [ml_core.month_part(d) for d in (1, 10, 11, 20, 21, 31)] == ["early", "early", "mid", "mid", "late", "late"]


def test_calendar_setting_values():
    for v in (False, "month", "month_part", "both"):
        ml_core.validate_params({"calendar": v}, "test")
    with pytest.raises(ValueError):
        ml_core.validate_params({"calendar": "season"}, "test")
    assert ml_core.CALENDAR_COLS["both"] == ["month", "month_part"]
    assert ml_core.DEFAULT_PARAMS["calendar"] is False      # off unless a client turns it on
