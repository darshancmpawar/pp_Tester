"""The monthly backtest picks the newest months that still have days outside the test cases."""
import pandas as pd

from scripts.backtest import backtest_months


def test_newest_months_skip_months_that_are_all_test_days():
    dates = pd.to_datetime(["2026-04-10", "2026-05-12", "2026-06-05", "2026-06-25", "2026-07-08"])
    test_dates = set(pd.to_datetime(["2026-06-25", "2026-07-08"]))   # July is all test days
    assert [str(m) for m in backtest_months(dates, test_dates, 2)] == ["2026-05", "2026-06"]
    assert [str(m) for m in backtest_months(dates, test_dates, 9)] == ["2026-04", "2026-05", "2026-06"]
