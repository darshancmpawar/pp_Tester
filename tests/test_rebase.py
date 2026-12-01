"""Re-basing to today's standard portions, the kind of day, and the kitchen's dish-category fixes."""
import numpy as np
import pandas as pd
import pytest

import ml_core
from client_logic import get_logic


def test_rows_are_scaled_by_todays_standard_over_that_months_standard():
    df = pd.DataFrame({
        "category": ["dal", "dal", "healthy rice", "healthy rice", "curd"],
        "weekday":  ["monday", "tuesday", "wednesday", "monday", "monday"],
        "date":     pd.to_datetime(["2025-01-06", "2025-01-07", "2026-05-06", "2026-05-04", "2025-01-06"]),
        "per_pax":  [0.050, 0.050, 0.100, 0.050, 0.040],
        "ideal_pp": [0.050, 0.045, 0.100, 0.050, 0.040],
    })
    standards = pd.DataFrame({"category": ["Dal", "Healthy Rice", "Healthy Rice"],
                              "day": [np.nan, "Wednesday", np.nan], "grams": [70, 120, 60]})
    out = ml_core.rebase_to_standards(df, standards)["ideal_pp"].tolist()
    assert out == pytest.approx([0.070, 0.063,   # Jan 2025 dal at the old 50 g → ×1.4
                                 0.120,          # Wednesday healthy rice: its own standard
                                 0.060,          # other days: 60 g
                                 0.040])         # no standard: unchanged


def test_biryani_days_are_scaled_by_the_biryani_day_standard():
    dates = pd.to_datetime(["2026-03-04"] * 2 + ["2026-03-05"] * 2)
    df = pd.DataFrame({"category": ["white rice", "non-veg biryani", "white rice", "dal"],
                       "weekday": ["wednesday"] * 2 + ["thursday"] * 2, "date": dates,
                       "per_pax": [0.150, 0.350, 0.100, 0.070], "ideal_pp": [0.150, 0.350, 0.100, 0.070]})
    standards = pd.DataFrame({"category": ["white rice", "white rice"], "day": [np.nan, "Non-Veg Biryani"],
                              "grams": [100, 70]})
    out = ml_core.rebase_to_standards(df, standards)["ideal_pp"].tolist()
    assert out == pytest.approx([0.070, 0.350, 0.100, 0.070])   # biryani-day rice was 150 g then → 70 g today


def test_auto_standards_come_from_the_newest_90_days():
    # dal: 50 g a year ago, 70 g in the newest weeks; biryani days only 2 rows → every-day row covers them
    old = pd.date_range("2025-01-06", periods=10, freq="7D")
    new = pd.date_range("2026-03-02", periods=10, freq="7D")
    df = pd.DataFrame({"category": ["dal"] * 20, "weekday": ["monday"] * 20,
                       "date": old.append(new), "per_pax": [0.050] * 10 + [0.070] * 10})
    biryani = pd.DataFrame({"category": ["non-veg biryani"] * 2, "weekday": ["monday"] * 2,
                            "date": new[-2:], "per_pax": [0.3, 0.3]})
    df = pd.concat([df, biryani], ignore_index=True)
    std = ml_core.auto_standards(df)
    assert set(zip(std["category"], std["day"])) == {("dal", "veg"), ("dal", ""), ("non-veg biryani", "")}
    assert std.set_index(["category", "day"]).loc[("dal", "veg"), "grams"] == pytest.approx(70)
    df["ideal_pp"] = df["per_pax"]
    out = ml_core.rebase_to_standards(df, std)
    assert out.loc[0, "ideal_pp"] == pytest.approx(0.070)          # the old 50 g day now counts as 70 g
    assert ml_core.standards_for("x", df, {"rebase": "auto"}).equals(std)
    ml_core.validate_params({"rebase": "auto"}, "test")
    with pytest.raises(ValueError):
        ml_core.validate_params({"rebase": "yes"}, "test")


def test_eaten_rebase_reads_ideal_pp_not_cooked():
    # cooked stays 100 g; eaten was 60 g a year ago and 80 g lately → the old day counts as 80 g
    old = pd.date_range("2025-01-06", periods=10, freq="7D")
    new = pd.date_range("2026-03-02", periods=10, freq="7D")
    df = pd.DataFrame({"category": ["dal"] * 20, "weekday": ["monday"] * 20, "date": old.append(new),
                       "per_pax": [0.100] * 20, "ideal_pp": [0.060] * 10 + [0.080] * 10})
    p = {"rebase": "eaten"}
    base = ml_core.rebase_base(df, p)
    out = ml_core.rebase_to_standards(base, ml_core.standards_for("x", base, p))
    assert out.loc[0, "ideal_pp"] == pytest.approx(0.080)
    assert ml_core.rebase_base(df, {"rebase": "auto"}) is df          # cooked re-basing unchanged
    ml_core.validate_params(p, "test")


def test_learned_standards_flag_a_portion_that_moved(tmp_path, monkeypatch):
    recent = pd.date_range("2026-03-02", periods=10, freq="7D")
    df = pd.DataFrame({"category": ["dal"] * 10, "weekday": ["monday"] * 10, "date": recent, "per_pax": [0.080] * 10})
    monkeypatch.setattr(ml_core, "ARTIFACT_DIR", str(tmp_path))
    monkeypatch.setattr(ml_core, "prepare_dataset", lambda *a: df)
    pd.DataFrame({"category": ["dal", "dal"], "day": ["veg", ""], "grams": [70, 70]}).to_csv(
        tmp_path / "x_standards.csv", index=False)   # as saved at the last retrain
    t = ml_core.learned_standards("x", "unused.xlsx", None)
    assert t["change %"].round(1).tolist() == [14.3, 14.3]   # 70 → 80 g: above the 10% flag
    assert (t["change %"].abs() > ml_core.STANDARD_MOVE_PCT).all()


def test_day_kind_is_the_non_veg_category_on_the_menu():
    assert ml_core.day_kind(["dal", "non-veg biryani", "white rice"]) == "non-veg biryani"
    assert ml_core.day_kind(["dal", "Non-Veg Gravy"]) == "non-veg gravy"
    assert ml_core.day_kind(["dal", "non-veg dry"]) == "non-veg dry"
    assert ml_core.day_kind(["non-veg gravy", "non-veg biryani"]) == "non-veg biryani"   # biryani first
    assert ml_core.day_kind(["dal", "veg gravy"]) == "veg"
    assert ml_core.day_kind(["dal", "non veg curry"]) == "non veg curry"   # Tekion's spelling


def test_kitchen_category_fixes_apply_to_predictions_too():
    fixes = get_logic("clario").dish_category_map
    assert fixes["gujarati kadi"][0] == "dal"
    assert fixes["bonda soup"][0] == "veg dry"
    assert fixes["alasande kalu sambar"][0] == "sambar/rasam"
