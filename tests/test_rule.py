"""The simple rule (model "rule", owner 30 Nov: Rippling, Tessolve): recent eaten level per category + the dish's gap."""
import pandas as pd
import pytest

import client_logic
import ml_core


def _days(rows):
    """rows: (date, category, dish, eaten kg) → the columns prepare_dataset gives."""
    return pd.DataFrame(rows, columns=["date", "category", "menu_items", "ideal_pp"]).assign(
        date=lambda d: pd.to_datetime(d["date"]), sub_category="x", client_mg=100)


def test_level_is_the_recent_median_and_the_gap_follows_the_dish():
    rows = []
    for day in pd.date_range("2026-01-01", periods=20):
        rows += [(day, "flavour rice", "bisibelebath" if day.day % 2 else "pulao", 0.175 if day.day % 2 else 0.160)]
    for day in pd.date_range("2025-06-01", periods=10):   # old and much higher: outside a 30-day window
        rows += [(day, "flavour rice", "pulao", 0.250)]
    t = ml_core.rule_table(_days(rows), days=30, servings=3)
    assert t["level"][("flavour rice", "")] == pytest.approx(0.1675)      # median of 10 × 175 g and 10 × 160 g
    assert ml_core.rule_pp(t, "flavour rice", "bisibelebath") == pytest.approx(0.1675 + 0.0075)
    assert ml_core.rule_pp(t, "flavour rice", "pulao") == pytest.approx(0.1675 - 0.0075)
    assert ml_core.rule_pp(t, "flavour rice", "new dish") == pytest.approx(0.1675)   # no servings yet: the level
    assert ml_core.rule_pp(t, "dal", "dal tadka") is None                           # no recent data for the category
    flat = ml_core.rule_table(_days(rows), days=30, servings=0)
    assert flat["gap"] == {} and ml_core.rule_pp(flat, "flavour rice", "bisibelebath") == pytest.approx(0.1675)


def test_a_rare_kind_of_day_keeps_its_own_level():
    rows = []
    for day in pd.date_range("2026-01-01", periods=120):
        biryani = day.day_of_week == 4   # Fridays: ~4 in a 30-day window, fewer than the 5 a window level needs
        rows += [(day, "non-veg biryani" if biryani else "non-veg gravy", "chicken", 0.20),
                 (day, "white rice", "steamed rice", 0.06 if biryani else 0.09)]
    t = ml_core.rule_table(_days(rows), days=30, servings=0)
    assert ("white rice", "non-veg biryani") not in ml_core.auto_standards(
        _days(rows).assign(per_pax=lambda d: d["ideal_pp"]), days=30).pipe(lambda s: set(zip(s["category"], s["day"])))
    assert ml_core.rule_pp(t, "white rice", "steamed rice", "non-veg biryani") == pytest.approx(0.06)
    assert ml_core.rule_pp(t, "white rice", "steamed rice", "non-veg gravy") == pytest.approx(0.09)


def test_a_dish_needs_enough_servings_for_its_gap():
    rows = [(d, "dal", "dal tadka", 0.10) for d in pd.date_range("2026-01-01", periods=6)]
    rows += [(pd.Timestamp("2026-01-07"), "dal", "dal makhani", 0.14)]
    t = ml_core.rule_table(_days(rows), days=30, servings=2)
    assert ("dal", "dal makhani") not in t["gap"] and ("dal", "dal tadka") in t["gap"]


def test_rule_settings_are_checked():
    ml_core.validate_params({"model": "rule", "rebase": "eaten", "rebase_days": 30, "rule_dish_servings": 3}, "test")
    for bad in ({"model": "rule", "rebase": False}, {"model": "lookup"}, {"rule_dish_servings": -1},
                {"rule_dish_servings": 1.5}):
        with pytest.raises(ValueError):
            ml_core.validate_params(bad, "test")
    assert ml_core.DEFAULT_PARAMS["model"] == "neural"   # every other client keeps its network


def test_train_and_predict_with_the_rule(tmp_path, monkeypatch):
    rows = []
    for day in pd.date_range("2026-03-01", periods=40):
        rows += [(day, "White Rice", "Steamed Rice", "Rice", 0.120 + (0.010 if day.day % 2 else 0.0)),
                 (day, "Dal", "Dal Tadka" if day.day % 2 else "Dal Fry", "Dal", 0.090 if day.day % 2 else 0.080)]
    df = pd.DataFrame(rows, columns=["date", "category", "menu_items", "sub_category", "ideal_pp"]).assign(
        client_mg=100, per_pax=0.1)
    path = tmp_path / "tiny.xlsx"
    df.to_excel(path, index=False)
    monkeypatch.setattr(ml_core, "ARTIFACT_DIR", str(tmp_path))
    monkeypatch.setattr(ml_core, "holdout_dates", lambda ck: set())
    (tmp_path / "tinyrule_per_pax_tf_model.keras").write_text("old network")   # replaced by the rule
    L = client_logic.get_logic("tessolve")
    params = {**ml_core.DEFAULT_PARAMS, "model": "rule", "rebase": "eaten", "rebase_days": 30,
              "rule_dish_servings": 3, "test_size": 0.1}
    _, rmse = ml_core.train_model("tinyrule", str(path), L, params=params)
    assert rmse < 0.01
    assert ml_core.artifacts_exist("tinyrule", L.encoder_columns)
    assert not (tmp_path / "tinyrule_per_pax_tf_model.keras").exists()
    res = ml_core.predict("tinyrule", "Dal Tadka", ["Dal Tadka", "Steamed Rice"], 200, "Dal", "Dal", "monday", L)
    assert res.ok and res.per_pax == pytest.approx(0.090) and res.total_qty == pytest.approx(18.0)
    assert not ml_core.predict("tinyrule", "Rasam", [], 200, "Rasam", "Rasam", "monday", L).ok
    ml_core._model_cache.clear()
