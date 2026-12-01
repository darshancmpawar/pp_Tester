"""Search-only options from the tuning PDF (owner, 26 Nov): off by default, so the live models are unchanged."""
import numpy as np
import pytest
from sklearn.preprocessing import LabelEncoder

import ml_core


def _encoders():
    enc = {}
    for col, vals in (("menu_items", ["dal", "rice", "roti"]), ("category", ["dal", "white rice"]), ("weekday", ["monday"])):
        enc[col] = LabelEncoder().fit(vals)
    return enc


def _head(params):
    m = ml_core.build_model(_encoders(), ["category", "weekday"], {**ml_core.DEFAULT_PARAMS, **params})
    names = [type(l).__name__ for l in m.layers]
    return names[names.index("Concatenate") + 1:]


def test_default_head_is_the_one_trained_before():
    assert _head({}) == ["Dense", "Dropout", "Dense", "Dense"]


def test_layer_options_build():
    assert _head({"dense_units": [64]}) == ["Dense", "Dropout", "Dense"]
    assert _head({"dense_units": [64, 32, 16], "batch_norm": True, "dropout2": 0.1, "l2": 1e-4}) == [
        "Dense", "BatchNormalization", "Dropout", "Dense", "BatchNormalization", "Dense", "BatchNormalization",
        "Dropout", "Dense"]


def test_shortage_weight_makes_a_shortage_cost_more():
    for kind in ("mse", "mae", "huber", "pseudo_huber"):
        f = ml_core.shortage_weighted(kind, 0.005, 2.0)
        short = float(f(np.array([[0.10]]), np.array([[0.09]]))[0])    # predicted 10 g too little
        over = float(f(np.array([[0.09]]), np.array([[0.10]]))[0])     # predicted 10 g too much
        assert short == pytest.approx(2 * over), kind
    same = ml_core.shortage_weighted("pseudo_huber", 0.005, 1.0)(np.array([[0.1]]), np.array([[0.09]]))
    assert float(same[0]) == pytest.approx(float(ml_core.pseudo_huber(0.005)(np.array([[0.1]]), np.array([[0.09]]))[0]))


def test_option_values_are_checked():
    ml_core.validate_params({"shortage_weight": 1.5, "l2": 1e-4, "dropout2": 0.2, "batch_norm": True,
                             "lr_schedule": "plateau", "bias_tilt": True, "dense_units": [64]}, "test")
    ml_core.validate_params({"rebase_days": 30}, "test")
    for bad in ({"shortage_weight": 0.5}, {"lr_schedule": "cosine"}, {"dense_units": [8, 8, 8, 8]}, {"dropout2": 1.5},
                {"rebase_days": 7}):
        with pytest.raises(ValueError):
            ml_core.validate_params(bad, "test")
    assert all(ml_core.DEFAULT_PARAMS[k] in (False, 0.0, 1.0)
               for k in ("shortage_weight", "l2", "dropout2", "batch_norm", "lr_schedule", "bias_tilt"))
