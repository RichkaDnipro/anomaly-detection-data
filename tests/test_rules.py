import pandas as pd
import pytest

from anomaly.db import run_rules
from tests.conftest import make_order

CASES = [
    ("missing_timestamp", {"delivery_days": None, "transit_days": None, "delay_days": None}),
    ("timestamp_out_of_order", {"handling_days": -1.5}),
    ("non_positive_price", {"items_price": 0.0, "freight": 0.0, "payment_value": 0.0}),
    ("missing_dimensions", {"weight_g": 0.0}),
    ("missing_dimensions", {"volume_cm3": None}),
    ("freight_exceeds_price", {"freight": 150.0, "payment_value": 250.0}),
    ("extreme_price", {"items_price": 5000.0, "payment_value": 5015.0}),
    ("extreme_weight", {"weight_g": 35000.0}),
    ("extreme_delivery_time", {"delivery_days": 75.0}),
    ("payment_mismatch", {"payment_value": 200.0}),
    ("payment_mismatch", {"payment_value": None}),
    ("missing_geolocation", {"distance_km": None}),
]


def test_clean_order_passes_all_rules():
    flags = run_rules(pd.DataFrame([make_order()]))
    assert not flags.any(axis=None)


@pytest.mark.parametrize(("rule", "overrides"), CASES)
def test_rule_fires_only_for_its_violation(rule, overrides):
    flags = run_rules(pd.DataFrame([make_order(**overrides)])).iloc[0]
    assert flags[rule]
    assert flags.drop(rule).sum() == 0


def test_payment_rounding_is_tolerated():
    flags = run_rules(pd.DataFrame([make_order(payment_value=115.6)]))
    assert not flags["payment_mismatch"].iloc[0]
