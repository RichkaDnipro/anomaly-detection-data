import numpy as np
import pandas as pd
import pytest

from anomaly.db import run_rules
from anomaly.features import FEATURES, FeatureBuilder
from anomaly.inject import INJECTIONS, inject
from anomaly.models import AutoencoderDetector, IsolationForestDetector

SILENT_FOR_RULES = ["weight_unit_error", "volume_unit_error", "freight_inflated", "impossible_delivery_speed"]


def test_transform_shape_and_finite(orders):
    X = FeatureBuilder().fit(orders).transform(orders)
    assert X.shape == (len(orders), len(FEATURES))
    assert np.isfinite(X).all()


def test_missing_values_and_unseen_category_are_handled(orders):
    builder = FeatureBuilder().fit(orders)
    odd = orders.head(3).copy()
    odd.loc[odd.index[0], "weight_g"] = np.nan
    odd.loc[odd.index[1], "category"] = "never_seen"
    odd.loc[odd.index[2], "category"] = None
    assert np.isfinite(builder.transform(odd)).all()


def test_category_relative_features_are_centered(orders):
    frame = FeatureBuilder().fit(orders).frame(orders)
    medians = frame.groupby(orders["category"])[["price_vs_category", "weight_vs_category"]].median()
    assert np.allclose(medians, 0, atol=1e-9)


def test_inject_labels_every_type(orders):
    injected = inject(orders, 10, seed=0)
    assert injected["injection"].value_counts().to_dict() == {k: 10 for k in INJECTIONS}
    assert injected["order_id"].is_unique


@pytest.mark.parametrize("kind", SILENT_FOR_RULES)
def test_contextual_errors_slip_past_rules(orders, kind):
    corrupted = INJECTIONS[kind](orders.copy(), np.random.default_rng(0))
    assert not run_rules(corrupted).any(axis=None)


def test_delivered_before_purchase_is_caught_by_rules(orders):
    corrupted = INJECTIONS["delivered_before_purchase"](orders.copy(), np.random.default_rng(0))
    assert run_rules(corrupted)["timestamp_out_of_order"].all()


def test_detectors_rank_obvious_outlier_highest(orders):
    builder = FeatureBuilder().fit(orders)
    X = builder.transform(orders)
    outlier = orders.head(1).copy()
    outlier["weight_g"] = outlier["weight_g"] / 1000
    outlier["volume_cm3"] = outlier["volume_cm3"] * 1000
    X_out = builder.transform(outlier)
    for detector in [IsolationForestDetector(n_estimators=50), AutoencoderDetector(X.shape[1], n_models=1, epochs=30)]:
        detector.fit(X)
        assert detector.score(X_out)[0] > np.quantile(detector.score(X), 0.99)
