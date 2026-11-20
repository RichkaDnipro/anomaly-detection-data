import pandas as pd
import pytest

from anomaly.config import RAW_TABLES
from anomaly.db import build_order_features, connect

SP = (-23.55, -46.63)
RJ = (-22.91, -43.17)


@pytest.fixture
def raw_dir(tmp_path):
    tables = {
        "orders": pd.DataFrame([
            ["o1", "c1", "delivered", "2018-01-01 10:00:00", "2018-01-01 12:00:00", "2018-01-03 10:00:00", "2018-01-08 10:00:00", "2018-01-20 00:00:00"],
            ["o2", "c2", "delivered", "2018-01-02 10:00:00", "2018-01-02 11:00:00", "2018-01-03 10:00:00", "2018-01-05 10:00:00", "2018-01-20 00:00:00"],
            ["o3", "c1", "canceled", "2018-01-02 10:00:00", None, None, None, "2018-01-20 00:00:00"],
        ], columns=["order_id", "customer_id", "order_status", "order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date", "order_delivered_customer_date", "order_estimated_delivery_date"]),
        "items": pd.DataFrame([
            ["o1", 1, "p1", "s1", "2018-01-03", 100.0, 10.0],
            ["o1", 2, "p2", "s2", "2018-01-03", 50.0, 5.0],
            ["o2", 1, "p1", "s1", "2018-01-03", 120.0, 12.0],
            ["o2", 2, "p3", "s1", "2018-01-03", 30.0, 3.0],
            ["o3", 1, "p1", "s1", "2018-01-03", 100.0, 10.0],
        ], columns=["order_id", "order_item_id", "product_id", "seller_id", "shipping_limit_date", "price", "freight_value"]),
        "products": pd.DataFrame([
            ["p1", "esporte_lazer", 40, 300, 1, 1000, 10, 10, 10],
            ["p2", "esporte_lazer", 40, 300, 1, 500, 10, 10, 5],
            ["p3", None, 40, 300, 1, None, None, None, None],
        ], columns=["product_id", "product_category_name", "product_name_lenght", "product_description_lenght", "product_photos_qty", "product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]),
        "customers": pd.DataFrame([
            ["c1", "u1", 20000, "rio de janeiro", "RJ"],
            ["c2", "u2", 1000, "sao paulo", "SP"],
        ], columns=["customer_id", "customer_unique_id", "customer_zip_code_prefix", "customer_city", "customer_state"]),
        "sellers": pd.DataFrame([
            ["s1", 1000, "sao paulo", "SP"],
            ["s2", 1000, "sao paulo", "SP"],
        ], columns=["seller_id", "seller_zip_code_prefix", "seller_city", "seller_state"]),
        "geolocation": pd.DataFrame([
            [1000, *SP, "sao paulo", "SP"],
            [20000, *RJ, "rio de janeiro", "RJ"],
            [20000, 45.0, 10.0, "rio de janeiro", "RJ"],
        ], columns=["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng", "geolocation_city", "geolocation_state"]),
        "payments": pd.DataFrame([
            ["o1", 1, "credit_card", 3, 100.0],
            ["o1", 2, "voucher", 1, 65.0],
            ["o2", 1, "boleto", 1, 165.0],
        ], columns=["order_id", "payment_sequential", "payment_type", "payment_installments", "payment_value"]),
    }
    for name, df in tables.items():
        df.to_csv(tmp_path / RAW_TABLES[name], index=False)
    return tmp_path


@pytest.fixture
def features(raw_dir) -> pd.DataFrame:
    return build_order_features(connect(raw_dir)).set_index("order_id")


def test_only_delivered_orders_are_kept(features):
    assert sorted(features.index) == ["o1", "o2"]


def test_items_and_payments_are_aggregated(features):
    o1 = features.loc["o1"]
    assert o1["n_items"] == 2
    assert o1["n_sellers"] == 2
    assert o1["items_price"] == pytest.approx(150.0)
    assert o1["freight"] == pytest.approx(15.0)
    assert o1["payment_value"] == pytest.approx(165.0)
    assert o1["installments"] == 3
    assert o1["weight_g"] == pytest.approx(1500.0)
    assert o1["volume_cm3"] == pytest.approx(1500.0)


def test_partially_missing_dimensions_become_null(features):
    assert pd.isna(features.loc["o2", "weight_g"])
    assert pd.isna(features.loc["o2", "volume_cm3"])


def test_catalog_price_is_product_median(features):
    assert features.loc["o1", "catalog_price"] == pytest.approx(100.0 + 50.0)
    assert features.loc["o2", "catalog_price"] == pytest.approx(100.0 + 30.0)


def test_geolocation_outside_brazil_is_ignored(features):
    assert features.loc["o1", "distance_km"] == pytest.approx(360, abs=10)
    assert features.loc["o2", "distance_km"] == pytest.approx(0.0, abs=1e-6)


def test_durations(features):
    o1 = features.loc["o1"]
    assert o1["approval_hours"] == pytest.approx(2.0)
    assert o1["handling_days"] == pytest.approx(2 - 2 / 24)
    assert o1["transit_days"] == pytest.approx(5.0)
    assert o1["delivery_days"] == pytest.approx(7.0)
    assert o1["delay_days"] == pytest.approx(o1["delivery_days"] - o1["estimated_days"])
