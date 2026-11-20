import pandas as pd
import pytest


def make_order(**overrides) -> dict:
    row = {
        "order_id": "o1",
        "purchased_at": pd.Timestamp("2018-01-01"),
        "category": "esporte_lazer",
        "customer_state": "SP",
        "n_items": 1,
        "n_sellers": 1,
        "items_price": 100.0,
        "freight": 15.0,
        "catalog_price": 100.0,
        "weight_g": 500.0,
        "volume_cm3": 4000.0,
        "distance_km": 400.0,
        "approval_hours": 1.0,
        "handling_days": 2.0,
        "transit_days": 6.0,
        "delivery_days": 8.0,
        "estimated_days": 20.0,
        "delay_days": -12.0,
        "payment_value": 115.0,
        "installments": 2,
    }
    row.update(overrides)
    return row


@pytest.fixture
def orders() -> pd.DataFrame:
    rows = []
    for i in range(200):
        rows.append(make_order(
            order_id=f"o{i}",
            items_price=50.0 + i,
            freight=10.0 + i % 7,
            payment_value=60.0 + i + i % 7,
            catalog_price=50.0 + i,
            weight_g=300.0 + 10 * i,
            category="a" if i % 2 else "b",
        ))
    return pd.DataFrame(rows)
