from collections.abc import Callable

import numpy as np
import pandas as pd


def _sync_payment(df: pd.DataFrame) -> pd.DataFrame:
    df["payment_value"] = df["items_price"] + df["freight"]
    return df


def weight_unit_error(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df["weight_g"] = df["weight_g"] / 1000
    return df


def volume_unit_error(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df["volume_cm3"] = df["volume_cm3"] * 1000
    return df


def price_decimal_shift(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df["items_price"] = df["items_price"] * rng.choice([0.1, 10.0], size=len(df))
    return _sync_payment(df)


def freight_inflated(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df["freight"] = np.minimum(df["freight"] * 4, df["items_price"] * 0.99)
    return _sync_payment(df)


def impossible_delivery_speed(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df["distance_km"] = rng.uniform(1500, 3000, size=len(df))
    df["delivery_days"] = df["delivery_days"] - df["transit_days"] + 0.3
    df["transit_days"] = 0.3
    df["delay_days"] = df["delivery_days"] - df["estimated_days"]
    return df


def stale_delivery_status(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    extra = rng.uniform(25, 45, size=len(df))
    df["transit_days"] = df["transit_days"] + extra
    df["delivery_days"] = df["delivery_days"] + extra
    df["delay_days"] = df["delay_days"] + extra
    return df


def delivered_before_purchase(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df["delivery_days"] = -df["delivery_days"]
    df["transit_days"] = -df["transit_days"]
    df["delay_days"] = df["delivery_days"] - df["estimated_days"]
    return df


INJECTIONS: dict[str, Callable[[pd.DataFrame, np.random.Generator], pd.DataFrame]] = {
    "weight_unit_error": weight_unit_error,
    "volume_unit_error": volume_unit_error,
    "price_decimal_shift": price_decimal_shift,
    "freight_inflated": freight_inflated,
    "impossible_delivery_speed": impossible_delivery_speed,
    "stale_delivery_status": stale_delivery_status,
    "delivered_before_purchase": delivered_before_purchase,
}


def inject(df: pd.DataFrame, n_per_type: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    batches = []
    for kind, fn in INJECTIONS.items():
        sample = df.sample(n=min(n_per_type, len(df)), random_state=int(rng.integers(1 << 31))).copy()
        sample = fn(sample, rng)
        sample["order_id"] = sample["order_id"] + f"__{kind}"
        sample["injection"] = kind
        batches.append(sample)
    return pd.concat(batches, ignore_index=True)
