import numpy as np
import pandas as pd

FEATURES = [
    "log_items_price",
    "log_freight",
    "log_weight",
    "log_volume",
    "log_distance",
    "n_items",
    "n_sellers",
    "approval_hours",
    "handling_days",
    "transit_days",
    "delivery_days",
    "estimated_days",
    "delay_days",
    "installments",
    "freight_to_price",
    "price_per_kg",
    "freight_per_kg",
    "density",
    "freight_per_km",
    "speed_km_per_day",
    "price_vs_catalog",
    "price_vs_category",
    "weight_vs_category",
]


def _slog(x: pd.Series) -> pd.Series:
    return np.sign(x) * np.log1p(np.abs(x))


def derive(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["category"] = df["category"].fillna("unknown")
    out["log_items_price"] = _slog(df["items_price"])
    out["log_freight"] = _slog(df["freight"])
    out["log_weight"] = _slog(df["weight_g"])
    out["log_volume"] = _slog(df["volume_cm3"])
    out["log_distance"] = _slog(df["distance_km"])
    for col in ["handling_days", "transit_days", "delivery_days", "estimated_days", "delay_days", "installments"]:
        out[col] = df[col].astype(float)
    out["approval_hours"] = _slog(df["approval_hours"])
    out["n_items"] = np.log(df["n_items"])
    out["n_sellers"] = np.log(df["n_sellers"])
    out["freight_to_price"] = out["log_freight"] - out["log_items_price"]
    out["price_per_kg"] = out["log_items_price"] - out["log_weight"]
    out["freight_per_kg"] = out["log_freight"] - out["log_weight"]
    out["density"] = out["log_weight"] - out["log_volume"]
    out["freight_per_km"] = out["log_freight"] - out["log_distance"]
    out["speed_km_per_day"] = out["log_distance"] - _slog(df["transit_days"].clip(lower=0))
    out["log_price_per_item"] = _slog(df["items_price"] / df["n_items"])
    out["log_weight_per_item"] = _slog(df["weight_g"] / df["n_items"])
    out["price_vs_catalog"] = out["log_items_price"] - _slog(df["catalog_price"])
    return out


class FeatureBuilder:
    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        base = derive(df)
        per_item = ["log_price_per_item", "log_weight_per_item"]
        self.category_medians_ = base.groupby("category")[per_item].median()
        self.global_medians_ = base[per_item].median()
        frame = self._frame(base)
        self.fill_ = frame.median()
        filled = frame.fillna(self.fill_)
        self.mean_ = filled.mean()
        self.std_ = filled.std().replace(0, 1.0)
        return self

    def _frame(self, base: pd.DataFrame) -> pd.DataFrame:
        medians = self.category_medians_.reindex(base["category"]).set_index(base.index)
        medians = medians.fillna(self.global_medians_)
        base = base.copy()
        base["price_vs_category"] = base["log_price_per_item"] - medians["log_price_per_item"]
        base["weight_vs_category"] = base["log_weight_per_item"] - medians["log_weight_per_item"]
        return base[FEATURES]

    def frame(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._frame(derive(df))

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        frame = self.frame(df).fillna(self.fill_)
        scaled = (frame - self.mean_) / self.std_
        return scaled.clip(-15, 15).to_numpy(dtype=np.float32)
