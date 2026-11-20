import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from anomaly import report
from anomaly.config import FALSE_ALARM_RATE, FIGURES_DIR, INJECTED_PER_TYPE, REPORTS_DIR, SEED, TEST_SIZE
from anomaly.db import build_order_features, connect, run_rules
from anomaly.features import FEATURES, FeatureBuilder
from anomaly.inject import inject
from anomaly.models import AutoencoderDetector, IsolationForestDetector

EXAMPLE_COLUMNS = ["order_id", "category", "items_price", "freight", "weight_g", "volume_cm3", "distance_km", "delivery_days"]


def overlap_summary(flags: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for col in flags.columns:
        rows[report.LABELS[col]] = {
            "flagged": int(flags[col].sum()),
            "also by rules": int((flags[col] & flags["rules"]).sum()),
            "not by rules": int((flags[col] & ~flags["rules"]).sum()),
        }
    both = flags["isolation_forest"] & flags["autoencoder"]
    rows["Both models"] = {
        "flagged": int(both.sum()),
        "also by rules": int((both & flags["rules"]).sum()),
        "not by rules": int((both & ~flags["rules"]).sum()),
    }
    out = pd.DataFrame(rows).T
    out.index.name = "method"
    return out


def per_rule_coverage(rule_flags: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for rule in rule_flags.columns:
        mask = rule_flags[rule].to_numpy()
        if mask.any():
            rows[rule] = {
                "orders": int(mask.sum()),
                "Isolation Forest": flags["isolation_forest"].to_numpy()[mask].mean(),
                "Autoencoder": flags["autoencoder"].to_numpy()[mask].mean(),
            }
    out = pd.DataFrame(rows).T
    out["orders"] = out["orders"].astype(int)
    out.index.name = "rule"
    return out


def explain(errors: np.ndarray, top: int = 3) -> list[str]:
    order = np.argsort(-errors, axis=1)[:, :top]
    return [", ".join(FEATURES[j] for j in row) for row in order]


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    orders = build_order_features(connect())
    rule_flags = run_rules(orders)
    rule_any = rule_flags.any(axis=1).to_numpy()
    print(f"orders={len(orders):,} rule_flagged={rule_any.sum():,}")

    clean = orders[~rule_any]
    train, test = train_test_split(clean, test_size=TEST_SIZE, random_state=SEED)
    builder = FeatureBuilder().fit(train)
    X_train, X_test = builder.transform(train), builder.transform(test)

    iforest = IsolationForestDetector(seed=SEED).fit(X_train)
    ae = AutoencoderDetector(X_train.shape[1], seed=SEED).fit(X_train)
    detectors = [iforest, ae]
    thresholds = {d.name: np.quantile(d.score(X_test), 1 - FALSE_ALARM_RATE) for d in detectors}

    X_all = builder.transform(orders)
    flags = pd.DataFrame({"rules": rule_any}, index=orders["order_id"])
    scores = {}
    for d in detectors:
        scores[d.name] = d.score(X_all)
        flags[d.name] = scores[d.name] > thresholds[d.name]
    summary = overlap_summary(flags)
    per_rule = per_rule_coverage(rule_flags, flags)
    print(summary.to_string())
    print(per_rule.round(3).to_string())

    model_only = (~flags["rules"] & flags["isolation_forest"] & flags["autoencoder"]).to_numpy()
    candidates = orders.loc[model_only, EXAMPLE_COLUMNS].copy()
    candidates["ae_score"] = scores["autoencoder"][model_only]
    candidates["top_features"] = explain(ae.feature_errors(X_all[model_only]))
    candidates = candidates.sort_values("ae_score", ascending=False)
    candidates.to_csv(REPORTS_DIR / "model_only_anomalies.csv", index=False)
    examples = candidates.head(15).set_index("order_id").round(1)
    examples.index = examples.index.str[:8]
    examples.index.name = "order"

    injected = inject(test, INJECTED_PER_TYPE, SEED)
    X_inj = builder.transform(injected)
    detected = pd.DataFrame({"injection": injected["injection"], "rules": run_rules(injected).any(axis=1).to_numpy()})
    for d in detectors:
        detected[d.name] = d.score(X_inj) > thresholds[d.name]
    recall = detected.groupby("injection", sort=False).mean()
    print(recall.round(3).to_string())

    report.plot_overlap(flags, FIGURES_DIR / "overlap.png")
    report.plot_injection_recall(recall, FIGURES_DIR / "injection_recall.png")
    report.plot_price_weight(builder.frame(orders), flags, FIGURES_DIR / "price_vs_weight.png")
    report.plot_training(ae.history, FIGURES_DIR / "autoencoder_loss.png")

    recall.loc["false alarms on clean data"] = [0.0, FALSE_ALARM_RATE, FALSE_ALARM_RATE]
    recall = recall.rename(columns=report.LABELS)
    recall.index.name = "injected error"
    report.write_markdown(
        REPORTS_DIR / "results.md",
        {
            "summary": report.md_table(summary),
            "per_rule": report.md_table(per_rule),
            "recall": report.md_table(recall),
            "examples": report.md_table(examples, "{:,.1f}"),
        },
        {
            "n_orders": len(orders),
            "n_rule": int(rule_any.sum()),
            "n_train": len(train),
            "n_test": len(test),
            "far": FALSE_ALARM_RATE,
            "epochs": len(ae.history),
            "val_mse": min(v for _, v in ae.history),
            "n_injected": len(injected),
            "per_type": INJECTED_PER_TYPE,
        },
    )


if __name__ == "__main__":
    main()
