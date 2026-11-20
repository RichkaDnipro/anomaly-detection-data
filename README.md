# Olist Order Anomaly Detection: SQL Rules vs Learned Detectors

A data quality project on the [Olist Brazilian e-commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (~96k delivered orders).

Classic data quality checks are SQL rules: nulls, ranges, ordering of timestamps, reconciliation. They are precise and explainable, but they only catch what someone thought to write down. This project asks a concrete question:

> **Which bad orders do unsupervised models find that hand-written SQL rules miss, and vice versa?**

## Approach

```
raw CSVs ──► DuckDB ──► order_features (1 row per delivered order)
                              │
               ┌──────────────┴──────────────┐
               ▼                             ▼
        sql/rules.sql                feature engineering
     (10 data quality rules)     (log scales, ratios, category
               │                  and catalog-relative values)
               │                             │
               │                 trained on rule-clean orders only
               │                  ┌──────────┴──────────┐
               │                  ▼                     ▼
               │          Isolation Forest     Autoencoder ensemble
               │                  │              (PyTorch, 5 seeds)
               └──────────┬───────┴─────────────────────┘
                          ▼
         overlap analysis + injected-error benchmark + report
```

1. **Order feature table** ([sql/order_features.sql](sql/order_features.sql)): items, products, sellers, customers, payments and geolocation are joined into one row per order. Fields include price, freight, weight, volume, seller-to-customer distance (haversine on zip-prefix centroids), the durations between every lifecycle timestamp, and a *catalog price* (the median price of the same product across all orders). Partially missing dimensions become `NULL` instead of an under-counted sum. Geolocation points outside Brazil's bounding box (42 rows in the raw data) are discarded.
2. **SQL rules** ([sql/rules.sql](sql/rules.sql)): missing timestamps, timestamps out of order, non-positive price, missing dimensions, freight above price, extreme price/weight/delivery time, payment not reconciling with items + freight, missing geolocation.
3. **Models** are trained only on orders that pass every rule, so they learn what a *valid* order looks like rather than memorising known errors.
   - **Isolation Forest** on 23 engineered features.
   - **Autoencoder** (23 → 32 → 16 → 4 → 16 → 32 → 23, GELU, AdamW, early stopping). Each feature's reconstruction error is normalised by its typical validation error, so no single heavy-tailed column dominates. Five seeds are averaged, because one autoencoder's recall swung by up to 50 points between random initialisations.
4. **Calibration**: each model's threshold is the 99th percentile of its scores on held-out clean orders, so both models run at a **1% false-alarm rate**.
5. **Benchmark**: real data has no anomaly labels, so realistic errors are injected into held-out clean orders and recall is measured per error type for rules and models alike.

## Results

Full generated report: [reports/results.md](reports/results.md)

### Injected data errors (recall, models at 1% false alarms)

| injected error | what it simulates | SQL rules | Isolation Forest | Autoencoder |
|---|---|---|---|---|
| weight_unit_error | weight entered in kg into a gram field | 0.00 | 0.13 | **0.91** |
| volume_unit_error | dimensions in mm instead of cm | 0.00 | 0.04 | **1.00** |
| price_decimal_shift | price ×10 or ÷10 (payment consistent) | 0.45 | 0.15 | **1.00** |
| freight_inflated | freight ×4, kept below price | 0.00 | 0.03 | 0.10 |
| impossible_delivery_speed | 1500-3000 km delivered in 7 hours | 0.00 | 0.01 | 0.02 |
| stale_delivery_status | delivery confirmed 25-45 days late | 0.09 | 0.20 | 0.16 |
| delivered_before_purchase | inverted timestamps | **1.00** | 0.02 | 0.41 |

![injection recall](reports/figures/injection_recall.png)

### On the real data

| | flagged | also flagged by rules | not flagged by rules |
|---|---|---|---|
| SQL rules | 5,696 | 5,696 | 0 |
| Isolation Forest | 1,215 | 375 | 840 |
| Autoencoder | 1,160 | 261 | 899 |
| Both models | 292 | 130 | 162 |

![overlap](reports/figures/overlap.png)

The models rediscover the "magnitude" rules: Isolation Forest flags 69% of `extreme_price` and 62% of `extreme_weight` orders. They almost never rediscover the "logic" rules: 2% of `timestamp_out_of_order`, under 1% of `missing_geolocation`.

The 162 orders flagged by both models and by no rule ([reports/model_only_anomalies.csv](reports/model_only_anomalies.csv)) include free shipping on 29.7 kg of office furniture delivered over 87 km, a 29.9 kg construction order with 19 BRL freight, and multi-week deliveries over 4 km. None of these breaks a single-column threshold. Each one is an unusual *combination* of price, weight, freight and distance.

## Takeaways

- **Rules and models are complementary, not competing.** Rules give 100% recall and zero noise on logical invariants (timestamp order, reconciliation, nulls), which a statistical model cannot do. Models catch errors where every field looks valid but the fields contradict each other.
- **The autoencoder learns relationships; Isolation Forest finds extremes.** Unit errors and price shifts relative to the catalog price are invisible to rules and to Isolation Forest. The autoencoder catches 91-100% of them because it has learned how weight, volume, price and freight move together.
- **Some errors escape everything.** Inflated freight and impossible delivery speed sit inside the natural noise of the data, so a generic model at 1% false alarms cannot separate them. The right fix is a targeted rule (e.g. km/day above what a carrier can physically do). Models are useful for *finding* which rules are missing, not only for scoring orders.
- **A rule-clean training set matters.** Training on all orders would teach the models that today's known errors are normal.

## Limitations

- Distance uses zip-prefix centroids, so short distances are approximate.
- Rare but legitimate patterns (multi-item, multi-seller orders) still produce model-only flags. In production these would go to a triage queue with feedback, not straight to an alert.
- The injected errors are hand-designed. They measure sensitivity to specific failure modes, not real-world prevalence.

## Running it

```bash
python -m pip install -r requirements.txt
python src/download_data.py        # public Kaggle dataset -> data/raw/
python -m anomaly.pipeline         # ~6 min on CPU; writes reports/
python -m pytest
```

## Layout

```
sql/order_features.sql   order-level feature table (DuckDB)
sql/rules.sql            data quality rules
anomaly/db.py            DuckDB views over raw CSVs, runs SQL
anomaly/features.py      model features and scaling
anomaly/models.py        Isolation Forest and autoencoder ensemble
anomaly/inject.py        synthetic data error generators
anomaly/pipeline.py      end-to-end run and comparison
anomaly/report.py        figures and markdown report
tests/                   rule, SQL, feature, injection and detector tests
```
