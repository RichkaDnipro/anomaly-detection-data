SELECT
    order_id,
    approval_hours IS NULL OR handling_days IS NULL OR delivery_days IS NULL AS missing_timestamp,
    coalesce(approval_hours < 0 OR handling_days < 0 OR transit_days < 0 OR delivery_days < 0, FALSE) AS timestamp_out_of_order,
    coalesce(items_price <= 0, TRUE) AS non_positive_price,
    coalesce(weight_g <= 0 OR volume_cm3 <= 0, TRUE) AS missing_dimensions,
    coalesce(freight > items_price, FALSE) AS freight_exceeds_price,
    coalesce(items_price > 4000, FALSE) AS extreme_price,
    coalesce(weight_g > 30000, FALSE) AS extreme_weight,
    coalesce(delivery_days > 60, FALSE) AS extreme_delivery_time,
    coalesce(abs(payment_value - items_price - freight) > 1.0, TRUE) AS payment_mismatch,
    distance_km IS NULL AS missing_geolocation
FROM order_features
