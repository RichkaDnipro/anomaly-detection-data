WITH geo AS (
    SELECT
        geolocation_zip_code_prefix AS zip,
        avg(geolocation_lat) AS lat,
        avg(geolocation_lng) AS lng
    FROM geolocation
    WHERE geolocation_lat BETWEEN -34 AND 6
      AND geolocation_lng BETWEEN -74 AND -34
    GROUP BY 1
),
lines AS (
    SELECT
        i.order_id,
        i.seller_id,
        i.price,
        i.freight_value,
        median(i.price) OVER (PARTITION BY i.product_id) AS catalog_price,
        p.product_category_name AS category,
        p.product_weight_g AS weight_g,
        p.product_length_cm * p.product_height_cm * p.product_width_cm AS volume_cm3,
        2 * 6371 * asin(sqrt(
            pow(sin(radians(cg.lat - sg.lat) / 2), 2)
            + cos(radians(sg.lat)) * cos(radians(cg.lat)) * pow(sin(radians(cg.lng - sg.lng) / 2), 2)
        )) AS distance_km
    FROM items i
    JOIN orders o USING (order_id)
    LEFT JOIN customers c USING (customer_id)
    LEFT JOIN products p USING (product_id)
    LEFT JOIN sellers s USING (seller_id)
    LEFT JOIN geo sg ON sg.zip = s.seller_zip_code_prefix
    LEFT JOIN geo cg ON cg.zip = c.customer_zip_code_prefix
),
order_lines AS (
    SELECT
        order_id,
        count(*) AS n_items,
        count(DISTINCT seller_id) AS n_sellers,
        sum(price) AS items_price,
        sum(freight_value) AS freight,
        sum(catalog_price) AS catalog_price,
        CASE WHEN count(weight_g) = count(*) THEN sum(weight_g) END AS weight_g,
        CASE WHEN count(volume_cm3) = count(*) THEN sum(volume_cm3) END AS volume_cm3,
        CASE WHEN count(distance_km) = count(*) THEN max(distance_km) END AS distance_km,
        mode(category) AS category
    FROM lines
    GROUP BY 1
),
order_payments AS (
    SELECT
        order_id,
        sum(payment_value) AS payment_value,
        max(payment_installments) AS installments
    FROM payments
    GROUP BY 1
)
SELECT
    o.order_id,
    o.order_purchase_timestamp AS purchased_at,
    coalesce(l.category, 'unknown') AS category,
    c.customer_state,
    l.n_items,
    l.n_sellers,
    l.items_price,
    l.freight,
    l.catalog_price,
    l.weight_g,
    l.volume_cm3,
    l.distance_km,
    date_diff('second', o.order_purchase_timestamp, o.order_approved_at) / 3600.0 AS approval_hours,
    date_diff('second', o.order_approved_at, o.order_delivered_carrier_date) / 86400.0 AS handling_days,
    date_diff('second', o.order_delivered_carrier_date, o.order_delivered_customer_date) / 86400.0 AS transit_days,
    date_diff('second', o.order_purchase_timestamp, o.order_delivered_customer_date) / 86400.0 AS delivery_days,
    date_diff('second', o.order_purchase_timestamp, o.order_estimated_delivery_date) / 86400.0 AS estimated_days,
    date_diff('second', o.order_estimated_delivery_date, o.order_delivered_customer_date) / 86400.0 AS delay_days,
    p.payment_value,
    p.installments
FROM orders o
JOIN order_lines l USING (order_id)
LEFT JOIN customers c USING (customer_id)
LEFT JOIN order_payments p USING (order_id)
WHERE o.order_status = 'delivered'
ORDER BY o.order_purchase_timestamp
