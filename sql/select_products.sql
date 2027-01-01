-- Pick 100 fast, 100 slow and 100 intermittent products.
-- Only the last 52 weeks of TRAINING data are used, so nothing about the
-- validation or test periods can influence which products are in the study.
--
-- Type depends on the average gap between selling days (ADI), pooled over stores:
--   fast          ADI < 1.32        sells more than about 5 days a week
--   slow          1.32 <= ADI < 3.5 sells 2 to 5 days a week
--   intermittent  ADI >= 3.5        sells 2 days a week or fewer
-- 1.32 is the Syntetos-Boylan cut-off. 3.5 is this project's own choice.

CREATE OR REPLACE TABLE products AS
WITH store_stats AS (
    SELECT
        item_id,
        store_id,
        any_value(cat_id) AS cat_id,
        count(*) FILTER (WHERE on_sale) AS days_on_sale,
        count(*) FILTER (WHERE units > 0) AS selling_days,
        sum(units) AS units
    FROM sales
    WHERE date > DATE '$train_end' - 364 AND date <= DATE '$train_end'
    GROUP BY item_id, store_id
),
item_stats AS (
    SELECT
        item_id,
        any_value(cat_id) AS cat_id,
        sum(days_on_sale) / sum(selling_days) AS adi,
        sum(units) / sum(days_on_sale) AS units_per_store_day
    FROM store_stats
    GROUP BY item_id
    -- On sale all year and sold at least once in every store.
    HAVING count(*) = 4 AND min(days_on_sale) = 364 AND min(selling_days) > 0
),
typed AS (
    SELECT
        *,
        CASE
            WHEN adi < 1.32 THEN 'fast'
            WHEN adi < 3.5 THEN 'slow'
            ELSE 'intermittent'
        END AS product_type
    FROM item_stats
),
-- Hashing the ID gives a random but repeatable order.
ranked AS (
    SELECT
        *,
        count(*) OVER (PARTITION BY product_type) AS pool_size,
        row_number() OVER (
            PARTITION BY product_type ORDER BY md5(item_id || '$seed'), item_id
        ) AS pick
    FROM typed
)
SELECT item_id, cat_id, product_type, adi, units_per_store_day, pool_size
FROM ranked
WHERE pick <= $per_type
ORDER BY product_type, item_id;
