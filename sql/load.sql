-- Raw M5 CSVs -> tidy tables for the four California stores.
-- $raw and $valid_end are filled in by load_data.py.

CREATE OR REPLACE TABLE calendar AS
SELECT
    d,
    CAST(date AS DATE) AS date,
    wm_yr_wk,
    event_name_1,
    event_type_1,
    event_name_2,
    event_type_2,
    snap_CA = 1 AS snap
FROM read_csv('$raw/calendar.csv', header = true);

CREATE OR REPLACE TABLE prices AS
SELECT store_id, item_id, wm_yr_wk, sell_price
FROM read_csv('$raw/sell_prices.csv', header = true)
WHERE store_id LIKE 'CA_%';

-- One row per product, store and day. A missing price means the product was not
-- on sale that week, so a zero there is not a real zero-demand day.
CREATE OR REPLACE TABLE sales AS
WITH long AS (
    UNPIVOT (
        SELECT * EXCLUDE (id, state_id)
        FROM read_csv('$raw/sales_train_evaluation.csv', header = true)
        WHERE state_id = 'CA'
    )
    ON COLUMNS('^d_\d+$')
    INTO NAME d VALUE units
)
SELECT
    l.item_id,
    l.dept_id,
    l.cat_id,
    l.store_id,
    c.date,
    CAST(l.units AS INTEGER) AS units,
    p.sell_price,
    p.sell_price IS NOT NULL AS on_sale
FROM long l
JOIN calendar c USING (d)
LEFT JOIN prices p USING (store_id, item_id, wm_yr_wk)
ORDER BY l.item_id, l.store_id, c.date;

-- Development code reads this view, never `sales`, so the test period stays unseen.
CREATE OR REPLACE VIEW sales_dev AS
SELECT * FROM sales WHERE date <= DATE '$valid_end';
