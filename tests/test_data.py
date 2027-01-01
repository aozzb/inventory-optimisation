"""Checks on the real database. Skipped when the data has not been loaded."""

import duckdb
import pytest

from invopt import config
from invopt.select_products import selection_sql

pytestmark = pytest.mark.skipif(not config.DB_PATH.exists(), reason="M5 not loaded")


@pytest.fixture(scope="module")
def con():
    with duckdb.connect() as c:
        c.execute(f"ATTACH '{config.DB_PATH.as_posix()}' AS m5 (READ_ONLY)")
        yield c


def test_every_product_store_day_is_present_once(con):
    rows, keys = con.execute(
        "SELECT count(*), count(DISTINCT item_id) * count(DISTINCT store_id) * count(DISTINCT date)"
        " FROM m5.sales"
    ).fetchone()
    assert rows == keys == 3049 * 4 * 1941


def test_development_view_hides_test_period(con):
    last = con.execute("SELECT max(date) FROM m5.sales WHERE date <= ?", [config.VALID_END]).fetchone()
    con.execute("USE m5")
    assert con.execute("SELECT max(date) FROM sales_dev").fetchone() == last == (config.VALID_END,)
    con.execute("USE memory")


def test_selection_has_100_products_per_type(con):
    counts = dict(con.execute("SELECT product_type, count(*) FROM m5.products GROUP BY 1").fetchall())
    assert counts == {"fast": 100, "slow": 100, "intermittent": 100}


def test_selection_ignores_everything_after_training(con):
    """Corrupt all later data: the same products must still be chosen."""
    con.execute(
        "CREATE TEMP VIEW sales AS SELECT * REPLACE ("
        f" CASE WHEN date > DATE '{config.TRAIN_END}' THEN 999 ELSE units END AS units,"
        f" on_sale AND date <= DATE '{config.TRAIN_END}' AS on_sale) FROM m5.sales"
    )
    con.execute(selection_sql().replace("TABLE products", "TEMP TABLE products_check"))
    query = "SELECT item_id, product_type FROM {} ORDER BY ALL"
    assert (
        con.execute(query.format("products_check")).fetchall()
        == con.execute(query.format("m5.products")).fetchall()
    )
