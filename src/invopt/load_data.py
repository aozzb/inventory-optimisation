"""Load the raw M5 files into DuckDB. Run: uv run python -m invopt.load_data"""

from string import Template

import duckdb

from invopt import config


def main() -> None:
    missing = [
        name
        for name in ("calendar.csv", "sell_prices.csv", "sales_train_evaluation.csv")
        if not (config.RAW_DIR / name).exists()
    ]
    if missing:
        raise SystemExit(f"Missing from {config.RAW_DIR}: {', '.join(missing)} (see README)")

    # safe_substitute leaves the `$'` at the end of the column regex alone.
    sql = Template((config.SQL_DIR / "load.sql").read_text()).safe_substitute(
        raw=config.RAW_DIR.as_posix(), valid_end=config.VALID_END
    )
    with duckdb.connect(str(config.DB_PATH)) as con:
        con.execute(sql)
        rows, items, stores, first, last = con.execute(
            "SELECT count(*), count(DISTINCT item_id), count(DISTINCT store_id),"
            " min(date), max(date) FROM sales"
        ).fetchone()
    print(f"{rows:,} rows | {items:,} products | {stores} stores | {first} to {last}")


if __name__ == "__main__":
    main()
