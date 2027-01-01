"""Choose the study's 300 products. Run: uv run python -m invopt.select_products"""

from string import Template

import duckdb

from invopt import config


def selection_sql() -> str:
    return Template((config.SQL_DIR / "select_products.sql").read_text()).substitute(
        train_end=config.TRAIN_END,
        seed=config.RANDOM_SEED,
        per_type=config.PRODUCTS_PER_TYPE,
    )


def main() -> None:
    with duckdb.connect(str(config.DB_PATH)) as con:
        con.execute(selection_sql())
        products = con.execute("SELECT * FROM products").df()

    counts = products["product_type"].value_counts()
    if len(counts) != 3 or (counts != config.PRODUCTS_PER_TYPE).any():
        raise SystemExit(f"Not enough eligible products: {counts.to_dict()}")

    config.REPORTS_DIR.mkdir(exist_ok=True)
    products.to_csv(
        config.REPORTS_DIR / "selected_products.csv",
        index=False, float_format="%.3f", lineterminator="\n",
    )
    print(products.groupby("product_type").agg(
        products=("item_id", "size"), pool=("pool_size", "first"),
        median_adi=("adi", "median"), median_units=("units_per_store_day", "median"),
    ).round(2))
    print(products.groupby(["product_type", "cat_id"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
