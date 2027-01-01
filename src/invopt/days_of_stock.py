"""Simulate the "hold N days of stock" rule on the validation period.

Run: uv run python -m invopt.days_of_stock

Every Monday, each store orders each product up to N times its average daily
sales over the previous 28 days, and never targets less than 1 unit.
"""

import duckdb
import numpy as np
import pandas as pd

from invopt import config
from invopt.baseline import load_panel
from invopt.simulator import SimResult, score, simulate

AVERAGE_WINDOW = 28
DAYS_OF_STOCK = range(14, 61)
LEAD_TIMES = (3, 7, 14)
HOLDING_RATES = (0.15, 0.25, 0.35)


def days_of_stock_targets(units: np.ndarray, review_rows: range, days: int) -> np.ndarray:
    """Order-up-to levels, using only sales from before each review day."""
    averages = np.stack([units[r - AVERAGE_WINDOW : r].mean(axis=0) for r in review_rows])
    # Rounding first stops float noise such as 14.000000001 becoming 15.
    return np.maximum(1, np.ceil(np.round(averages * days, 6)))


def load_prices(like: pd.DataFrame) -> pd.DataFrame:
    """Selling prices (days x series), in the same layout as `like`."""
    with duckdb.connect(str(config.DB_PATH), read_only=True) as con:
        df = con.execute(
            "SELECT s.date, p.product_type, s.item_id, s.store_id, s.sell_price"
            " FROM sales_dev s JOIN products p USING (item_id)"
        ).df()
    wide = df.pivot(
        index="date", columns=["product_type", "item_id", "store_id"], values="sell_price"
    )
    return wide.reindex(index=like.index, columns=like.columns)


def run_policy(units: np.ndarray, start: int, days: int, lead_time: int) -> SimResult:
    """Simulate from the warm-up onwards, then return the scored days only."""
    first = start - config.WARMUP_DAYS
    reviews = range(first, len(units), config.REVIEW_DAYS)
    targets = days_of_stock_targets(units, reviews, days)
    full = simulate(units[first:], targets, lead_time, config.REVIEW_DAYS)
    return SimResult(
        *(a[config.WARMUP_DAYS :] for a in (full.sold, full.lost, full.on_hand, full.ordered))
    )


def main() -> None:
    units, on_sale, types = load_panel()
    prices = load_prices(units)
    if units.index[-1].date() != config.VALID_END:
        raise SystemExit("Data must stop at the end of validation")
    start = units.index.get_loc(pd.Timestamp(config.VALID_START))
    y, price = units.to_numpy(), prices.to_numpy()[start:]
    if np.isnan(price).any() or not on_sale.to_numpy()[start:].all():
        raise SystemExit("Some products were not on sale during validation")

    rows, sensitivity = [], []
    for lead_time in LEAD_TIMES:
        for days in DAYS_OF_STOCK:
            result = run_policy(y, start, days, lead_time)
            for rate in HOLDING_RATES:
                metrics = score(result, price, config.GROSS_MARGIN, rate)
                sensitivity.append(
                    {"lead_time": lead_time, "holding_rate": rate, "days_of_stock": days, **metrics}
                )
            if lead_time != config.LEAD_TIME_DAYS:
                continue
            for name in ("all", "fast", "slow", "intermittent"):
                m = np.ones(len(types), bool) if name == "all" else types == name
                part = SimResult(
                    result.sold[:, m], result.lost[:, m], result.on_hand[:, m], result.ordered[:, m]
                )
                rows.append({
                    "days_of_stock": days,
                    "product_type": name,
                    **score(part, price[:, m], config.GROSS_MARGIN, config.HOLDING_RATE),
                })

    table, sensitivity = pd.DataFrame(rows), pd.DataFrame(sensitivity)
    best = sensitivity.loc[
        sensitivity.groupby(["lead_time", "holding_rate"])["total_cost"].idxmin()
    ]
    config.REPORTS_DIR.mkdir(exist_ok=True)
    for name, df in (("days_of_stock_validation", table), ("days_of_stock_sensitivity", sensitivity)):
        df.to_csv(
            config.REPORTS_DIR / f"{name}.csv", index=False, float_format="%.4f", lineterminator="\n"
        )
    with pd.option_context("display.width", 200):
        print(table[(table["product_type"] == "all") & (table["days_of_stock"] % 7 == 0)].round(3).to_string(index=False))
        cheapest = table.loc[table[table["product_type"] == "all"]["total_cost"].idxmin()]
        print(f"\nCheapest: {cheapest['days_of_stock']} days. By product type:")
        print(table[table["days_of_stock"] == cheapest["days_of_stock"]].round(3).to_string(index=False))
        print("\nCheapest rule under other assumptions:")
        print(best.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
