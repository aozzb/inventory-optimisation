"""Score the seasonal-naive forecast on the validation period.

Run: uv run python -m invopt.baseline

Each week, on the eve of an ordering day, forecast the next 14 days by repeating
the last 7. Then move forward a week and repeat.
"""

import duckdb
import numpy as np
import pandas as pd

from invopt import config
from invopt.metrics import bias, mase, seasonal_scale, wape


def seasonal_naive(history: np.ndarray, horizon: int, season: int = 7) -> np.ndarray:
    """Repeat the last `season` days. `history` is days x series, oldest first."""
    repeats = -(-horizon // season)
    return np.tile(history[-season:], (repeats, 1))[:horizon]


def weekly_origins(dates: pd.DatetimeIndex) -> list[int]:
    """Row of the first forecast day, for each origin that fits in validation."""
    first = dates.get_loc(pd.Timestamp(config.VALID_START))
    last = dates.get_loc(pd.Timestamp(config.VALID_END)) - config.HORIZON_DAYS + 1
    return list(range(first, last + 1, config.REVIEW_DAYS))


def load_panel() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Units and on-sale flags (days x series), and each series' product type."""
    with duckdb.connect(str(config.DB_PATH), read_only=True) as con:
        df = con.execute(
            "SELECT s.date, s.item_id, s.store_id, s.units, s.on_sale, p.product_type"
            " FROM sales_dev s JOIN products p USING (item_id)"
        ).df()
    wide = df.pivot(index="date", columns=["product_type", "item_id", "store_id"])
    units = wide["units"].astype(float)
    return units, wide["on_sale"].astype(bool), units.columns.get_level_values(0).to_numpy()


def evaluate(units: pd.DataFrame, on_sale: pd.DataFrame, types: np.ndarray) -> pd.DataFrame:
    y = units.to_numpy()
    # Days when a product was not on sale are unknown demand, not zero demand.
    y_scored = np.where(on_sale.to_numpy(), y, np.nan)
    origins = weekly_origins(units.index)
    actual = np.stack([y_scored[o : o + config.HORIZON_DAYS] for o in origins])
    forecast = np.stack([seasonal_naive(y[:o], config.HORIZON_DAYS) for o in origins])

    train_rows = units.index <= pd.Timestamp(config.TRAIN_END)
    series_mase = mase(actual, forecast, seasonal_scale(y_scored[train_rows]))
    # Orders depend on the 14-day total, so score that as well as single days.
    actual_total, forecast_total = actual.sum(axis=1), forecast.sum(axis=1)

    rows = []
    for name in ("fast", "slow", "intermittent", "all"):
        m = np.ones(len(types), bool) if name == "all" else types == name
        rows.append({
            "product_type": name,
            "series": int(m.sum()),
            "daily_wape": wape(actual[..., m], forecast[..., m]),
            "daily_mase": float(np.nanmean(series_mase[m])),
            "daily_bias": bias(actual[..., m], forecast[..., m]),
            "total_14d_wape": wape(actual_total[:, m], forecast_total[:, m]),
            "total_14d_bias": bias(actual_total[:, m], forecast_total[:, m]),
        })
    print(
        f"{len(origins)} weekly origins, {units.index[origins[0]]:%Y-%m-%d} to"
        f" {units.index[origins[-1]]:%Y-%m-%d} | days skipped as not on sale:"
        f" {np.isnan(actual).mean():.2%}"
    )
    return pd.DataFrame(rows)


def main() -> None:
    result = evaluate(*load_panel())
    config.REPORTS_DIR.mkdir(exist_ok=True)
    result.to_csv(
        config.REPORTS_DIR / "baseline_validation.csv",
        index=False, float_format="%.4f", lineterminator="\n",
    )
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
