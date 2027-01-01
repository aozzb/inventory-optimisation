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


def load_columns(*names: str, table: str = "sales_dev") -> list[pd.DataFrame]:
    """Columns of `table` for the selected products, each as days x series."""
    with duckdb.connect(str(config.DB_PATH), read_only=True) as con:
        keys = con.execute(
            f"SELECT DISTINCT product_type, item_id, store_id FROM {table}"
            " JOIN products USING (item_id) ORDER BY ALL"
        ).fetchall()
        dates = con.execute(f"SELECT DISTINCT date FROM {table} ORDER BY date").df()["date"]
        data = con.execute(
            f"SELECT {', '.join(names)} FROM {table} JOIN products USING (item_id)"
            " ORDER BY product_type, item_id, store_id, date"
        ).fetchnumpy()
    columns = pd.MultiIndex.from_tuples(keys, names=["product_type", "item_id", "store_id"])
    frames = []
    for name in names:
        values = data[name]
        if np.ma.isMaskedArray(values):
            values = values.astype(float).filled(np.nan)
        # Every series has every date, so the sorted column reshapes exactly.
        grid = values.reshape(len(keys), len(dates)).T
        frames.append(pd.DataFrame(grid, index=pd.DatetimeIndex(dates), columns=columns))
    return frames


def load_panel(table: str = "sales_dev") -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Units and on-sale flags (days x series), and each series' product type."""
    units, on_sale = load_columns("units", "on_sale", table=table)
    return units.astype(float), on_sale, units.columns.get_level_values(0).to_numpy()


def score_forecast(
    actual: np.ndarray, forecast: np.ndarray, scale: np.ndarray, types: np.ndarray
) -> pd.DataFrame:
    """Accuracy by product type. Forecasts are origins x horizon x series."""
    series_mase = mase(actual, forecast, scale)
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
    return pd.DataFrame(rows)


def evaluate(units: pd.DataFrame, on_sale: pd.DataFrame, types: np.ndarray) -> pd.DataFrame:
    y = units.to_numpy()
    # Days when a product was not on sale are unknown demand, not zero demand.
    y_scored = np.where(on_sale.to_numpy(), y, np.nan)
    origins = weekly_origins(units.index)
    actual = np.stack([y_scored[o : o + config.HORIZON_DAYS] for o in origins])
    forecast = np.stack([seasonal_naive(y[:o], config.HORIZON_DAYS) for o in origins])
    train_rows = units.index <= pd.Timestamp(config.TRAIN_END)
    print(
        f"{len(origins)} weekly origins, {units.index[origins[0]]:%Y-%m-%d} to"
        f" {units.index[origins[-1]]:%Y-%m-%d} | days skipped as not on sale:"
        f" {np.isnan(actual).mean():.2%}"
    )
    return score_forecast(actual, forecast, seasonal_scale(y_scored[train_rows]), types)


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
