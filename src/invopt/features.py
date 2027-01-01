"""Forecast features. Sales features use only days before the forecast is made.

An "origin" is the row of the first day being forecast, so the last known sales
are on row `origin - 1`. Calendar events, SNAP days and prices for the 14 days
ahead are treated as known, because a retailer plans them in advance.
"""

import warnings

import duckdb
import numpy as np
import pandas as pd

from invopt import config
from invopt.baseline import load_panel
from invopt.days_of_stock import load_prices

CATEGORICAL = ["weekday", "event", "dept", "store"]


class Panel:
    """All inputs as days x series arrays, plus precomputed rolling statistics."""

    def __init__(self, units: pd.DataFrame, on_sale: pd.DataFrame, prices: pd.DataFrame,
                 calendar: pd.DataFrame, types: np.ndarray):
        self.dates, self.types = units.index, types
        self.units = units.to_numpy(float)
        self.price = prices.to_numpy(float)
        # Before a product launches, demand is unknown rather than zero.
        y = units.where(on_sale)
        self.demand = y.to_numpy(float)

        items = units.columns.get_level_values("item_id")
        self.items = items.to_numpy()
        self.categories = items.str.split("_").str[0].to_numpy()
        self.static = {
            "dept": pd.factorize(items.str.rsplit("_", n=1).str[0], sort=True)[0],
            "store": pd.factorize(units.columns.get_level_values("store_id"), sort=True)[0],
        }
        calendar = calendar.reindex(units.index)
        self.by_day = {
            "weekday": units.index.dayofweek.to_numpy(),
            "month": units.index.month.to_numpy(),
            "day_of_month": units.index.day.to_numpy(),
            "snap": calendar["snap"].to_numpy(float),
            "event": pd.factorize(calendar["event_name_1"], sort=True)[0] + 1,  # 0 = none
        }

        def rolling(frame: pd.DataFrame, days: int) -> np.ndarray:
            return frame.rolling(days, min_periods=1).mean().to_numpy()

        # Row t of each of these covers days up to and including t.
        sold = (y > 0).where(y.notna()).astype(float)
        rows = pd.DataFrame(np.arange(len(y))[:, None].repeat(y.shape[1], 1), y.index, y.columns)
        self.history = {f"mean_{d}": rolling(y, d) for d in (7, 14, 28, 56, 182, 364)}
        self.history["std_28"] = y.rolling(28, min_periods=2).std().to_numpy()
        self.history["sold_share_28"] = rolling(sold, 28)
        self.history["sold_share_91"] = rolling(sold, 91)
        self.history["days_since_sale"] = (rows - rows.where(y > 0).ffill()).to_numpy()
        self.price_mean = rolling(prices, 364)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-missing before launch
            self.weekday_mean = {k: self._weekday_mean(k) for k in (4, 13)}

    def _weekday_mean(self, weeks: int) -> np.ndarray:
        """Mean of the same weekday over the last `weeks` weeks, ending on each row."""
        padded = np.vstack([np.full((7 * (weeks - 1), self.demand.shape[1]), np.nan), self.demand])
        n = len(self.demand)
        return np.nanmean(np.stack([padded[7 * i : 7 * i + n] for i in range(weeks)]), axis=0)


def load_model_panel(table: str = "sales_dev") -> Panel:
    units, on_sale, types = load_panel(table)
    with duckdb.connect(str(config.DB_PATH), read_only=True) as con:
        calendar = con.execute(
            "SELECT date, snap, event_name_1 FROM calendar WHERE date <= ?", [units.index[-1]]
        ).df().set_index("date")
    return Panel(units, on_sale, load_prices(table), calendar, types)


def origins_between(panel: Panel, first, last, horizon: int = config.HORIZON_DAYS) -> list[int]:
    """Weekly origins from `first` whose whole forecast window ends by `last`."""
    start, end = (panel.dates.get_loc(pd.Timestamp(d)) for d in (first, last))
    return list(range(start, end - horizon + 2, config.REVIEW_DAYS))


def build_features(
    panel: Panel, origins: list[int], horizon: int = config.HORIZON_DAYS
) -> pd.DataFrame:
    """One row per origin, forecast day and series, in that order."""
    shape = (len(origins), horizon, panel.units.shape[1])
    origin = np.asarray(origins)[:, None]
    step = np.arange(horizon)[None, :]
    target = origin + step  # row being forecast
    last = np.broadcast_to(origin - 1, target.shape)  # last row with known sales
    same_weekday = target - 7 * (1 + step // 7)  # latest same weekday before the origin

    columns = {"days_ahead": np.broadcast_to((step + 1)[..., None], shape)}
    for name, values in panel.by_day.items():
        columns[name] = np.broadcast_to(values[target][..., None], shape)
    for name, values in panel.static.items():
        columns[name] = np.broadcast_to(values, shape)
    for name, values in panel.history.items():
        columns[name] = values[last]
    for weeks, values in panel.weekday_mean.items():
        columns[f"weekday_mean_{weeks}"] = values[same_weekday]
    # Centred on the same weekday 52 weeks ago.
    columns["last_year_7"] = panel.history["mean_7"][target - 364 + 3]
    columns["last_year_28"] = panel.history["mean_28"][target - 364 + 14]
    price = panel.price[target]
    columns["price"] = price
    columns["price_vs_year"] = price / panel.price_mean[last]
    columns["price_vs_now"] = price / panel.price[last]

    frame = pd.DataFrame(
        {k: np.ascontiguousarray(v, dtype=np.float32).ravel() for k, v in columns.items()},
        copy=False,
    )
    for name in CATEGORICAL:
        frame[name] = frame[name].astype(np.int32)
    return frame


def targets(panel: Panel, origins: list[int], horizon: int = config.HORIZON_DAYS) -> np.ndarray:
    """Actual demand: origins x horizon x series."""
    return np.stack([panel.demand[o : o + horizon] for o in origins])
