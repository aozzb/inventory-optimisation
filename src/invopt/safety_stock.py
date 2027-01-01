"""Order up to forecast demand plus safety stock, and compare with days of stock.

Run after invopt.forecast: uv run python -m invopt.safety_stock

Safety stock comes from the forecast's actual errors on the calibration period
(the last 26 weeks of training), not from a normal distribution.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from invopt import config, forecast
from invopt.days_of_stock import DAYS_OF_STOCK, days_of_stock_targets
from invopt.features import Panel, load_model_panel, origins_between, targets
from invopt.simulator import SimResult, score, simulate

SERVICE_LEVELS = np.round(np.r_[np.arange(0.70, 0.98, 0.02), np.arange(0.98, 0.9981, 0.002)], 3)
SHRINK_WEEKS = 10


@dataclass
class SafetyStock:
    """Turns past forecast errors into safety stock for any service level."""

    size: np.ndarray  # typical error of each series, relative to sqrt(forecast + 1)
    pooled: dict[str, np.ndarray]  # standardised errors, pooled by product type
    types: np.ndarray

    @classmethod
    def fit(cls, actual: np.ndarray, predicted: np.ndarray, types: np.ndarray) -> "SafetyStock":
        """Inputs are 14-day totals, origins x series. Missing actuals are skipped."""
        # Errors grow with volume, so measure them against sqrt(forecast + 1).
        z = (actual - predicted) / np.sqrt(predicted + 1)
        weeks = (~np.isnan(z)).sum(axis=0)
        size, pooled = np.ones(z.shape[1]), {}
        for name in np.unique(types):
            m = types == name
            # 25 weeks is little evidence, so pull each series towards its type.
            typical = np.nanmean(z[:, m] ** 2)
            size[m] = np.sqrt(
                (np.nansum(z[:, m] ** 2, axis=0) + SHRINK_WEEKS * typical) / (weeks[m] + SHRINK_WEEKS)
            )
            standardised = (z[:, m] / size[m]).ravel()
            pooled[name] = standardised[~np.isnan(standardised)]
        return cls(size, pooled, types)

    def target(self, predicted: np.ndarray, level: float | np.ndarray) -> np.ndarray:
        """14-day demand that should be covered with probability `level`.

        `level` is one number for everything, or one per series.
        """
        levels = np.broadcast_to(level, self.types.shape)
        q = np.zeros(len(self.types))
        for name, errors in self.pooled.items():
            m = self.types == name
            q[m] = np.quantile(errors, levels[m])
        return predicted + q * self.size * np.sqrt(predicted + 1)


def whole_units(order_up_to: np.ndarray) -> np.ndarray:
    """Round up to whole units, and always aim to hold at least one."""
    return np.maximum(1, np.ceil(np.round(order_up_to, 6)))


@dataclass
class Simulation:
    """Everything needed to run any policy on validation under the same conditions."""

    demand: np.ndarray
    price: np.ndarray  # scored days only
    types: np.ndarray
    margin: float | np.ndarray = config.GROSS_MARGIN  # one number, or one per series

    def run(self, order_up_to: np.ndarray) -> SimResult:
        levels = whole_units(order_up_to)
        r = simulate(self.demand, levels, config.LEAD_TIME_DAYS, config.REVIEW_DAYS)
        w = config.WARMUP_DAYS
        return SimResult(r.sold[w:], r.lost[w:], r.on_hand[w:], r.ordered[w:])

    def score(self, result: SimResult, mask=slice(None)) -> dict:
        part = SimResult(*(a[:, mask] for a in (result.sold, result.lost, result.on_hand, result.ordered)))
        margin = np.broadcast_to(self.margin, self.types.shape)[mask]
        return score(part, self.price[:, mask], margin, config.HOLDING_RATE)


def solve_level(
    policy, sim: Simulation, metric: str, goal: float, low: float = 0.5, high: float = 0.9995
) -> float:
    """Highest setting at which `metric` (which rises with it) is within `goal`."""
    for _ in range(18):
        middle = (low + high) / 2
        if sim.score(sim.run(policy(middle)))[metric] <= goal:
            low = middle
        else:
            high = middle
    return low


@dataclass
class ForecastPlan:
    """A forecast of 14-day demand for every review, with its safety stock."""

    stock: SafetyStock
    calib_total: np.ndarray  # forecasts for the calibration period
    total: np.ndarray  # one row per review
    coverage: dict[float, float]

    def targets(self, level: float | np.ndarray) -> np.ndarray:
        return self.stock.target(self.total, level)


def build_plans(
    panel: Panel, reviews: list[int], period: config.Period = config.VALIDATION
) -> dict[str, ForecastPlan]:
    """Plans for the 28-day average and for LightGBM.

    Warm-up weeks fall inside the calibration period, so the early model, which
    has not seen them, forecasts those. The late model forecasts the scored weeks.
    """
    calib = origins_between(panel, period.calib_start, period.calib_end)
    calib_actual = targets(panel, calib).sum(axis=1)
    # Orders from the last review arrive after scoring ends and cannot affect it,
    # so it repeats the previous forecast instead of looking past the period.
    known = [r for r in reviews if r + config.HORIZON_DAYS <= len(panel.units)]
    warmup = [r for r in known if panel.dates[r] < pd.Timestamp(period.score_start)]
    scored = known[len(warmup):]
    models = forecast.load_models(period.early_model, period.late_model)
    early, late = models[period.early_model], models[period.late_model]

    totals = {
        "recent_average": (
            forecast.recent_average(panel, calib).sum(axis=1),
            forecast.recent_average(panel, known).sum(axis=1),
        ),
        "lightgbm": (
            forecast.predict(early, panel, calib).sum(axis=1),
            np.vstack([
                forecast.predict(early, panel, warmup).sum(axis=1),
                forecast.predict(late, panel, scored).sum(axis=1),
            ]),
        ),
    }
    actual = targets(panel, scored).sum(axis=1)
    known_demand = ~np.isnan(actual)
    plans = {}
    for name, (calib_total, total) in totals.items():
        stock = SafetyStock.fit(calib_actual, calib_total, panel.types)
        padded = np.vstack([total, np.repeat(total[-1:], len(reviews) - len(known), axis=0)])
        coverage = {
            level: float(
                np.mean((actual <= stock.target(total[len(warmup):], level))[known_demand])
            )
            for level in (0.80, 0.90, 0.95, 0.98, 0.99)
        }
        plans[name] = ForecastPlan(stock, calib_total, padded, coverage)
    return plans


def setup(period: config.Period = config.VALIDATION) -> tuple[Panel, list[int], Simulation]:
    """Data, review days and simulation for one period."""
    panel = load_model_panel(period.table)
    if panel.dates[-1].date() != period.score_end:
        raise SystemExit("Data must stop at the end of the scored period")
    start = panel.dates.get_loc(pd.Timestamp(period.score_start))
    first = start - config.WARMUP_DAYS
    reviews = list(range(first, len(panel.units), config.REVIEW_DAYS))
    # If a product leaves the shelf, value its remaining stock at its last price.
    price = pd.DataFrame(panel.price).ffill().to_numpy()
    sim = Simulation(panel.units[first:], price[start:], panel.types)
    return panel, reviews, sim


def main() -> None:
    panel, reviews, sim = setup()
    plans = build_plans(panel, reviews)
    policies = {f"{name}_safety_stock": plan.targets for name, plan in plans.items()}

    def days_policy(days):
        return days_of_stock_targets(panel.units, reviews, days)

    curves = [
        {"policy": "days_of_stock", "setting": d, **sim.score(sim.run(days_policy(d)))}
        for d in DAYS_OF_STOCK
    ] + [
        {"policy": name, "setting": level, **sim.score(sim.run(policy(level)))}
        for name, policy in policies.items() for level in SERVICE_LEVELS
    ]
    curves = pd.DataFrame(curves)
    best = curves.loc[curves.groupby("policy")["total_cost"].idxmin()]
    rule = best[best["policy"] == "days_of_stock"].iloc[0]

    rows = []

    def add(comparison, name, setting, result):
        for kind in ("all", "fast", "slow", "intermittent"):
            mask = slice(None) if kind == "all" else panel.types == kind
            rows.append({"comparison": comparison, "policy": name, "setting": setting,
                         "product_type": kind, **sim.score(result, mask)})

    add("rule", "days_of_stock", rule["setting"], sim.run(days_policy(int(rule["setting"]))))
    for name, policy in policies.items():
        for comparison, metric in (("equal_stock", "avg_stock_value"), ("equal_fill_rate", "fill_rate")):
            level = solve_level(policy, sim, metric, rule[metric])
            add(comparison, name, level, sim.run(policy(level)))
    comparison = pd.DataFrame(rows)

    for name, df in (("policy_curves_validation", curves), ("policy_comparison_validation", comparison)):
        df.to_csv(
            config.REPORTS_DIR / f"{name}.csv", index=False, float_format="%.4f", lineterminator="\n"
        )
    with pd.option_context("display.width", 220):
        print("Cheapest setting of each policy:\n" + best.round(4).to_string(index=False))
        print("\nAgainst the best days-of-stock rule:\n" + comparison.round(4).to_string(index=False))
        print("\nShare of 14-day periods covered, by service level asked for:")
        print(pd.DataFrame({k: p.coverage for k, p in plans.items()}).round(3).to_string())


if __name__ == "__main__":
    main()
