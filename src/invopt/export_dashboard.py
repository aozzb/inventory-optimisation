"""Write the small result files that the dashboard reads.

Run after invopt.final_test: uv run python -m invopt.export_dashboard

Nothing is trained or tuned here. The model from the final test is reused as it
is, and the export stops if its numbers differ from the published results.
"""

import numpy as np
import pandas as pd

from invopt import config, forecast
from invopt.days_of_stock import days_of_stock_targets
from invopt.features import origins_between, targets
from invopt.final_test import RULE_DAYS, SERVICE_LEVEL
from invopt.safety_stock import SafetyStock, setup, solve_level, whole_units
from invopt.simulator import SimResult, simulate

OUT_DIR = config.ROOT / "dashboard" / "results"
LEAD_TIMES = (3, 5, 7, 10, 14)
LEVELS = (
    0.70, 0.75, 0.80, 0.84, 0.87, 0.90, 0.92, 0.94, 0.95,
    0.96, 0.97, 0.975, 0.98, 0.985, 0.99, 0.993, 0.995, 0.998,
)
DAYS = range(5, 61)
DETAIL_SERIES = 40  # product-stores with a week-by-week chart


def window_total(daily: np.ndarray, days: int) -> np.ndarray:
    """Forecast total for `days` ahead. Past day 14, the 14-day average is carried on."""
    known = min(days, config.HORIZON_DAYS)
    return daily[:, :known].sum(axis=1) + (days - known) * daily.mean(axis=1)


def likely_cause(forecast_ratio: np.ndarray, worst_week_share: np.ndarray) -> np.ndarray:
    return np.select(
        [worst_week_share >= 0.6, forecast_ratio < 0.85],
        ["One bad week", "Forecast too low"],
        "Uneven demand",
    )


def main() -> None:
    period = config.TEST
    panel, reviews, sim = setup(period)
    models = forecast.load_models(period.early_model, period.late_model)
    known = [r for r in reviews if r + config.HORIZON_DAYS <= len(panel.units)]
    n_warmup = config.WARMUP_DAYS // config.REVIEW_DAYS
    calib = origins_between(panel, period.calib_start, period.calib_end)
    calib_daily = forecast.predict(models[period.early_model], panel, calib)
    daily = np.concatenate([
        forecast.predict(models[period.early_model], panel, known[:n_warmup]),
        forecast.predict(models[period.late_model], panel, known[n_warmup:]),
    ])

    def plan(lead_time: int) -> tuple[SafetyStock, np.ndarray]:
        """Safety stock and forecast totals for one lead time, one row per review."""
        days = lead_time + config.REVIEW_DAYS
        rows = [i for i, o in enumerate(calib) if panel.dates[o + days - 1].date() <= period.calib_end]
        actual = targets(panel, [calib[i] for i in rows], days).sum(axis=1)
        stock = SafetyStock.fit(actual, window_total(calib_daily, days)[rows], panel.types)
        total = window_total(daily, days)
        return stock, np.vstack([total, np.repeat(total[-1:], len(reviews) - len(known), axis=0)])

    def run(order_up_to: np.ndarray, lead_time: int) -> SimResult:
        r = simulate(sim.demand, whole_units(order_up_to), lead_time, config.REVIEW_DAYS)
        w = config.WARMUP_DAYS
        return SimResult(r.sold[w:], r.lost[w:], r.on_hand[w:], r.ordered[w:])

    def rule(days: float) -> np.ndarray:
        return days_of_stock_targets(panel.units, reviews, days)

    series = pd.DataFrame({
        "item_id": panel.items, "category": panel.categories, "product_type": panel.types,
        "department": pd.Series(panel.items).str.rsplit("_", n=1).str[0],
        "store": [f"CA_{i + 1}" for i in panel.static["store"]],
    })
    n = len(series)

    # --- Overview: the four results of the final test, by week, store and type ---
    published = pd.read_csv(config.REPORTS_DIR / "final_test_policies.csv")
    published = published[published["product_type"] == "all"].set_index(["comparison", "policy"])
    stock7, total7 = plan(config.LEAD_TIME_DAYS)
    weeks = np.arange(len(sim.price)) // 7
    week_start = panel.dates[-len(sim.price):][::7]
    results, weekly = {}, []

    def model(level: float) -> np.ndarray:
        return stock7.target(total7, level)

    rule_score = sim.score(run(rule(RULE_DAYS), config.LEAD_TIME_DAYS))
    same_fill = solve_level(model, sim, "fill_rate", rule_score["fill_rate"])
    same_stock = solve_level(model, sim, "avg_stock_value", rule_score["avg_stock_value"])
    for comparison, policy, order_up_to in (
        ("fixed_settings", "days_of_stock", rule(RULE_DAYS)),
        ("fixed_settings", "lightgbm", model(SERVICE_LEVEL)),
        ("same_fill_rate", "lightgbm", model(same_fill)),
        ("same_stock", "lightgbm", model(same_stock)),
    ):
        result = run(order_up_to, config.LEAD_TIME_DAYS)
        score, expected = sim.score(result), published.loc[(comparison, policy)]
        for metric in ("fill_rate", "avg_stock_value", "lost_sales_value", "total_cost"):
            if abs(score[metric] - expected[metric]) > 0.001:
                raise SystemExit(f"{comparison} {policy} {metric} does not match the final test")
        results[comparison, policy] = result
        for week, start in enumerate(week_start):
            m = weeks == week
            weekly.append(series[["store", "product_type"]].assign(
                comparison=comparison, policy=policy, week=start,
                sold_units=result.sold[m].sum(axis=0), lost_units=result.lost[m].sum(axis=0),
                lost_sales=(result.lost * sim.price)[m].sum(axis=0),
                stock_at_price=(result.on_hand * sim.price)[m].mean(axis=0),
            ))
    weekly = pd.concat(weekly).groupby(
        ["comparison", "policy", "week", "store", "product_type"], as_index=False
    ).sum()

    # --- Diagnosis: one row per product-store, plus weekly detail for the worst ---
    result = results["same_fill_rate", "lightgbm"]

    def by_week(values: np.ndarray) -> np.ndarray:
        return values.reshape(len(week_start), 7, n).sum(axis=1)

    demand, lost = by_week(result.sold + result.lost), by_week(result.lost)
    # The order that fills a week is placed a week earlier, from days 8 to 14.
    predicted = daily[n_warmup - 1 : n_warmup - 1 + len(week_start), 7:].sum(axis=1)
    diagnosis = series.assign(
        demand_units=demand.sum(axis=0), lost_units=lost.sum(axis=0),
        lost_sales=(result.lost * sim.price).sum(axis=0),
        sales=(result.sold * sim.price).sum(axis=0),
        stockout_days=(result.lost > 0).sum(axis=0),
        forecast_ratio=predicted.sum(axis=0) / np.maximum(demand.sum(axis=0), 1),
        worst_week_share=lost.max(axis=0) / np.maximum(lost.sum(axis=0), 1),
    )
    diagnosis["cause"] = likely_cause(diagnosis["forecast_ratio"], diagnosis["worst_week_share"])
    diagnosis.loc[diagnosis["lost_units"] == 0, "cause"] = "No lost sales"
    worst = diagnosis["lost_sales"].nlargest(DETAIL_SERIES).index
    stock_end = result.on_hand.reshape(len(week_start), 7, n)[:, -1]
    detail = pd.concat([
        pd.DataFrame({
            "item_id": series["item_id"][i], "store": series["store"][i], "week": week_start,
            "demand": demand[:, i], "forecast": predicted[:, i], "lost": lost[:, i],
            "stock_end": stock_end[:, i],
        }) for i in worst
    ])

    # --- Planner: every lead time and setting, plus order levels for the last full week ---
    groups = ["store", "category"]
    totals, levels = [], []

    def add_totals(lead_time: int, policy: str, setting: float, result: SimResult) -> None:
        totals.append(series[groups].assign(
            lead_time=lead_time, policy=policy, setting=setting,
            stock_at_price=(result.on_hand * sim.price).sum(axis=0) / len(sim.price),
            lost_sales=(result.lost * sim.price).sum(axis=0),
            lost_units=result.lost.sum(axis=0), sold_units=result.sold.sum(axis=0),
        ).groupby(["lead_time", "policy", "setting", *groups], as_index=False).sum())

    for lead_time in LEAD_TIMES:
        stock, total = plan(lead_time)
        table = series.assign(
            lead_time=lead_time, forecast=total[len(known) - 1],
        )
        for level in LEVELS:
            order_up_to = stock.target(total, level)
            add_totals(lead_time, "lightgbm", level, run(order_up_to, lead_time))
            table[f"level_{level}"] = whole_units(order_up_to[len(known) - 1]).astype("int16")
        levels.append(table)
        for days in DAYS:
            add_totals(lead_time, "days_of_stock", days, run(rule(days), lead_time))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in {
        "weekly": weekly, "diagnosis": diagnosis, "detail": detail,
        "planner_totals": pd.concat(totals), "planner_levels": pd.concat(levels),
    }.items():
        # Settings stay exact because the dashboard looks levels up by them.
        floats = frame.select_dtypes("float").columns.difference(["setting"])
        frame.astype({c: "float32" for c in floats}).to_parquet(OUT_DIR / f"{name}.parquet", index=False)
        print(f"{name}: {len(frame):,} rows, {(OUT_DIR / f'{name}.parquet').stat().st_size / 1024:.0f} KB")
    print("Order levels are for the week of", f"{panel.dates[known[-1]]:%Y-%m-%d}")
    print(diagnosis.groupby("cause")[["lost_sales"]].agg(["size", "sum"]).round(0))


if __name__ == "__main__":
    main()
