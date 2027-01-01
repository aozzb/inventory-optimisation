"""Run the final test, following docs/final_test_rules.md.

uv run python -m invopt.final_test --rehearse   same code on validation, saves nothing
uv run python -m invopt.final_test --run-once   the real test; refuses to run twice
"""

import sys

import numpy as np
import pandas as pd

from invopt import config, forecast
from invopt.baseline import score_forecast, seasonal_naive
from invopt.days_of_stock import days_of_stock_targets
from invopt.features import origins_between, targets
from invopt.metrics import seasonal_scale
from invopt.optimise import cost_by_series, run_scenarios
from invopt.safety_stock import build_plans, setup, solve_level

RULE_DAYS = 29
SERVICE_LEVEL = 0.985
TEST_BUDGETS = (50_000, 60_000, 70_000, 80_000)


def reduction_interval(ours: np.ndarray, rule: np.ndarray, items: np.ndarray) -> tuple[float, float]:
    """95% bootstrap interval for 1 - ours / rule, resampling whole products."""
    per_item = pd.DataFrame({"ours": ours, "rule": rule}).groupby(items).sum().to_numpy()
    rng = np.random.default_rng(config.RANDOM_SEED)
    draws = rng.integers(0, len(per_item), (5000, len(per_item)))
    totals = per_item[draws].sum(axis=1)
    return tuple(np.quantile(1 - totals[:, 0] / totals[:, 1], [0.025, 0.975]))


def evaluate(period: config.Period) -> dict[str, pd.DataFrame]:
    panel, reviews, sim = setup(period)
    if period.late_model == "test":
        model = forecast.fit(
            panel, period.calib_end, forecast.OBJECTIVE, forecast.NUM_LEAVES, forecast.ROUNDS
        )
        model.save_model(config.MODELS_DIR / "test.txt")
    plan = build_plans(panel, reviews, period)["lightgbm"]
    unit_cost = sim.price * (1 - config.GROSS_MARGIN)

    rule = sim.run(days_of_stock_targets(panel.units, reviews, RULE_DAYS))
    rule_score = sim.score(rule)
    same_fill = solve_level(plan.targets, sim, "fill_rate", rule_score["fill_rate"])
    same_stock = solve_level(plan.targets, sim, "avg_stock_value", rule_score["avg_stock_value"])
    rows = []
    for comparison, name, setting, result in (
        ("fixed_settings", "days_of_stock", RULE_DAYS, rule),
        ("fixed_settings", "lightgbm", SERVICE_LEVEL, sim.run(plan.targets(SERVICE_LEVEL))),
        ("same_fill_rate", "lightgbm", same_fill, sim.run(plan.targets(same_fill))),
        ("same_stock", "lightgbm", same_stock, sim.run(plan.targets(same_stock))),
    ):
        for kind in ("all", "fast", "slow", "intermittent"):
            mask = slice(None) if kind == "all" else panel.types == kind
            row = {"comparison": comparison, "policy": name, "setting": setting,
                   "product_type": kind, **sim.score(result, mask)}
            if kind == "all" and name == "lightgbm":
                for label, ours, theirs in (
                    ("stock_reduction", (result.on_hand * unit_cost).sum(axis=0),
                     (rule.on_hand * unit_cost).sum(axis=0)),
                    ("lost_sales_reduction", (result.lost * sim.price).sum(axis=0),
                     (rule.lost * sim.price).sum(axis=0)),
                    ("cost_reduction", cost_by_series(sim, result), cost_by_series(sim, rule)),
                ):
                    low, high = reduction_interval(ours, theirs, panel.items)
                    row |= {label: 1 - ours.sum() / theirs.sum(), f"{label}_low": low, f"{label}_high": high}
            rows.append(row)

    origins = origins_between(panel, period.score_start, period.score_end)
    late = forecast.load_models(period.late_model)[period.late_model]
    actual = targets(panel, origins)
    scale = seasonal_scale(panel.demand[panel.dates <= pd.Timestamp(period.calib_end)])
    accuracy = pd.concat([
        score_forecast(actual, values, scale, panel.types).assign(model=name)
        for name, values in (
            ("seasonal_naive", np.stack(
                [seasonal_naive(panel.units[:o], config.HORIZON_DAYS) for o in origins])),
            ("recent_average", forecast.recent_average(panel, origins)),
            ("lightgbm", forecast.predict(late, panel, origins)),
        )
    ])
    optimiser, _ = run_scenarios(panel, reviews, sim, plan, period, TEST_BUDGETS)
    print(f"Days not on sale: {np.isnan(actual).mean():.3%} of forecast days")
    print("Coverage by service level:", {k: round(v, 3) for k, v in plan.coverage.items()})
    return {"policies": pd.DataFrame(rows), "forecast": accuracy, "optimiser": optimiser}


def main() -> None:
    real = "--run-once" in sys.argv
    if real == ("--rehearse" in sys.argv):
        raise SystemExit("Choose --rehearse or --run-once")
    if real and (config.REPORTS_DIR / "final_test_policies.csv").exists():
        raise SystemExit("The final test has already been run. Its results are in reports/.")
    results = evaluate(config.TEST if real else config.VALIDATION)
    for name, df in results.items():
        if real:
            df.to_csv(
                config.REPORTS_DIR / f"final_test_{name}.csv",
                index=False, float_format="%.4f", lineterminator="\n",
            )
        with pd.option_context("display.width", 250, "display.max_columns", 40):
            print(f"\n{name}\n" + df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
