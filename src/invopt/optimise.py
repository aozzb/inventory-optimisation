"""Choose a service level for each product and store within a stock budget.

Run after invopt.forecast: uv run python -m invopt.optimise

An integer program picks one service level per product-store to minimise expected
lost margin plus holding cost. Expected costs use training data only.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pulp

from invopt import config
from invopt.days_of_stock import days_of_stock_targets
from invopt.features import Panel
from invopt.safety_stock import (
    ForecastPlan, SafetyStock, Simulation, build_plans, setup, solve_level, whole_units,
)
from invopt.simulator import simulate

# Closely spaced, so that the plan is not beaten by a shared level between options.
SERVICE_LEVELS = (
    0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.94,
    0.95, 0.96, 0.97, 0.98, 0.985, 0.99, 0.993, 0.995, 0.998,
)
BUDGETS = (50_000, 60_000, 70_000, 80_000, 90_000, 100_000)
# Made-up margins to test when optimising pays off. The average is still about 30%.
SCENARIOS = {
    "same_margin": {"FOODS": 0.30, "HOUSEHOLD": 0.30, "HOBBIES": 0.30},
    "mixed_margins": {"FOODS": 0.20, "HOUSEHOLD": 0.35, "HOBBIES": 0.45},
}


@dataclass
class Options:
    """Expected result of each service level: levels x series."""

    stock_units: np.ndarray  # average stock on hand
    lost_units: np.ndarray  # lost sales per week


def expected_options(stock: SafetyStock, predicted: np.ndarray, levels=SERVICE_LEVELS) -> Options:
    """Estimate average stock and lost sales from past forecasts and their errors.

    An order arrives after 7 days and must last until day 14, so stock is averaged
    over days 8 to 14, with demand spread evenly over the 14 days.
    """
    probs = (np.arange(200) + 0.5) / 200
    n = len(stock.types)
    # 200 equally likely values of 14-day demand for each past forecast.
    errors = np.zeros((200, n))
    for name, pooled in stock.pooled.items():
        errors[:, stock.types == name] = np.quantile(pooled, probs)[:, None]
    demand = np.maximum(
        0, predicted[:, None, :] + errors[None] * stock.size * np.sqrt(predicted + 1)[:, None, :]
    )
    used = [(config.LEAD_TIME_DAYS + d) / config.HORIZON_DAYS for d in range(1, config.REVIEW_DAYS + 1)]

    on_hand, lost = np.zeros((len(levels), n)), np.zeros((len(levels), n))
    for i, level in enumerate(levels):
        target = whole_units(stock.target(predicted, level))[:, None, :]
        lost[i] = np.maximum(0, demand - target).mean(axis=(0, 1))
        on_hand[i] = np.mean(
            [np.maximum(0, target - share * demand).mean(axis=(0, 1)) for share in used], axis=0
        )
    return Options(on_hand, lost)


def stock_correction(
    plan: ForecastPlan, calib_demand: np.ndarray, unit_cost: np.ndarray, level: float = 0.95
) -> float:
    """Simulated / estimated stock on the calibration period (training data only).

    The estimate misses stock left over when a forecast falls, since stock cannot
    be sent back. The first 4 weeks are skipped to let starting stock settle.
    """
    order_up_to = whole_units(plan.stock.target(plan.calib_total, level))
    days = len(order_up_to) * config.REVIEW_DAYS
    result = simulate(
        calib_demand[:days], order_up_to, config.LEAD_TIME_DAYS, config.REVIEW_DAYS
    )
    simulated = (result.on_hand[28:] * unit_cost).sum(axis=1).mean()
    estimated = expected_options(plan.stock, plan.calib_total[4:], (level,)).stock_units[0]
    return float(simulated / (estimated * unit_cost).sum())


def choose_levels(stock_value: np.ndarray, weekly_cost: np.ndarray, budget: float) -> np.ndarray:
    """Pick one option per series: lowest total cost with total stock within budget.

    Both inputs are options x series. Returns the chosen option for each series.
    """
    n_options, n_series = stock_value.shape
    problem = pulp.LpProblem("service_levels", pulp.LpMinimize)
    pick = [
        [pulp.LpVariable(f"x_{i}_{s}", cat="Binary") for s in range(n_series)] for i in range(n_options)
    ]
    cells = [(i, s) for i in range(n_options) for s in range(n_series)]
    problem += pulp.LpAffineExpression([(pick[i][s], float(weekly_cost[i, s])) for i, s in cells])
    problem += pulp.LpAffineExpression([(pick[i][s], float(stock_value[i, s])) for i, s in cells]) <= budget
    for s in range(n_series):
        problem += pulp.lpSum(pick[i][s] for i in range(n_options)) == 1
    problem.solve(pulp.PULP_CBC_CMD(msg=False, gapRel=1e-4, timeLimit=60))
    if pulp.LpStatus[problem.status] != "Optimal":
        raise ValueError(f"No plan fits a budget of {budget:,.0f}")
    return np.array([[v.value() for v in row] for row in pick]).argmax(axis=0)


def paired_interval(difference: np.ndarray, items: np.ndarray) -> tuple[float, float]:
    """95% bootstrap interval for a total, resampling whole products."""
    per_item = pd.Series(difference).groupby(items).sum().to_numpy()
    rng = np.random.default_rng(config.RANDOM_SEED)
    draws = rng.integers(0, len(per_item), (5000, len(per_item)))
    return tuple(np.quantile(per_item[draws].sum(axis=1), [0.025, 0.975]))


def cost_by_series(sim: Simulation, result) -> np.ndarray:
    unit_cost = sim.price * (1 - sim.margin)
    holding = (result.on_hand * unit_cost).sum(axis=0) * config.HOLDING_RATE / 365
    return holding + (result.lost * sim.price * sim.margin).sum(axis=0)


def compare(
    plan: ForecastPlan, sim: Simulation, options: Options, days_policy, last_price, items, budgets
) -> tuple[list, list]:
    """All three policies at the same simulated stock value, for each budget."""
    stock_value = options.stock_units * last_price * (1 - sim.margin)
    weekly_cost = (
        stock_value * config.HOLDING_RATE * 7 / 365 + options.lost_units * last_price * sim.margin
    )
    rows, choices = [], []
    for budget in budgets:
        chosen = choose_levels(stock_value, weekly_cost, budget)
        levels = np.array(SERVICE_LEVELS)[chosen]
        optimised = sim.run(plan.targets(levels))
        # The other policies get exactly the stock that the optimised plan used.
        goal = sim.score(optimised)["avg_stock_value"]
        shared = solve_level(plan.targets, sim, "avg_stock_value", goal)
        days = solve_level(days_policy, sim, "avg_stock_value", goal, low=5, high=60)
        uniform = sim.run(plan.targets(shared))
        low, high = paired_interval(cost_by_series(sim, optimised) - cost_by_series(sim, uniform), items)
        for name, setting, result in (
            ("days_of_stock", days, sim.run(days_policy(days))),
            ("one_service_level", shared, uniform),
            ("optimised_levels", np.nan, optimised),
        ):
            rows.append({"budget": budget, "policy": name, "setting": setting, **sim.score(result)})
        rows[-1] |= {
            "planned_stock": stock_value[chosen, np.arange(len(chosen))].sum(),
            "saving_vs_one_level_low": -high, "saving_vs_one_level_high": -low,
        }
        choices.append({"budget": budget, **{
            f"{level:.1%}": int((levels == level).sum()) for level in SERVICE_LEVELS
        }})
    return rows, choices


def run_scenarios(
    panel: Panel, reviews: list[int], sim: Simulation, plan: ForecastPlan,
    period: config.Period = config.VALIDATION, budgets=BUDGETS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Policy comparison and chosen levels for every margin scenario and budget."""
    last_known_day = panel.dates.get_loc(pd.Timestamp(period.calib_end))
    options = expected_options(plan.stock, plan.calib_total)
    calib_start = panel.dates.get_loc(pd.Timestamp(period.calib_start))
    last_price = panel.price[last_known_day]
    factor = stock_correction(
        plan, panel.units[calib_start : last_known_day + 1], last_price * (1 - config.GROSS_MARGIN)
    )
    options.stock_units *= factor
    print(f"Stock estimates scaled by {factor:.3f}, measured before the scored period")

    rows, choices = [], []
    for scenario, margins in SCENARIOS.items():
        sim.margin = np.array([margins[c] for c in panel.categories])
        r, c = compare(
            plan, sim, options, lambda d: days_of_stock_targets(panel.units, reviews, d),
            last_price, panel.items, budgets,
        )
        rows += [{"scenario": scenario, **x} for x in r]
        choices += [{"scenario": scenario, **x} for x in c]
    return pd.DataFrame(rows), pd.DataFrame(choices)


def main() -> None:
    panel, reviews, sim = setup()
    table, choices = run_scenarios(panel, reviews, sim, build_plans(panel, reviews)["lightgbm"])
    for name, df in (("optimiser_validation", table), ("optimiser_levels", choices)):
        df.to_csv(
            config.REPORTS_DIR / f"{name}.csv", index=False, float_format="%.4f", lineterminator="\n"
        )
    with pd.option_context("display.width", 250):
        for scenario, part in table.groupby("scenario", sort=False):
            print(f"\n{scenario}")
            wide = part.pivot(index="budget", columns="policy", values=["fill_rate", "lost_margin", "total_cost"])
            print(wide.round(3).to_string())
            print(part[part["policy"] == "optimised_levels"][[
                "budget", "planned_stock", "avg_stock_value",
                "saving_vs_one_level_low", "saving_vs_one_level_high",
            ]].round(0).to_string(index=False))
        print("\nSeries given each service level:\n" + choices.to_string(index=False))


if __name__ == "__main__":
    main()
