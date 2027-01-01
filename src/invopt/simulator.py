"""Day-by-day inventory simulator, shared by every stocking policy.

A policy only supplies order-up-to targets. Each day:
  1. deliveries due that morning arrive
  2. on review days, order enough to bring stock on hand + on order up to target
  3. demand is served from stock, and anything unmet is a lost sale
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class SimResult:
    """Arrays of days x series."""

    sold: np.ndarray
    lost: np.ndarray
    on_hand: np.ndarray  # at the end of the day
    ordered: np.ndarray


def simulate(
    demand: np.ndarray, targets: np.ndarray, lead_time: int, review_days: int
) -> SimResult:
    """Run one policy. `targets` has one row per review; the first is on day 0.

    Stock starts at the first target, with nothing on order.
    """
    n_days, n_series = demand.shape
    if lead_time < 1:
        raise ValueError("lead_time must be at least 1 day")
    if targets.shape != (len(range(0, n_days, review_days)), n_series):
        raise ValueError("targets needs one row per review day")
    if np.isnan(demand).any() or np.isnan(targets).any():
        raise ValueError("demand and targets must not contain missing values")

    sold, lost, on_hand, ordered = (np.zeros((n_days, n_series)) for _ in range(4))
    arrivals = np.zeros((n_days + lead_time, n_series))
    stock = targets[0].astype(float)
    on_order = np.zeros(n_series)

    for day in range(n_days):
        stock = stock + arrivals[day]
        on_order = on_order - arrivals[day]
        if day % review_days == 0:
            order = np.maximum(0, targets[day // review_days] - stock - on_order)
            arrivals[day + lead_time] += order
            on_order = on_order + order
            ordered[day] = order
        sold[day] = np.minimum(stock, demand[day])
        lost[day] = demand[day] - sold[day]
        stock = stock - sold[day]
        on_hand[day] = stock
    return SimResult(sold, lost, on_hand, ordered)


def score(result: SimResult, price: np.ndarray, margin: float, holding_rate: float) -> dict:
    """Business metrics, added up over every day and series passed in."""
    unit_cost = price * (1 - margin)
    stock_value = result.on_hand * unit_cost
    holding_cost = stock_value.sum() * holding_rate / 365
    lost_margin = (result.lost * price * margin).sum()
    demand = result.sold.sum() + result.lost.sum()
    return {
        "fill_rate": result.sold.sum() / demand,
        "lost_units": result.lost.sum(),
        "lost_sales_value": (result.lost * price).sum(),
        "avg_stock_value": stock_value.sum(axis=1).mean(),
        "holding_cost": holding_cost,
        "lost_margin": lost_margin,
        "total_cost": holding_cost + lost_margin,
    }
