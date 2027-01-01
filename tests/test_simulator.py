import numpy as np
import pytest

from invopt.days_of_stock import AVERAGE_WINDOW, days_of_stock_targets, run_policy
from invopt.simulator import SimResult, score, simulate


def simulate_one_by_one(demand, targets, lead_time, review_days):
    """Separate, slow version: one series at a time, tracking each delivery."""
    sold = np.zeros(demand.shape)
    on_hand = np.zeros(demand.shape)
    for s in range(demand.shape[1]):
        stock, deliveries = targets[0][s], []
        for day in range(len(demand)):
            stock += sum(q for due, q in deliveries if due == day)
            deliveries = [(due, q) for due, q in deliveries if due > day]
            if day % review_days == 0:
                gap = targets[day // review_days][s] - stock - sum(q for _, q in deliveries)
                if gap > 0:
                    deliveries.append((day + lead_time, gap))
            sold[day, s] = min(stock, demand[day, s])
            stock -= sold[day, s]
            on_hand[day, s] = stock
    return sold, on_hand


@pytest.mark.parametrize("lead_time", [1, 3, 7, 14])
def test_matches_independent_version(lead_time):
    rng = np.random.default_rng(lead_time)
    demand = rng.poisson(rng.uniform(0.1, 5, 30), (91, 30)).astype(float)
    targets = rng.integers(1, 60, (13, 30)).astype(float)
    result = simulate(demand, targets, lead_time, 7)
    sold, on_hand = simulate_one_by_one(demand, targets, lead_time, 7)
    assert np.array_equal(result.sold, sold)
    assert np.array_equal(result.on_hand, on_hand)
    assert np.array_equal(result.sold + result.lost, demand)
    assert result.lost.sum() > 0 and result.on_hand.min() >= 0


def test_hand_worked_example():
    # Target 10, demand 2 a day, lead time 3. Day 0 orders nothing. Stock runs out
    # after day 4. Day 7 orders 10, arriving on day 10. Days 5 to 9 lose 2 each.
    result = simulate(np.full((14, 1), 2.0), np.array([[10.0], [10.0]]), 3, 7)
    assert result.on_hand[:, 0].tolist() == [8, 6, 4, 2, 0, 0, 0, 0, 0, 0, 8, 6, 4, 2]
    assert result.lost[:, 0].tolist() == [0] * 5 + [2] * 5 + [0] * 4
    assert result.ordered[:, 0].tolist() == [0] * 7 + [10] + [0] * 6


def test_costs_match_hand_calculation():
    result = SimResult(
        sold=np.array([[3.0]]), lost=np.array([[1.0]]),
        on_hand=np.array([[5.0]]), ordered=np.array([[0.0]]),
    )
    m = score(result, price=np.array([[10.0]]), margin=0.3, holding_rate=0.365)
    assert m["fill_rate"] == pytest.approx(0.75)
    assert m["avg_stock_value"] == pytest.approx(35)  # 5 units at a cost of 7
    assert m["holding_cost"] == pytest.approx(0.035)
    assert m["lost_margin"] == pytest.approx(3)
    assert m["total_cost"] == pytest.approx(3.035)


def test_targets_use_only_earlier_sales():
    units = np.random.default_rng(0).poisson(3, (60, 4)).astype(float)
    changed = units.copy()
    changed[35:] = 999  # the review day itself and everything after it
    before = days_of_stock_targets(units, range(35, 36), 14)
    assert np.array_equal(before, days_of_stock_targets(changed, range(35, 36), 14))
    assert np.array_equal(before[0], np.ceil(units[35 - AVERAGE_WINDOW : 35].sum(axis=0) / 2))


def test_target_is_at_least_one_unit():
    assert days_of_stock_targets(np.zeros((40, 2)), range(28, 29), 14).tolist() == [[1, 1]]


def test_steady_demand_with_enough_stock_is_never_lost():
    units = np.full((300, 2), 4.0)
    assert run_policy(units, 118, days=14, lead_time=7).lost.sum() == 0
    assert run_policy(units, 118, days=13, lead_time=7).lost.sum() > 0


def test_bad_inputs_are_rejected():
    with pytest.raises(ValueError):
        simulate(np.ones((14, 1)), np.ones((3, 1)), 7, 7)
    with pytest.raises(ValueError):
        simulate(np.array([[np.nan]]), np.ones((1, 1)), 7, 7)
