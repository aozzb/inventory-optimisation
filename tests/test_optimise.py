from itertools import product

import numpy as np
import pytest

from invopt.optimise import choose_levels, expected_options, paired_interval
from invopt.safety_stock import SafetyStock


def test_matches_brute_force():
    rng = np.random.default_rng(3)
    for _ in range(5):
        stock = np.sort(rng.uniform(1, 50, (3, 6)), axis=0)
        cost = np.sort(rng.uniform(1, 50, (3, 6)), axis=0)[::-1]
        budget = (stock.min(axis=0).sum() + stock.max(axis=0).sum()) / 2
        series = np.arange(6)
        best = min(
            cost[list(p), series].sum()
            for p in product(range(3), repeat=6) if stock[list(p), series].sum() <= budget
        )
        chosen = choose_levels(stock, cost, budget)
        assert stock[chosen, series].sum() <= budget + 1e-6
        assert cost[chosen, series].sum() == pytest.approx(best, rel=2e-4)


def test_impossible_budget_is_rejected():
    with pytest.raises(ValueError, match="No plan fits"):
        choose_levels(np.full((2, 3), 10.0), np.ones((2, 3)), 5)


def test_expected_stock_and_lost_sales_match_monte_carlo():
    rng = np.random.default_rng(0)
    types = np.repeat("fast", 300)
    mean = np.full((25, 300), 28.0)
    stock = SafetyStock.fit(rng.poisson(mean).astype(float), mean, types)
    levels = (0.8, 0.95)
    options = expected_options(stock, mean, levels)
    daily = rng.poisson(2.0, (100_000, 14)).cumsum(axis=1)
    for i, level in enumerate(levels):
        target = np.ceil(stock.target(mean[0], level))[0]
        on_hand = np.maximum(0, target - daily[:, 7:]).mean()
        lost = np.maximum(0, daily[:, -1] - target).mean()
        assert options.stock_units[i].mean() == pytest.approx(on_hand, rel=0.05)
        assert options.lost_units[i].mean() == pytest.approx(lost, abs=0.1)


def test_higher_levels_mean_more_stock_and_fewer_lost_sales():
    rng = np.random.default_rng(1)
    mean = rng.uniform(0.2, 30, (25, 50))
    stock = SafetyStock.fit(rng.poisson(mean).astype(float), mean, np.repeat("slow", 50))
    options = expected_options(stock, mean, (0.5, 0.9, 0.99))
    assert (np.diff(options.stock_units, axis=0) >= 0).all()
    assert (np.diff(options.lost_units, axis=0) <= 0).all()


def test_bigger_margin_gets_the_scarce_stock():
    stock = np.array([[1.0, 1.0], [5.0, 5.0]])
    lost = np.array([[4.0, 4.0], [0.0, 0.0]])
    assert choose_levels(stock, lost * np.array([0.2, 0.5]), 6).tolist() == [0, 1]


def test_interval_covers_zero_for_noise_and_excludes_it_for_a_clear_gain():
    items = np.repeat(np.arange(100), 4)
    noise = np.random.default_rng(0).normal(0, 1, 400)
    low, high = paired_interval(noise, items)
    assert low < 0 < high
    assert paired_interval(noise + 5, items)[0] > 0
