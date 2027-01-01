from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from invopt import config
from invopt.baseline import evaluate, seasonal_naive, weekly_origins
from invopt.metrics import bias, mase, seasonal_scale, wape


def test_periods_are_adjacent_whole_weeks():
    assert config.VALID_START == config.TRAIN_END + timedelta(1)
    assert config.TEST_START == config.VALID_END + timedelta(1)
    for start, end in ((config.VALID_START, config.VALID_END), (config.TEST_START, config.TEST_END)):
        assert (end - start).days + 1 == 26 * 7
        assert start.weekday() == 0


def test_metrics_match_hand_calculation():
    actual, forecast = np.array([2.0, 0.0, 8.0, np.nan]), np.array([4.0, 1.0, 5.0, 99.0])
    assert wape(actual, forecast) == pytest.approx(6 / 10)
    assert bias(actual, forecast) == pytest.approx(0.0)
    assert bias(np.array([10.0]), np.array([12.0])) == pytest.approx(0.2)


def test_mase_is_scaled_per_series():
    train = np.array([[0.0, 0.0], [1.0, 10.0], [2.0, 20.0]])
    scale = seasonal_scale(train, season=1)
    assert scale.tolist() == [1.0, 10.0]
    assert mase(np.zeros((2, 2)), np.full((2, 2), 5.0), scale).tolist() == [5.0, 0.5]


def test_seasonal_naive_repeats_last_week():
    history = np.arange(20.0).reshape(-1, 1)
    assert seasonal_naive(history, 14).ravel().tolist() == list(range(13, 20)) * 2
    assert len(seasonal_naive(history, 10)) == 10


def test_origins_stay_inside_validation():
    dates = pd.date_range("2015-01-01", config.VALID_END)
    origins = weekly_origins(dates)
    assert len(origins) == 25
    assert dates[origins[0]].date() == config.VALID_START
    assert dates[origins[-1] + config.HORIZON_DAYS - 1].date() == config.VALID_END


def test_perfectly_weekly_demand_scores_zero_error():
    dates = pd.date_range("2014-01-06", config.VALID_END)
    units = pd.DataFrame({i: (dates.dayofweek + i + 1.0) for i in range(3)}, index=dates)
    noisy = units.copy()
    noisy.iloc[:100] += np.random.default_rng(0).integers(0, 5, (100, 3))  # non-zero scale
    result = evaluate(noisy, noisy > 0, np.array(["fast", "slow", "intermittent"]))
    assert (result[["daily_wape", "daily_mase", "total_14d_wape"]] == 0).all().all()
