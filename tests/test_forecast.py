import copy

import numpy as np
import pandas as pd
import pytest

from invopt import config
from invopt.features import Panel, build_features, origins_between
from invopt.safety_stock import SafetyStock

DATES = pd.date_range("2013-01-07", periods=600)
COLUMNS = pd.MultiIndex.from_tuples(
    [("fast", "FOODS_1_001", "CA_1"), ("slow", "HOBBIES_1_002", "CA_2")],
    names=["product_type", "item_id", "store_id"],
)


def make_panel(units: np.ndarray, launch: int = 0) -> Panel:
    frame = pd.DataFrame(units, DATES, COLUMNS)
    on_sale = pd.DataFrame(np.arange(600)[:, None].repeat(2, 1) >= launch, DATES, COLUMNS)
    calendar = pd.DataFrame({"snap": False, "event_name_1": None}, DATES)
    calendar.loc[DATES[510], "event_name_1"] = "Christmas"
    return Panel(frame, on_sale, frame * 0 + 2.0, calendar, np.array(["fast", "slow"]))


@pytest.fixture
def units():
    return np.random.default_rng(1).poisson(3, (600, 2)).astype(float)


def test_features_ignore_sales_from_the_origin_onwards(units):
    changed = units.copy()
    changed[500:] = 999
    before = build_features(make_panel(units), [500])
    pd.testing.assert_frame_equal(before, build_features(make_panel(changed), [500]))
    changed[499] = 999  # the last known day must matter
    assert not before.equals(build_features(make_panel(changed), [500]))


def test_feature_values_match_hand_calculation(units):
    x = build_features(make_panel(units), [500])
    row = x.iloc[9 * 2 + 1]  # day 10 ahead (row 509), second series
    assert row["days_ahead"] == 10
    assert row["weekday"] == DATES[509].dayofweek
    assert row["mean_28"] == pytest.approx(units[472:500, 1].mean(), rel=1e-5)
    # Latest known same weekdays: 14, 21, 28 and 35 days before row 509.
    assert row["weekday_mean_4"] == pytest.approx(units[[495, 488, 481, 474], 1].mean(), rel=1e-5)
    assert row["last_year_7"] == pytest.approx(units[142:149, 1].mean(), rel=1e-5)
    events = x["event"].to_numpy().reshape(14, 2)[:, 0]
    assert events.tolist() == [0] * 10 + [1] + [0] * 3


def test_days_before_launch_are_missing_not_zero(units):
    units[:490] = 0
    x = build_features(make_panel(units, launch=490), [500])
    assert x["mean_28"].iloc[0] == pytest.approx(units[490:500, 0].mean(), rel=1e-5)


def test_origins_end_inside_the_period():
    panel = make_panel(np.ones((600, 2)))
    origins = origins_between(panel, DATES[100], DATES[127])
    assert origins == [100, 107, 114]  # 114 + 14 days ends on row 127


def test_safety_stock_covers_the_requested_share():
    rng = np.random.default_rng(0)
    mean = np.tile(rng.uniform(1, 40, 400), (200, 1))
    types = np.repeat(["fast", "slow"], 200)
    stock = SafetyStock.fit(rng.poisson(mean[:25]).astype(float), mean[:25], types)
    fresh = rng.poisson(mean)
    for level in (0.8, 0.95, 0.99):
        assert np.mean(fresh <= stock.target(mean, level)) == pytest.approx(level, abs=0.02)


def test_calibration_sits_between_training_and_validation():
    assert (config.TRAIN_END - config.CALIB_START).days + 1 == 26 * 7
