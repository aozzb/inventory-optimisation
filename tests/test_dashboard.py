"""The dashboard must run on its committed files and agree with the published results."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from common import add_costs, at_same_stock, choose_setting, load, planner_curves

ROOT = Path(__file__).resolve().parents[1]
VIEWS = ROOT / "dashboard" / "views"


def open_page(name: str) -> AppTest:
    page = AppTest.from_file(str(VIEWS / f"{name}.py"), default_timeout=30).run()
    assert not page.exception
    return page


@pytest.fixture(scope="module")
def published():
    frame = pd.read_csv(ROOT / "reports" / "final_test_policies.csv")
    return frame[frame["product_type"] == "all"].set_index(["comparison", "policy"])


def test_weekly_file_matches_final_test(published):
    weekly = load("weekly")
    totals = weekly.groupby(["comparison", "policy"])[
        ["stock_at_price", "lost_sales", "lost_units", "sold_units"]
    ].sum()
    totals["stock_at_price"] /= 26
    ours = add_costs(totals)
    for key, row in published.iterrows():
        assert ours.loc[key, "stock_value"] == pytest.approx(row["avg_stock_value"], rel=1e-5)
        assert ours.loc[key, "total_cost"] == pytest.approx(row["total_cost"], rel=1e-5)
        assert ours.loc[key, "fill_rate"] == pytest.approx(row["fill_rate"], abs=6e-5)  # 4 decimals


def test_planner_matches_final_test_at_the_fixed_settings(published):
    curve, rules = planner_curves(7, 0.30, 0.25)
    for frame, setting, policy in ((curve, 0.985, "lightgbm"), (rules, 29, "days_of_stock")):
        ours, theirs = frame[frame["setting"] == setting].iloc[0], published.loc[("fixed_settings", policy)]
        assert ours["stock_value"] == pytest.approx(theirs["avg_stock_value"], rel=1e-5)
        assert ours["total_cost"] == pytest.approx(theirs["total_cost"], rel=1e-5)


def test_choose_setting():
    curve = pd.DataFrame({
        "setting": [0.8, 0.9, 0.99], "stock_value": [10, 20, 40],
        "fill_rate": [0.90, 0.95, 0.99], "total_cost": [9, 5, 7],
    })
    assert choose_setting(curve, "cost")["setting"] == 0.9
    assert choose_setting(curve, "budget", 39)["setting"] == 0.9
    assert choose_setting(curve, "fill_rate", 0.96)["setting"] == 0.99
    assert choose_setting(curve, "budget", 5) is None
    assert choose_setting(curve, "fill_rate", 0.999) is None
    assert at_same_stock(curve, 15, "total_cost") == 7
    assert at_same_stock(curve, 50, "total_cost") is None


def test_overview_shows_the_published_result():
    page = open_page("overview")
    assert [m.value for m in page.metric] == ["$84,591", "99.2%", "$11,684", "$14,050"]
    assert [m.delta for m in page.metric][:2] == ["-23% vs the rule", "Same as the rule"]
    page.segmented_control[0].set_value("Same stock value").run()
    assert [m.delta for m in page.metric][::2] == ["Same as the rule", "-55% vs the rule"]
    page.selectbox[0].set_value("Intermittent").run()
    assert not page.exception


@pytest.mark.parametrize("store", ["CA_1", "CA_2", "CA_3", "CA_4"])
def test_diagnosis_filters(store):
    page = open_page("diagnosis")
    page.selectbox[0].set_value(store)
    for category in ("Food", "Household", "Hobbies"):
        page.selectbox[1].set_value(category).run()
        assert not page.exception


@pytest.mark.parametrize("lead_time", [3, 5, 7, 10, 14])
def test_planner_goals(lead_time):
    page = open_page("planner")
    page.select_slider[0].set_value(lead_time).run()
    assert not page.exception
    for goal in ("Stock budget", "Share of demand met"):
        page.selectbox[0].set_value(goal).run()
        for end in ("min", "max"):
            page.slider[0].set_value(getattr(page.slider[0], end)).run()
            assert not page.exception
