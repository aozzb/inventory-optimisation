"""Shared data loading, calculations and chart styling for every page."""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

RESULTS = Path(__file__).parent / "results"
MARGIN, HOLDING_RATE, DAYS = 0.30, 0.25, 182
RULE, MODEL = "29 days of stock", "LightGBM forecast"
CATEGORY_NAMES = {"FOODS": "Food", "HOUSEHOLD": "Household", "HOBBIES": "Hobbies"}


@st.cache_data
def load(name: str) -> pd.DataFrame:
    frame = pd.read_parquet(RESULTS / f"{name}.parquet")
    floats = frame.select_dtypes("float32").columns
    return frame.astype({c: "float64" for c in floats})


def add_costs(frame: pd.DataFrame, margin: float = MARGIN, holding_rate: float = HOLDING_RATE) -> pd.DataFrame:
    """Turn summed units and sales into business metrics for the 26 weeks."""
    stock = frame["stock_at_price"] * (1 - margin)
    holding = stock * holding_rate * DAYS / 365
    return frame.assign(
        stock_value=stock,
        fill_rate=frame["sold_units"] / (frame["sold_units"] + frame["lost_units"]),
        holding_cost=holding,
        lost_margin=frame["lost_sales"] * margin,
        total_cost=holding + frame["lost_sales"] * margin,
    )


def planner_curves(lead_time: int, margin: float, holding_rate: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Results of every LightGBM service level and every days-of-stock rule."""
    totals = load("planner_totals")
    totals = totals[totals["lead_time"] == lead_time]
    values = ["stock_at_price", "lost_sales", "lost_units", "sold_units"]
    summed = add_costs(
        totals.groupby(["policy", "setting"], as_index=False)[values].sum(), margin, holding_rate
    ).sort_values("setting")
    return tuple(
        summed[summed["policy"] == p].reset_index(drop=True) for p in ("lightgbm", "days_of_stock")
    )


def choose_setting(curve: pd.DataFrame, goal: str, target: float | None = None) -> pd.Series | None:
    """The service level that meets the goal, or None when none of them does."""
    if goal == "budget":
        fits = curve[curve["stock_value"] <= target]
        return None if fits.empty else fits.loc[fits["fill_rate"].idxmax()]
    if goal == "fill_rate":
        fits = curve[curve["fill_rate"] >= target]
        return None if fits.empty else fits.loc[fits["stock_value"].idxmin()]
    return curve.loc[curve["total_cost"].idxmin()]


def at_same_stock(curve: pd.DataFrame, stock_value: float, metric: str) -> float | None:
    """`metric` for a policy holding `stock_value`, or None outside the tested range."""
    ordered = curve.sort_values("stock_value")
    if not ordered["stock_value"].min() <= stock_value <= ordered["stock_value"].max():
        return None
    return float(np.interp(stock_value, ordered["stock_value"], ordered[metric]))


def department_name(code: str) -> str:
    """FOODS_1 -> Food 1"""
    category, number = code.rsplit("_", 1)
    return f"{CATEGORY_NAMES[category]} {number}"


def money(value: float) -> str:
    return f"-${-value:,.0f}" if value < 0 else f"${value:,.0f}"


def colours() -> dict[str, str]:
    """Chart colours checked for colour-blind readers, for the current theme."""
    if st.context.theme.type == "dark":
        return {RULE: "#e76624", MODEL: "#338ced", "low": "#0e3d7e", "high": "#9dc8f7", "muted": "#9c9c9c"}
    return {RULE: "#f47230", MODEL: "#257de0", "low": "#cce3fd", "high": "#0e3d7e", "muted": "#666666"}


def policy_colour(title: str | None = None) -> alt.Color:
    c = colours()
    return alt.Color(
        "policy:N", title=title, sort=[RULE, MODEL],
        scale=alt.Scale(domain=[RULE, MODEL], range=[c[RULE], c[MODEL]]),
        legend=alt.Legend(orient="top", symbolType="square"),
    )


def store_bars(frame: pd.DataFrame, value: str, title: str) -> alt.Chart:
    """Grouped bars: one pair of policies per store."""
    return alt.Chart(frame).mark_bar(size=18, cornerRadiusEnd=4).encode(
        y=alt.Y("store:N", title=None, axis=alt.Axis(ticks=False, domain=False)),
        yOffset=alt.YOffset("policy:N", sort=[RULE, MODEL]),
        x=alt.X(f"{value}:Q", title=title, axis=alt.Axis(format="$,.0f", tickCount=4)),
        color=policy_colour(),
        tooltip=[
            alt.Tooltip("store:N", title="Store"), alt.Tooltip("policy:N", title="Policy"),
            alt.Tooltip(f"{value}:Q", title=title, format="$,.0f"),
        ],
    ).properties(height=alt.Step(23))


def weekly_lines(frame: pd.DataFrame, value: str, title: str) -> alt.LayerChart:
    """Two lines with a shared hover guide."""
    hover = alt.selection_point(on="pointerover", nearest=True, fields=["week"], empty=False)
    base = alt.Chart(frame).encode(
        x=alt.X("week:T", title=None, axis=alt.Axis(format="%b %Y", tickCount="month", grid=False)),
    )
    line = base.mark_line(strokeWidth=2, strokeCap="round", strokeJoin="round").encode(
        y=alt.Y(f"{value}:Q", title=title, axis=alt.Axis(format="$,.0f", tickCount=4)),
        color=policy_colour(),
    )
    points = base.mark_circle(size=70).encode(
        y=f"{value}:Q", color=policy_colour(),
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
    )
    guide = base.transform_pivot("policy", value=value, groupby=["week"]).mark_rule(
        color=colours()["muted"]
    ).encode(
        opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
        tooltip=[
            alt.Tooltip("week:T", title="Week of", format="%d %b %Y"),
            alt.Tooltip(f"{RULE}:Q", format="$,.0f"), alt.Tooltip(f"{MODEL}:Q", format="$,.0f"),
        ],
    ).add_params(hover)
    return alt.layer(line, guide, points).properties(height=240)
