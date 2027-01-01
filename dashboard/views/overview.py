import pandas as pd
import streamlit as st

from common import MODEL, RULE, add_costs, load, money, store_bars, weekly_lines

COMPARISONS = {
    "Same demand met": "same_fill_rate",
    "Same stock value": "same_stock",
    "Settings fixed before the test": "fixed_settings",
}
VALUES = ["stock_at_price", "lost_sales", "lost_units", "sold_units"]

st.title("Inventory overview")
st.write(
    "How a LightGBM forecast with safety stock compares with a simple rule that holds "
    "29 days of stock, over 26 weeks of data kept aside for the final test."
)

left, right = st.columns([2, 1])
choice = left.segmented_control(
    "Compare the two policies at", list(COMPARISONS), default="Same demand met", required=True
)
kind = right.selectbox("Product type", ["All", "Fast", "Slow", "Intermittent"])

weekly = load("weekly")
weekly = weekly[
    ((weekly["policy"] == "days_of_stock") & (weekly["comparison"] == "fixed_settings"))
    | ((weekly["policy"] == "lightgbm") & (weekly["comparison"] == COMPARISONS[choice]))
]
if kind != "All":
    weekly = weekly[weekly["product_type"] == kind.lower()]
weekly = weekly.assign(policy=weekly["policy"].map({"days_of_stock": RULE, "lightgbm": MODEL}))


def summarise(keys: list[str]) -> pd.DataFrame:
    """Add up units and sales over weeks, and average the stock over them."""
    summed = weekly.groupby(keys, as_index=False)[VALUES].sum()
    if "week" not in keys:
        summed["stock_at_price"] /= weekly["week"].nunique()
    return add_costs(summed)


total = summarise(["policy"]).set_index("policy")
rule, model = total.loc[RULE], total.loc[MODEL]


def change(metric: str) -> str:
    ratio = model[metric] / rule[metric] - 1
    return "Same as the rule" if abs(ratio) < 0.005 else f"{ratio:+.0%} vs the rule"


gap = model["fill_rate"] - rule["fill_rate"]
same = abs(gap) < 0.0005
cards = st.container(horizontal=True)  # wraps in narrow windows
same_stock = change("stock_value") == "Same as the rule"
cards.metric(
    "Average stock value", money(model["stock_value"]), change("stock_value"),
    "off" if same_stock else "inverse", delta_arrow="off" if same_stock else "auto", border=True,
)
cards.metric(
    "Demand met", f"{model['fill_rate']:.1%}",
    "Same as the rule" if same else f"{100 * gap:+.1f} points vs the rule",
    "off" if same else "normal", delta_arrow="off" if same else "auto", border=True,
)
cards.metric("Lost sales", money(model["lost_sales"]), change("lost_sales"), "inverse", border=True)
cards.metric("Total cost", money(model["total_cost"]), change("total_cost"), "inverse", border=True)
st.caption(
    f"Values are for the {MODEL}. Total cost is the cost of holding stock plus the margin "
    "lost on unmet demand."
)

by_store = summarise(["policy", "store"])
left, right = st.columns(2)
with left:
    st.subheader("Average stock by store")
    st.altair_chart(store_bars(by_store, "stock_value", "Average stock value"))
with right:
    st.subheader("Lost sales by store")
    st.altair_chart(store_bars(by_store, "lost_sales", "Lost sales over 26 weeks"))

by_week = summarise(["policy", "week"])
left, right = st.columns(2)
with left:
    st.subheader("Stock by week")
    st.altair_chart(weekly_lines(by_week, "stock_value", "Average stock value"))
with right:
    st.subheader("Lost sales by week")
    st.altair_chart(weekly_lines(by_week, "lost_sales", "Lost sales"))

with st.expander("Show the numbers"):
    table = by_store[["store", "policy", "stock_value", "fill_rate", "lost_sales", "total_cost"]]
    st.dataframe(
        table.sort_values(["store", "policy"]), hide_index=True,
        column_config={
            "store": "Store", "policy": "Policy",
            "stock_value": st.column_config.NumberColumn("Average stock value", format="$%,.0f"),
            "fill_rate": st.column_config.NumberColumn("Demand met", format="percent"),
            "lost_sales": st.column_config.NumberColumn("Lost sales", format="$%,.0f"),
            "total_cost": st.column_config.NumberColumn("Total cost", format="$%,.0f"),
        },
    )
