import altair as alt
import pandas as pd
import streamlit as st

from common import (
    CATEGORY_NAMES, MODEL, at_same_stock, choose_setting, colours, load, money, planner_curves,
)

ANY_RULE = "Days of stock"
GOALS = {"Lowest total cost": "cost", "Stock budget": "budget", "Share of demand met": "fill_rate"}
CURRENT_LEAD_TIME, CURRENT_LEVEL = 7, 0.985

st.title("Scenario planner")
st.write(
    "Change the goal or the assumptions to see how much stock to hold. "
    "The current plan is a 98.5% service level with a 7-day lead time."
)

left, middle, right = st.columns(3)
goal = left.selectbox("Plan for", list(GOALS))
target = None
if GOALS[goal] == "budget":
    target = left.slider("Average stock budget", 30_000, 200_000, 90_000, 5_000, format="$%d")
elif GOALS[goal] == "fill_rate":
    target = left.slider("Demand to meet", 90.0, 99.8, 99.0, 0.1, format="%.1f%%") / 100
lead_time = middle.select_slider("Supplier lead time (days)", [3, 5, 7, 10, 14], CURRENT_LEAD_TIME)
holding_rate = right.slider("Yearly holding cost (% of stock value)", 15, 35, 25, 5, format="%d%%") / 100
margin = right.slider("Gross margin", 20, 45, 30, 5, format="%d%%") / 100

curve, rules = planner_curves(lead_time, margin, holding_rate)
plan = choose_setting(curve, GOALS[goal], target)
if plan is None:
    if GOALS[goal] == "budget":
        st.warning(f"The smallest plan tested needs {money(curve['stock_value'].min())} of stock. Raise the budget.")
    else:
        st.warning(f"The largest plan tested meets {curve['fill_rate'].max():.1%} of demand. Lower the target.")
    st.stop()

current_curve, _ = planner_curves(CURRENT_LEAD_TIME, margin, holding_rate)
current = current_curve.loc[(current_curve["setting"] - CURRENT_LEVEL).abs().idxmin()]


def change(metric: str) -> str:
    return f"{money(plan[metric] - current[metric])} vs current"


cards = st.container(horizontal=True)  # wraps in narrow windows
cards.metric(
    "Service level", f"{plan['setting']:.1%}",
    f"{100 * (plan['setting'] - current['setting']):+.1f} points vs current", "off", border=True,
    help="The chance that stock lasts until the next delivery. It is the same for every product.",
)
cards.metric("Average stock value", money(plan["stock_value"]), change("stock_value"), "inverse", border=True)
cards.metric(
    "Demand met", f"{plan['fill_rate']:.1%}",
    f"{100 * (plan['fill_rate'] - current['fill_rate']):+.1f} points vs current", border=True,
)
cards.metric("Total cost", money(plan["total_cost"]), change("total_cost"), "inverse", border=True)

rule_cost = at_same_stock(rules, plan["stock_value"], "total_cost")
if rule_cost is not None:
    st.write(
        f"A days-of-stock rule holding the same stock would cost **{money(rule_cost)}**.".replace("$", "\\$")
    )

st.subheader("Stock needed for each level of demand met")
c = colours()
both = pd.concat([curve.assign(policy=MODEL), rules.assign(policy=ANY_RULE)])
both = both[(both["fill_rate"] >= 0.85) & (both["stock_value"] <= 1.1 * curve["stock_value"].max())]
colour = alt.Color(
    "policy:N", title=None, legend=alt.Legend(orient="top"),
    scale=alt.Scale(domain=[ANY_RULE, MODEL], range=[c["29 days of stock"], c[MODEL]]),
)
x = alt.X("stock_value:Q", title="Average stock value", axis=alt.Axis(format="$,.0f", tickCount=6, grid=False))
y = alt.Y("fill_rate:Q", title="Demand met", axis=alt.Axis(format=".0%", tickCount=5),
          scale=alt.Scale(domain=[0.85, 1.0]))
tooltip = [
    alt.Tooltip("policy:N", title="Policy"),
    alt.Tooltip("stock_value:Q", title="Average stock value", format="$,.0f"),
    alt.Tooltip("fill_rate:Q", title="Demand met", format=".1%"),
    alt.Tooltip("total_cost:Q", title="Total cost", format="$,.0f"),
]
base = alt.Chart(both).encode(x=x, y=y, color=colour, tooltip=tooltip)
chosen = alt.Chart(pd.DataFrame([plan]).assign(policy=MODEL, label="Recommended"))
layers = [
    base.mark_line(strokeWidth=2),
    base.mark_circle(size=200, opacity=0),
    chosen.mark_circle(size=140, color=c[MODEL], opacity=1).encode(x=x, y=y, tooltip=tooltip),
    chosen.mark_text(dy=18, align="left", dx=6, fontSize=13, color=c["muted"]).encode(x=x, y=y, text="label:N"),
]
st.altair_chart(alt.layer(*layers).properties(height=320))

st.subheader("Updated order levels")
st.write(
    "On ordering day, order enough to bring stock on hand plus stock on order up to this level. "
    "Shown for the week of 9 May 2016, the last week with a full forecast."
)
levels = load("planner_levels")
new = levels[levels["lead_time"] == lead_time]
now = levels[levels["lead_time"] == CURRENT_LEAD_TIME]
table = new[["item_id", "store", "category", "product_type", "forecast"]].assign(
    category=new["category"].map(CATEGORY_NAMES),
    current=now[f"level_{CURRENT_LEVEL}"].astype(int).to_numpy(),
    updated=new[f"level_{plan['setting']}"].astype(int).to_numpy(),
)
table["change"] = table["updated"] - table["current"]
left, right = st.columns(2)
store = left.selectbox("Store", ["All", *sorted(table["store"].unique())])
category = right.selectbox("Category", ["All", *CATEGORY_NAMES.values()])
if store != "All":
    table = table[table["store"] == store]
if category != "All":
    table = table[table["category"] == category]
st.caption(f"{(table['change'] != 0).sum():,} of {len(table):,} order levels change from the current plan.")
st.dataframe(
    table.sort_values("change", key=abs, ascending=False), hide_index=True, height=380,
    column_config={
        "item_id": "Product", "store": "Store", "category": "Category", "product_type": "Type",
        "forecast": st.column_config.NumberColumn(f"Forecast, next {lead_time + 7} days", format="%.1f"),
        "current": "Current level", "updated": "Updated level",
        "change": st.column_config.NumberColumn("Change", format="%+d"),
    },
)
st.download_button(
    "Download order levels", table.to_csv(index=False), "order_levels.csv", "text/csv",
    icon=":material/download:",
)

with st.expander("What these results assume"):
    st.markdown(
        "- Results replay 23 Nov 2015 to 22 May 2016, so they describe that period rather than predict a new one.\n"
        "- Only the 7-day lead time at a 98.5% service level was fixed before the final test. "
        "Everything else here is a what-if.\n"
        "- The forecast covers 14 days. For lead times of 10 and 14 days, its daily average is carried on "
        "for the days beyond that.\n"
        "- Every product has the same margin, and spoilage is not counted."
    )
