import altair as alt
import streamlit as st

from common import CATEGORY_NAMES, MODEL, colours, department_name, load, money

CAUSES = {
    "One bad week": "At least 60% of the lost units fell in a single week.",
    "Forecast too low": "The forecast was at least 15% below actual demand over the 26 weeks.",
    "Uneven demand": "Neither of these: demand ran over the safety stock in several weeks.",
}

st.title("Where sales are lost, and why")
st.write(f"Results for the {MODEL} when it meets the same share of demand as the 29-day rule.")

data = load("diagnosis")
data = data.assign(category=data["category"].map(CATEGORY_NAMES))
left, right = st.columns(2)
store = left.selectbox("Store", ["All", *sorted(data["store"].unique())])
category = right.selectbox("Category", ["All", *CATEGORY_NAMES.values()])
if store != "All":
    data = data[data["store"] == store]
if category != "All":
    data = data[data["category"] == category]

losing = data[data["lost_units"] > 0]
top = losing.nlargest(20, "lost_sales")
cards = st.container(horizontal=True)  # wraps in narrow windows
cards.metric("Lost sales", money(data["lost_sales"].sum()), border=True)
cards.metric(
    "Product-stores that lost sales", f"{len(losing):,} of {len(data):,}", border=True
)
cards.metric(
    "Lost by the 20 worst",
    f"{top['lost_sales'].sum() / max(data['lost_sales'].sum(), 1e-9):.0%}", border=True,
    help="Share of all lost sales that comes from the 20 worst product-store pairs.",
)

c = colours()
left, right = st.columns([3, 2])
with left:
    st.subheader("Share of sales lost")
    grid = data.groupby(["store", "department"], as_index=False)[["lost_sales", "sales"]].sum()
    grid["share"] = grid["lost_sales"] / (grid["lost_sales"] + grid["sales"])
    grid["department"] = grid["department"].map(department_name)
    base = alt.Chart(grid).encode(
        y=alt.Y("store:N", title=None, axis=alt.Axis(ticks=False, domain=False)),
        tooltip=[
            alt.Tooltip("store:N", title="Store"), alt.Tooltip("department:N", title="Department"),
            alt.Tooltip("share:Q", title="Share of sales lost", format=".2%"),
            alt.Tooltip("lost_sales:Q", title="Lost sales", format="$,.0f"),
        ],
    )
    st.altair_chart(
        base.mark_rect(cornerRadius=4).encode(
            x=alt.X("department:N", title=None, scale=alt.Scale(padding=0.03),
                    axis=alt.Axis(labelAngle=0, ticks=False, domain=False, labelOverlap=False,
                                  labelExpr="split(datum.label, ' ')")),
            color=alt.Color(
                "share:Q", title="Share lost", scale=alt.Scale(range=[c["low"], c["high"]], domainMin=0),
                legend=alt.Legend(format=".0%", orient="top", tickCount=2, gradientLength=180),
            ),
        ).properties(height=alt.Step(44))
    )
with right:
    st.subheader("Likely cause")
    causes = losing.groupby("cause", as_index=False).agg(
        lost_sales=("lost_sales", "sum"), pairs=("item_id", "size")
    )
    bars = alt.Chart(causes).encode(
        y=alt.Y("cause:N", title=None, sort="-x", axis=alt.Axis(ticks=False, domain=False, labelLimit=160)),
        x=alt.X("lost_sales:Q", title="Lost sales", axis=alt.Axis(format="$,.0f", tickCount=4)),
        tooltip=[
            alt.Tooltip("cause:N", title="Likely cause"),
            alt.Tooltip("lost_sales:Q", title="Lost sales", format="$,.0f"),
            alt.Tooltip("pairs:Q", title="Product-stores"),
        ],
    )
    st.altair_chart(bars.mark_bar(size=22, cornerRadiusEnd=4, color=c[MODEL]).properties(height=alt.Step(44)))
    for name, meaning in CAUSES.items():
        st.caption(f"**{name}:** {meaning}")

st.subheader("The 20 worst product-store pairs")
st.dataframe(
    top.assign(forecast_ratio=100 * top["forecast_ratio"])[["item_id", "store", "product_type", "lost_sales", "lost_units", "stockout_days",
         "forecast_ratio", "cause"]],
    hide_index=True,
    column_config={
        "item_id": "Product", "store": "Store", "product_type": "Type",
        "lost_sales": st.column_config.NumberColumn("Lost sales", format="$%,.0f"),
        "lost_units": st.column_config.NumberColumn("Lost units", format="%,.0f"),
        "stockout_days": st.column_config.NumberColumn("Days out of stock"),
        "forecast_ratio": st.column_config.NumberColumn(
            "Forecast / demand", format="%.0f%%", help="Below 100% means the forecast was too low."
        ),
        "cause": "Likely cause",
    },
)

detail = load("detail")
pairs = detail[["item_id", "store"]].drop_duplicates().merge(
    data.nlargest(len(data), "lost_sales")[["item_id", "store", "lost_sales"]], on=["item_id", "store"]
).sort_values("lost_sales", ascending=False)
st.subheader("Look closer at one pair")
if pairs.empty:
    st.info("Weekly detail is kept for the 40 worst pairs only, and none match these filters.")
else:
    labels = (pairs["item_id"] + " in " + pairs["store"]).tolist()
    picked = pairs.iloc[labels.index(st.selectbox("Product and store", labels))]
    weeks = detail[(detail["item_id"] == picked["item_id"]) & (detail["store"] == picked["store"])]
    x = alt.X("week:T", title=None, axis=alt.Axis(format="%b %Y", tickCount="month", grid=False))
    tooltip = [
        alt.Tooltip("week:T", title="Week of", format="%d %b %Y"),
        alt.Tooltip("demand:Q", title="Demand", format=",.0f"),
        alt.Tooltip("forecast:Q", title="Forecast", format=",.0f"),
        alt.Tooltip("lost:Q", title="Lost units", format=",.0f"),
        alt.Tooltip("stock_end:Q", title="Stock at week end", format=",.0f"),
    ]
    long = weeks.melt(["week", "lost", "stock_end"], ["demand", "forecast"], "line", "units")
    long["line"] = long["line"].str.capitalize()
    lines = alt.Chart(long).mark_line(strokeWidth=2, strokeCap="round", strokeJoin="round").encode(
        x=x, y=alt.Y("units:Q", title="Units a week", axis=alt.Axis(format=",.0f", tickCount=4)),
        color=alt.Color(
            "line:N", title=None, legend=alt.Legend(orient="top"),
            scale=alt.Scale(domain=["Demand", "Forecast"], range=[c["muted"], c[MODEL]]),
        ),
    )
    hit = alt.Chart(weeks).mark_rule(strokeWidth=22, opacity=0).encode(x=x, tooltip=tooltip)
    st.altair_chart(alt.layer(lines, hit).properties(height=220))
    st.altair_chart(
        alt.Chart(weeks).mark_bar(size=14, cornerRadiusEnd=4, color=c[MODEL]).encode(
            x=x, y=alt.Y("lost:Q", title="Lost units", axis=alt.Axis(format=",.0f", tickCount=3)),
            tooltip=tooltip,
        ).properties(height=130)
    )
    st.caption("Each forecast was made a week earlier, when the order for that week was placed.")
