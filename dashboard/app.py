"""Inventory optimisation dashboard. Run: uv run streamlit run dashboard/app.py"""

import streamlit as st

st.set_page_config(page_title="Inventory optimisation", page_icon=":material/inventory_2:", layout="wide")

page = st.navigation([
    st.Page("views/overview.py", title="Overview", icon=":material/monitoring:", default=True),
    st.Page("views/diagnosis.py", title="Diagnosis", icon=":material/troubleshoot:"),
    st.Page("views/planner.py", title="Scenario planner", icon=":material/tune:"),
])
st.sidebar.caption(
    "300 Walmart products in 4 California stores, 23 Nov 2015 to 22 May 2016. "
    "Sales are real. Stock, costs and lead times are simulated."
)
page.run()
