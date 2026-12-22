import streamlit as st

from utils.filters import FILTER_KEYS

st.set_page_config(page_title="Vietnam IT Job Market", page_icon="📊", layout="wide")

# Keep filter choices when the user switches page
for key in FILTER_KEYS:
    if key in st.session_state:
        st.session_state[key] = st.session_state[key]

page = st.navigation([
    st.Page("pages/overview.py", title="Market overview", icon=":material/insights:", default=True),
    st.Page("pages/skill_demand.py", title="Skill demand", icon=":material/checklist:"),
    st.Page("pages/skills_pay.py", title="Skills and pay", icon=":material/payments:"),
    st.Page("pages/salary_estimator.py", title="Salary estimator", icon=":material/calculate:"),
])
page.run()
