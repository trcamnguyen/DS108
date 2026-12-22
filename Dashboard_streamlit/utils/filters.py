import streamlit as st

from utils.data_loader import LEVEL_ORDER, load_data

ALL_PLATFORMS, ALL_ROLES, ALL_LEVELS = "Both platforms", "All roles", "All levels"
FILTER_KEYS = ["f_platform", "f_role", "f_level"]


def get_data():
    jobs, skills = load_data()
    if jobs is None:
        st.error("Data not found. Expected jobs_cleaned.parquet and skills.parquet in data/processed/.")
        st.stop()
    return jobs, skills


def render_filters(jobs):
    """One filter row. Returns (jobs matching all filters, jobs ignoring role, selected role)."""
    role_counts = jobs["role"].value_counts()
    c1, c2, c3 = st.columns(3)
    platform = c1.selectbox("Platform", [ALL_PLATFORMS, "TopCV", "ITViec"], key="f_platform")
    role = c2.selectbox(
        "Role", [ALL_ROLES] + role_counts.index.tolist(), key="f_role",
        format_func=lambda r: r if r == ALL_ROLES else f"{r} ({role_counts[r]})",
    )
    level = c3.selectbox("Level", [ALL_LEVELS] + LEVEL_ORDER, key="f_level")

    all_roles = jobs
    if platform != ALL_PLATFORMS:
        all_roles = all_roles[all_roles["platform"] == platform]
    if level != ALL_LEVELS:
        all_roles = all_roles[all_roles["level"] == level]
    role = None if role == ALL_ROLES else role
    selected = all_roles[all_roles["role"] == role] if role else all_roles

    if selected.empty:
        st.warning("No postings match these filters. Try a different role or level.")
        st.stop()
    st.caption(
        f"Showing {len(selected):,} postings, {selected['salary'].notna().sum():,} with a stated salary. "
        "Salaries are advertised pay in million VND per month."
    )
    return selected, all_roles, role


def too_few(what: str):
    st.info(f"Not enough postings with a stated salary to show {what}. Widen the filters to see it.")
