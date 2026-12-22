import pandas as pd
import streamlit as st

from utils.charts import salary_ranges, show, with_without
from utils.data_loader import BAND_ORDER, fmt, salary_summary
from utils.filters import get_data, render_filters, too_few

MIN_SKILL_JOBS, MIN_BAND_JOBS, TOP_N = 40, 10, 12

jobs, skills = get_data()
st.title("Which skills come with higher pay?")
selected, _, _ = render_filters(jobs)

paid = selected.dropna(subset=["salary"])
tech = skills[~skills["soft"]].merge(paid[["job_id", "salary"]], on="job_id")
ranking = salary_summary(tech, "skill", MIN_SKILL_JOBS).sort_values(["median", "n"], ascending=False).reset_index(drop=True)
if ranking.empty:
    too_few(f"skills with at least {MIN_SKILL_JOBS} postings")
    st.stop()

top = ranking.head(TOP_N)
overall = paid["salary"].median()
best = top.loc[top["median"] == top["median"].iloc[0], "skill"].tolist()
leaders = " and ".join(best) if len(best) <= 2 else f"{best[0]}, {best[1]} and {len(best) - 2} more skills"
if len(best) > 2:
    leaders = leaders.replace("1 more skills", "1 more skill")
st.subheader(f"{leaders} postings advertise the highest median pay, {fmt(top['median'].iloc[0])}")
st.caption(f"Technical skills in at least {MIN_SKILL_JOBS} postings with a stated salary. Dot: median. Bar: middle 50%.")
show(salary_ranges(top, "skill", reference=overall), top)

# ── Is it the skill, or the experience? ──────────────────────────────────────
@st.cache_data
def compare(paid, tech, names):
    """Pay gap per skill, overall and within the same experience band."""
    result = {}
    for name in names:
        has = paid["job_id"].isin(tech.loc[tech["skill"] == name, "job_id"])
        rows = []
        for band in BAND_ORDER:
            in_band = paid["experience"] == band
            a, b = paid.loc[in_band & has, "salary"], paid.loc[in_band & ~has, "salary"]
            if len(a) >= MIN_BAND_JOBS and len(b) >= MIN_BAND_JOBS:
                rows.append({"experience": band, "with": a.median(), "without": b.median(),
                             "n_with": len(a), "n_without": len(b)})
        if rows:
            bands = pd.DataFrame(rows)
            bands["diff_pct"] = (bands["with"] / bands["without"] - 1) * 100
            raw = (paid.loc[has, "salary"].median() / paid.loc[~has, "salary"].median() - 1) * 100
            like = (bands["diff_pct"] * bands["n_with"]).sum() / bands["n_with"].sum()
            result[name] = (raw, like, bands)
    return result


st.divider()
comparisons = compare(paid, tech, ranking["skill"].tolist())
if not comparisons:
    st.subheader("Is it the skill, or the experience?")
    too_few("a like-for-like comparison")
    st.stop()

options = list(comparisons)
if st.session_state.get("pay_skill") not in options:
    st.session_state["pay_skill"] = max(options, key=lambda s: comparisons[s][0])
skill = st.selectbox("Is it the skill, or the experience? Pick a skill to check", options, key="pay_skill")
raw, like, bands = comparisons[skill]

if raw >= 5 and like < raw * 0.7:
    st.subheader(f"Much of the {skill} pay gap comes from experience, not the skill")
elif raw >= 5:
    st.subheader(f"{skill} postings pay more even at the same experience")
else:
    st.subheader(f"{skill} shows no clear pay advantage")
c1, c2 = st.columns(2)
c1.metric("Pay gap, all postings", f"{raw:+.0f}%")
c2.metric("Pay gap at the same experience", f"{like:+.0f}%")
st.caption(
    f"Only experience levels with at least {MIN_BAND_JOBS} postings on each side. "
    "Role and platform also affect pay, so this shows an association, not a guaranteed premium."
)
show(with_without(bands, skill), bands.round(1))
