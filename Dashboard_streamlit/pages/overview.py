import streamlit as st

from utils.charts import salary_ranges, show
from utils.data_loader import fmt, salary_summary
from utils.filters import get_data, render_filters, too_few

MIN_JOBS = 15

jobs, _ = get_data()
st.title("Vietnam IT job market")
selected, all_roles, role = render_filters(jobs)
paid = selected["salary"].dropna()
hidden = selected["salary"].isna().mean()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Job postings", f"{len(selected):,}")
c2.metric("Median salary", fmt(paid.median()) if len(paid) else "n/a")
c3.metric("Middle 50% of salaries", f"{fmt(paid.quantile(.25))[:-1]}–{fmt(paid.quantile(.75))}" if len(paid) else "n/a")
c4.metric("Postings that hide salary", f"{hidden:.0%}")

# ── Key findings, recomputed for the current filters ─────────────────────────
by_exp = salary_summary(selected, "experience", MIN_JOBS)
mid = salary_summary(selected[selected["level"] == "Mid-level"], "platform", MIN_JOBS).set_index("platform")["median"]

findings = []
steps = by_exp[by_exp["experience"] != "None required"]
if len(steps) >= 2 and steps["median"].iloc[-1] > steps["median"].iloc[0]:
    lo, hi = steps.iloc[0], steps.iloc[-1]
    findings.append((
        f"Pay grows {hi['median'] / lo['median']:.1f}× with experience",
        f"Median pay goes from {fmt(lo['median'])} ({str(lo['experience']).lower()}) to {fmt(hi['median'])} ({str(hi['experience']).lower()}).",
        "Set budgets by years of experience first, then adjust for role.",
    ))
if {"TopCV", "ITViec"} <= set(mid.index) and mid["ITViec"] > mid["TopCV"]:
    findings.append((
        f"ITViec postings pay {mid['ITViec'] / mid['TopCV'] - 1:.0%} more",
        f"For mid-level roles the median is {fmt(mid['ITViec'])} on ITViec and {fmt(mid['TopCV'])} on TopCV.",
        "Benchmark against the platform you hire on, not the market average.",
    ))
if hidden >= 0.3 and len(selected) >= 30:
    findings.append((
        f"{hidden:.0%} of postings hide the salary",
        f"Only {len(paid):,} of {len(selected):,} postings state a figure.",
        "Stating a range sets a posting apart. Treat these benchmarks as a partial view.",
    ))

if findings:
    st.subheader("Key findings")
    for col, (headline, evidence, action) in zip(st.columns(len(findings)), findings):
        with col.container(border=True):
            st.markdown(f"**{headline}**")
            st.write(evidence)
            st.markdown(f"**For employers:** {action}")

# ── Charts ───────────────────────────────────────────────────────────────────
if len(by_exp) >= 2:
    rising = by_exp["median"].is_monotonic_increasing
    st.subheader("Pay rises at every step of experience" if rising else "Pay by years of experience")
    st.caption("Dot: median. Bar: middle 50% of postings. Number of postings in brackets.")
    show(salary_ranges(by_exp, "experience"), by_exp)
else:
    st.subheader("Pay by years of experience")
    too_few("pay by experience")

by_role = salary_summary(all_roles, "role", MIN_JOBS).sort_values("n", ascending=False)
keep = by_role.head(12)
if role and role not in set(keep["role"]):
    keep = by_role[by_role["role"].isin(set(keep["role"]) | {role})]
keep = keep.sort_values("median", ascending=False).reset_index(drop=True)
if len(keep) >= 2:
    if role and role in set(keep["role"]):
        rank = keep.index[keep["role"] == role][0] + 1
        st.subheader(f"{role} ranks {rank} of {len(keep)} roles by median pay")
    else:
        top, bottom = keep.iloc[0], keep.iloc[-1]
        st.subheader(f"{top['role']} pays the most among common roles, {bottom['role']} the least")
    st.caption("The most advertised roles with a stated salary. Dot: median. Bar: middle 50% of postings.")
    show(salary_ranges(keep, "role", highlight=role if role in set(keep["role"]) else None), keep)
else:
    st.subheader("Pay by role")
    too_few("pay by role")
