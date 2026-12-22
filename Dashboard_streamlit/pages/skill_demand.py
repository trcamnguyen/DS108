import streamlit as st

from utils.charts import role_skill_heatmap, show, skill_demand
from utils.filters import get_data, render_filters

TOP_N, TOP_ROLES, TOP_COLUMNS = 15, 8, 14
MIN_POSTINGS = 20  # below this, percentages are too unstable for a conclusion

jobs, skills = get_data()
st.title("Which skills do employers ask for?")
selected, all_roles, role = render_filters(jobs)

kind = st.segmented_control("Skill type", ["Technical", "Soft skills"], default="Technical", key="kind") or "Technical"
pool = skills[skills["soft"] == (kind == "Soft skills")]

demand = (
    pool[pool["job_id"].isin(selected["job_id"])]
    .groupby("skill")["required"].agg(postings="size", required="sum")
    .sort_values("postings", ascending=False).head(TOP_N).reset_index()
)
if demand.empty:
    st.warning("No skills found for these filters.")
    st.stop()
total = len(selected)
demand["pct"] = demand["postings"] / total * 100
demand["required_pct"] = demand["required"] / total * 100
demand["preferred_pct"] = demand["pct"] - demand["required_pct"]
demand["optional_share"] = 1 - demand["required"] / demand["postings"]

names = demand["skill"].head(3).tolist()
subject = f"{role} postings" if role else "IT postings"
st.subheader(f"{', '.join(names[:-1])} and {names[-1]} lead in {subject}" if len(names) > 1 else f"{names[0]} leads in {subject}")
stable = demand[demand["postings"] >= MIN_POSTINGS]
flex = stable.sort_values("optional_share", ascending=False).iloc[0] if not stable.empty else None
if flex is None:
    st.markdown("**Small sample:** treat these shares as examples, not as market benchmarks.")
elif flex["optional_share"] >= 0.25:
    st.markdown(
        f"**{flex['skill']} is the most flexible requirement:** it is only a nice-to-have in "
        f"{flex['optional_share']:.0%} of the postings that mention it. "
        "Employers who need more candidates could stop listing it as a must-have."
    )
else:
    st.markdown("**Few optional skills:** employers treat almost all of these skills as required.")
show(
    skill_demand(demand),
    demand[["skill", "postings", "pct", "required_pct", "preferred_pct"]].round(1),
)

# ── Role profiles ────────────────────────────────────────────────────────────
roles = all_roles["role"].value_counts().head(TOP_ROLES).index.tolist()
if role and role not in roles:
    roles = [role] + roles[:-1]
elif role:
    roles = [role] + [r for r in roles if r != role]
in_roles = all_roles.loc[all_roles["role"].isin(roles), ["job_id", "role"]]
merged = pool.merge(in_roles, on="job_id")
if len(roles) >= 2 and not merged.empty:
    share = merged.groupby(["role", "skill"]).size().unstack(fill_value=0)
    share = share.div(in_roles["role"].value_counts(), axis=0).fillna(0) * 100
    # Take each role's top skills in turn, so every role is represented
    ranked = {r: share.loc[r].sort_values(ascending=False).index for r in roles if r in share.index}
    columns = list(dict.fromkeys(names[i] for i in range(5) for names in ranked.values()))[:TOP_COLUMNS]
    # Group each skill under the role that asks for it most
    order = share.loc[:, columns].reindex(roles).fillna(0)
    order = order[sorted(columns, key=lambda s: (roles.index(order[s].idxmax()), -order[s].max()))]
    st.subheader("Each role has its own core skill set" if kind == "Technical" else "Soft skill needs by role")
    st.caption("Share of each role's postings that mention the skill. Values under 10% are left blank.")
    order = order.T.rename_axis("skill")
    show(role_skill_heatmap(order), order.round(0).reset_index())
