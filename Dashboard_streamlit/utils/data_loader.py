import os

import pandas as pd
import streamlit as st

from utils.skill_names import SYNONYMS, pretty

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_DATA_DIR = os.path.join(_PROJECT_DIR, "data", "processed")
JOBS_PATH = os.path.join(_DATA_DIR, "jobs_cleaned.parquet")
SKILLS_PATH = os.path.join(_DATA_DIR, "skills.parquet")

LEVEL_ORDER = ["Intern", "Fresher", "Junior", "Mid-level", "Senior", "Lead", "Manager"]

# experience_years: 0 = posting says no experience is required
_BAND_EDGES = [-1, 0, 1, 2, 3, 5, 99]
BAND_ORDER = ["None required", "Up to 1 year", "1–2 years", "2–3 years", "3–5 years", "Over 5 years"]

# Anything above this is a typo in the posting, e.g. "10,000,000 - 12,000,000 USD"
_MAX_VALID_SALARY = 200


@st.cache_data
def load_data():
    """Return (jobs, skills): one row per posting, one row per posting and skill."""
    if not (os.path.exists(JOBS_PATH) and os.path.exists(SKILLS_PATH)):
        return None, None

    raw = pd.read_parquet(JOBS_PATH)
    valid = raw["avg_salary"].between(0, _MAX_VALID_SALARY, inclusive="right")
    jobs = pd.DataFrame({
        "job_id": raw["job_id"],
        "platform": raw["source"].map({"topcv": "TopCV", "itviec": "ITViec"}),
        "role": raw["standardized_title"],
        "level": raw["job_level_tier"].replace("Mid", "Mid-level"),
        "experience": pd.cut(raw["experience_years"], _BAND_EDGES, labels=BAND_ORDER),
        "salary": raw["avg_salary"].where(valid),  # NaN = negotiable or not usable
    })

    skills = pd.read_parquet(SKILLS_PATH, columns=["job_id", "final_canonical", "label", "category"])
    skills = skills[~skills["final_canonical"].str.endswith(" Other")]
    canonical = skills["final_canonical"].replace(SYNONYMS)
    # The same skill can carry different categories across postings: use the most common one
    top_category = skills.groupby(canonical)["category"].agg(lambda c: c.mode().iloc[0])
    skills = pd.DataFrame({
        "job_id": skills["job_id"],
        "skill": canonical.map(pretty),
        "required": skills["label"] == "required_skill",
        "soft": canonical.map(top_category) == "Soft Skill",
    })
    # A posting can mention a skill several times: count it once, required wins
    skills = (
        skills.sort_values("required", ascending=False, kind="stable")
        .drop_duplicates(["job_id", "skill"])
        .reset_index(drop=True)
    )
    return jobs, skills


def fmt(million: float) -> str:
    """22.5 -> '22.5M', 40.0 -> '40M'."""
    return f"{million:.1f}".removesuffix(".0") + "M"


def salary_summary(df: pd.DataFrame, by: str, min_jobs: int) -> pd.DataFrame:
    """P25 / median / P75 of stated salaries per group, dropping small groups."""
    out = (
        df.dropna(subset=["salary"])
        .groupby(by, observed=True)["salary"]
        .agg(p25=lambda s: s.quantile(.25), median="median", p75=lambda s: s.quantile(.75), n="size")
        .reset_index()
    )
    return out[out["n"] >= min_jobs].reset_index(drop=True)
