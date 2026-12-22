import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from utils.data_loader import SKILLS_PATH, fmt
from utils.filters import get_data
from utils.skill_names import pretty

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_MODEL_PATH = os.path.join(_PROJECT_DIR, "Model", "salary_predictor_1.joblib")
MIN_JOBS = 15


@st.cache_resource
def _load_model():
    return joblib.load(_MODEL_PATH)


@st.cache_data
def _load_skill_options():
    raw = pd.read_parquet(SKILLS_PATH, columns=["final_canonical", "category"])
    raw = raw.rename(columns={"final_canonical": "skill_name"})
    raw = raw[~raw["skill_name"].str.endswith(" Other", na=False)]
    by_skill = raw.groupby("skill_name")["category"]
    out = by_skill.agg(lambda x: x.mode().iloc[0]).reset_index()
    out["n"] = by_skill.size().values
    return out.sort_values("n", ascending=False)


# ── Constants ─────────────────────────────────────────────────────────────────
ROLES = [
    "AI Application Specialist", "AI Automation Engineer", "AI Data Annotator",
    "AI Engineer", "App Monetization Specialist", "Automation Developer",
    "Automation Engineer", "Automation Test Engineer", "Backend Developer",
    "Blockchain Developer", "Bridge Engineer", "Business Analyst",
    "Chief Technology Officer", "Cloud Engineer", "Data Analyst",
    "Data Analyst Training Manager", "Data Architect", "Data Engineer",
    "Data Governance Analyst", "Data Labeling Coordinator",
    "Data Management Specialist", "Data Scientist", "Database Administrator",
    "Desktop Application Developer", "DevOps Engineer",
    "Digital Transformation Manager", "Digitalization Manager",
    "E-commerce Administrator", "ERP Consultant", "Embedded Engineer",
    "Engineering Manager", "Enterprise Architect", "Frontend Developer",
    "Fullstack Developer", "Functional Safety Engineer", "GIS Developer",
    "Game Analyst", "Game Designer", "Game Developer", "Game Level Designer",
    "Game Operations Specialist", "Game Producer", "Growth Advisor",
    "Hardware Test Engineer", "IT Account Manager", "IT Auditor",
    "IT Governance", "IT Instructor", "IT Procurement Specialist",
    "IT Project Coordinator", "IT Recruiter", "IT Sales Engineer",
    "IT Solutions Consultant", "IT Support", "IT Teacher", "IT Translator",
    "Implementation Specialist", "Infrastructure Engineer", "Level Designer",
    "Machine Learning Engineer", "Mainframe Engineer", "Mobile Developer",
    "Monetization Optimizer", "Network Engineer", "Network Security Engineer",
    "Outsystem Developer", "Power Apps Developer", "Power Platform Developer",
    "Presales Engineer", "Product Configuration Specialist", "Product Manager",
    "Product Operations Executive", "Product Owner", "Programming Tutor",
    "Project Manager", "Python Instructor", "QA Engineer", "Renewal Specialist",
    "SDK Developer", "Sales Engineer", "Scrum Master", "Security Engineer",
    "Shopify Developer", "Simulation Engineer", "Software Architect",
    "Software Consultant", "Software Engineer", "Software Renewal Specialist",
    "Solution Engineer", "System Administrator", "System Engineer",
    "System Integration Engineer", "Technical Consultant", "Technical Lead",
    "Technical Project Coordinator", "UI/UX Designer", "Website Administrator",
]

JOB_LEVELS = [
    "Intern", "Fresher", "Junior", "Nhân viên", "Senior",
    "Trưởng nhóm", "Trưởng/Phó phòng", "Quản lý / Giám sát", "Giám đốc",
]

LOCATIONS = [
    "Hồ Chí Minh", "Hà Nội", "Đà Nẵng", "Bình Dương", "Hải Phòng",
    "Bắc Ninh", "Cần Thơ", "Đồng Nai", "Hưng Yên", "Khánh Hòa",
    "Thái Nguyên", "An Giang", "Huế", "Nghệ An", "Quảng Ninh",
    "Thanh Hóa", "Foreign:Japan", "Khác", "Unknown",
]

INDUSTRIES = [
    "IT - Phần mềm", "Software Products and Web Services",
    "IT Services and IT Consulting", "IT - Phần cứng",
    "Thương mại điện tử", "Tài chính", "Financial Services",
    "Giáo dục / Đào tạo", "Sản xuất", "Viễn thông",
    "Marketing / Truyền thông / Quảng cáo",
    "Dược phẩm / Y tế / Công nghệ sinh học",
    "Bán lẻ - Hàng tiêu dùng - FMCG", "Other", "Khác",
]

EDUCATIONS = [
    "Đại học trở lên", "Cao Đẳng trở lên",
    "Thạc sĩ trở lên", "Cao học trở lên", "Trung cấp trở lên",
    "Trung học phổ thông (Cấp 3) trở lên", "Không yêu cầu",
]

CAT_FEATURES = [
    "cat_ai_ml_data", "cat_data_engineering_&_analytics", "cat_database",
    "cat_design_&_ux", "cat_domain_knowledge", "cat_embedded_&_firmware",
    "cat_engineering_concepts_&_methodologies", "cat_framework___library",
    "cat_it_support_&_hardware", "cat_infrastructure_&_devops",
    "cat_other", "cat_programming_language", "cat_soft_skill",
    "cat_testing_&_qa", "cat_tool_&_platform",
]


def _cat_to_feature(cat: str) -> str:
    return "cat_" + cat.lower().replace(" ", "_").replace("/", "_")


def _build_input(role, exp_years, job_level, selected_skills, skill_df,
                 source, location, industry, education):
    cat_counts = {f: 0 for f in CAT_FEATURES}
    for skill in selected_skills:
        rows = skill_df[skill_df["skill_name"] == skill]
        if not rows.empty:
            feat = _cat_to_feature(rows.iloc[0]["category"])
            if feat in cat_counts:
                cat_counts[feat] += 1
            else:
                cat_counts["cat_other"] += 1

    n_skills = len(selected_skills)
    row = {
        "source":            source,
        "location":          location,
        "industry_cleaned":  industry,
        "education":         education,
        "job_level":         job_level,
        "standardized_title": role,
        "experience_years":  exp_years,
        "n_skills":          n_skills,
        "n_preferred":       0,
        "n_required":        n_skills,
        **cat_counts,
        "level_basic":       0,
        "level_expert":      0,
        "level_intermediate": 0,
        "has_year_requirement": int(exp_years > 0),
    }
    return pd.DataFrame([row])

# The model was trained on Vietnamese labels: show English, pass the original value
ENGLISH = {
    "Nhân viên": "Mid-level", "Trưởng nhóm": "Team lead", "Trưởng/Phó phòng": "Head of department",
    "Quản lý / Giám sát": "Manager / Supervisor", "Giám đốc": "Director",
    "Hồ Chí Minh": "Ho Chi Minh City", "Hà Nội": "Hanoi", "Đà Nẵng": "Da Nang",
    "Bình Dương": "Binh Duong", "Hải Phòng": "Hai Phong", "Bắc Ninh": "Bac Ninh", "Cần Thơ": "Can Tho",
    "Đồng Nai": "Dong Nai", "Hưng Yên": "Hung Yen", "Khánh Hòa": "Khanh Hoa", "Thái Nguyên": "Thai Nguyen",
    "Huế": "Hue", "Nghệ An": "Nghe An", "Quảng Ninh": "Quang Ninh", "Thanh Hóa": "Thanh Hoa",
    "Foreign:Japan": "Japan", "Khác": "Other",
    "Đại học trở lên": "Bachelor's or higher", "Cao Đẳng trở lên": "College or higher",
    "Thạc sĩ trở lên": "Master's or higher", "Cao học trở lên": "Postgraduate or higher",
    "Trung cấp trở lên": "Vocational or higher",
    "Trung học phổ thông (Cấp 3) trở lên": "High school or higher", "Không yêu cầu": "Not required",
    "topcv": "TopCV", "itviec": "ITViec",
}


def _en(value):
    return ENGLISH.get(value, value)


# ── Page ──────────────────────────────────────────────────────────────────────
st.title("Salary estimator")
st.caption("Describe a position to get an indicative salary and compare it with similar postings.")

jobs, _ = get_data()
model = _load_model()
skill_df = _load_skill_options()

c1, c2, c3 = st.columns(3)
role = c1.selectbox("Role", ROLES, index=ROLES.index("Data Engineer"))
job_level = c2.selectbox("Level", JOB_LEVELS, index=JOB_LEVELS.index("Nhân viên"), format_func=_en)
exp_years = c3.slider("Years of experience", 0, 15, 2)

selected_skills = st.multiselect("Skills", skill_df["skill_name"].tolist(), format_func=pretty,
                                 placeholder="Type to search, optional")

c1, c2, c3 = st.columns(3)
location = c1.selectbox("Location", LOCATIONS, format_func=_en)
education = c2.selectbox("Education", EDUCATIONS, format_func=_en)
source = c3.selectbox("Platform", ["topcv", "itviec"], format_func=_en)

X = _build_input(role, exp_years, job_level, selected_skills, skill_df,
                 source, location, INDUSTRIES[0], education)
estimate = max(float(np.expm1(model.predict(X)[0])), 0.0)

st.divider()
similar = jobs.loc[jobs["role"] == role, "salary"].dropna()
c1, c2, c3 = st.columns(3)
if len(similar) >= MIN_JOBS:
    median = similar.median()
    c1.metric("Estimated salary per month", f"{fmt(estimate)} VND",
              delta=f"{(estimate / median - 1) * 100:+.0f}% vs role median", delta_color="off")
    c2.metric(f"Median, all {role} postings", f"{fmt(median)} VND")
    c3.metric("Middle 50% of postings", f"{fmt(similar.quantile(.25))[:-1]}–{fmt(similar.quantile(.75))} VND")
else:
    c1.metric("Estimated salary per month", f"{fmt(estimate)} VND")
    st.info(f"Only {len(similar)} {role} postings state a salary, too few for a market comparison.")
st.caption("Indicative only. The estimate comes from a model trained on advertised salaries from TopCV and ITViec.")
