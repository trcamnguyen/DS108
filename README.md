# DS108: Vietnam IT Job Market Data Pipeline

An end-to-end data pipeline that turns raw IT job postings from two Vietnamese recruitment platforms, **TopCV** and **ITViec**, into a clean, unified dataset. The data feeds a market dashboard and a salary model.

It answers three questions:

- Which skills do employers ask for, and which are required rather than nice to have?
- How does pay vary by role, seniority and platform?
- Do the skills listed in a posting help explain its salary?

## At a glance

| | |
|---|---|
| Job postings | **3,181** (TopCV 2,440 · ITViec 741) from 1,472 companies |
| Postings with a numeric salary | **1,476** (46%); the rest are negotiable or not stated |
| Extracted skill mentions | **56,335**, covering 99.6% of postings |
| Skill normalization | 15,987 raw names → 2,762 canonical names in 15 categories |
| Extraction quality (50-posting sample) | F1 0.82–0.87 against each annotator · Fleiss' κ 0.88 on required/preferred labels |

## Pipeline

```mermaid
flowchart LR
    A[TopCV] --> C[Crawl]
    B[ITViec] --> C
    C --> D[Filter and standardize job titles]
    D --> E[Extract skills with Gemini]
    E --> F[Normalize skills]
    F --> G[Parse salary, location, experience, level]
    G --> H[(Parquet tables)]
    H --> I[Streamlit dashboard]
    H --> J[Salary model]
```

| Step | What it does | Code |
|---|---|---|
| 1. Crawl | Collects job links and details, with retries and checkpoints | [`Crawler/`](Crawler/) |
| 2. Standardize titles | Filters out non-IT postings and maps titles to 148 standard roles | [`01-standardize_title/`](Preprocessing/01-standardize_title/) |
| 3. Extract skills | Few-shot Gemini extraction of each skill's label, category, level, years and source text | [`02_skill_extraction/`](Preprocessing/02_skill_extraction/) |
| 4. Normalize skills | Uses aliases and embedding clusters to merge variants such as `ReactJS` and `React.js` | [`04_cluster_skills.py`](Preprocessing/02_skill_extraction/04_cluster_skills.py) |
| 5. Clean fields | Converts salary to million VND per month and standardizes location, experience and level | [`03_preprocessing/`](Preprocessing/03_preprocessing/) |

## Data

The final tables are in [`data/processed/`](data/processed/). Column definitions are in the [data codebook](data/DATA_CODEBOOK.md) (Vietnamese).

| Table | One row per | Rows |
|---|---|---|
| `jobs_cleaned.parquet` | Job posting (key: `job_id`) | 3,181 |
| `skills.parquet` | Skill mention in a posting (joins on `job_id`) | 56,335 |
| `features_wide.parquet` | Posting with a usable numeric salary, ready for modeling | 1,476 |

A posting can mention the same canonical skill more than once under different raw names. `skills.parquet` keeps every mention so it can be traced back to its source text. The dashboard counts each skill once per posting.

## Findings

- **Soft skills and English lead demand.** Communication appears in 38% of postings and English in 36%. Python is the most requested programming language at 17%, followed by Java at 14%; SQL also appears in 14%.
- **Pay rises steadily with experience.** Median advertised salary is 15M VND per month for postings asking for up to 1 year, 21.5M for 1–2 years, 30M for 2–3 years, 40M for 3–5 years and 50M above 5 years.
- **The platforms cover different segments.** For mid-level roles alone, the median is 35M VND on ITViec and 20M on TopCV. However, 76% of ITViec postings hide the salary, compared with 47% on TopCV.

These figures describe advertised salaries only and exclude two postings with obvious currency typos. Job levels should be compared within one platform: every Senior posting with a salary comes from ITViec, while most Lead and Manager postings come from TopCV.

## Dashboard

The Streamlit app is built for employers who hire IT staff in Vietnam. Each chart title states its conclusion and updates with the platform, role and level filters.

| Page | Question it answers |
|---|---|
| Market overview | What does the market pay, by experience and by role? |
| Skill demand | Which skills are required, which are optional, and how do roles differ? |
| Skills and pay | Which skills come with higher pay, and how much of the gap is really experience? |
| Salary estimator | What is an indicative salary for a specific position? |

Groups with too few postings are left out of the salary charts. The dashboard also merges remaining synonyms, such as `node js` and `nodejs`, and shows skill names in English where a translation is available.

```bash
git clone https://github.com/trcamnguyen/DS108.git
cd DS108
pip install -r Dashboard_streamlit/requirements.txt
streamlit run Dashboard_streamlit/app.py
```

Then open http://localhost:8501. The processed data is included in the repository, so there is no need to run the crawlers or call an LLM. Developed with Python 3.11.

## Salary model

Models predict `log(1 + salary)` and are compared with 5-fold stratified cross-validation. Errors are on the log scale.

| Model | MAE | RMSE |
|---|---|---|
| **Ridge, metadata + skill features** | **0.2686** | **0.3629** |
| Ridge, metadata only | 0.2724 | 0.3678 |
| LightGBM, metadata only | 0.2726 | 0.3765 |
| LightGBM, metadata + skill features | 0.2784 | 0.3773 |
| Median by job title | 0.4343 | 0.6130 |
| Global median | 0.4932 | 0.6606 |

Ridge cuts MAE by 38% compared with the job-title median. Skill features add a small further gain (paired t-test across folds, p = 0.024), so most of the signal comes from metadata such as level and title. See the [modeling guide](Model/MODELING_GUIDE.md) (Vietnamese) for details.

## Rebuilding the data

Install the full dependencies with `pip install -r requirements.txt`. The LLM steps run on Vertex AI and need a `.env` file in the project root:

```ini
GOOGLE_CLOUD_PROJECT=your-project-id
GOOGLE_CLOUD_LOCATION=us-central1
GOOGLE_APPLICATION_CREDENTIALS=credentials/your-key.json
GEMINI_MODEL=gemini-2.5-pro
```

Each stage has its own guide with commands: [crawling](Crawler/README.md), [job titles](Preprocessing/01-standardize_title/README.md) and [skill extraction](Preprocessing/02_skill_extraction/README.md). To rebuild the last two steps without calling the LLM:

```bash
python Preprocessing/02_skill_extraction/05_build_parquets.py
python Preprocessing/03_preprocessing/pipeline.py
```

The first command writes to `data/interim/02-skill_extracted/`; the second writes `data/processed/jobs_cleaned.parquet`. The skill mapping was refined slightly after `data/processed/skills.parquet` was saved, so a rebuilt skills table differs in 135 canonical names.

## Project structure

```
DS108/
├── Crawler/               # TopCV and ITViec crawlers
├── Preprocessing/
│   ├── 01-standardize_title/
│   ├── 02_skill_extraction/   # extraction, clustering, agreement study
│   └── 03_preprocessing/      # salary, location, experience, level
├── data/                  # raw, interim and processed data
├── EDA/                   # exploratory notebooks
├── Model/                 # training notebooks and saved models
└── Dashboard_streamlit/   # Streamlit app
```

## Limitations

- The data is a snapshot of two platforms, not the whole job market.
- Postings without a stated salary are excluded from salary analysis, which may bias results for senior roles.
- USD salaries are converted at a fixed rate of 25,000 VND.
- The dashboard's salary estimator uses an earlier saved model than the one in the table above, so treat its output as indicative.

## Tech stack

Python · pandas · Requests · BeautifulSoup · Gemini on Vertex AI · Sentence Transformers · scikit-learn · LightGBM · Streamlit · Plotly

## Team

Course project for DS108, Ho Chi Minh City.

- 23521061 - Trần Ngọc Cẩm Nguyên
- 23511033 - Trần Khánh Ngọc
