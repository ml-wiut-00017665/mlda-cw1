"""Shared helpers for the Streamlit app.

The data preparation here repeats Section 3 of the notebook (same steps, same
random seed), so the app works with exactly the same data and test set.
"""

import sys
from pathlib import Path

import html

import pickle
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Paths and settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "processed" / "acs_tx_2024_fulltime.csv"
MODEL_DIR = ROOT / "models"

sys.path.append(str(ROOT / "src"))
from mlda_cw1 import codes  # noqa: E402  (import after the path is added)

RANDOM_STATE = 42
MIN_HOURLY_WAGE = 7.25          # federal minimum wage, used to remove errors (notebook 3.1)

NUM_FEATURES = ["AGEP", "age_sq", "SCHL", "WKHP", "WKWN", "JWMNP", "ENG", "work_from_home"]
CAT_JOB = ["occupation", "industry", "employer", "marital", "degree_field"]     # job & skills
CAT_DEMO = ["sex", "race_eth", "nativity", "disability", "military"]             # demographics
FEATURES = NUM_FEATURES + CAT_JOB + CAT_DEMO       # Full model
JOB_FEATURES = NUM_FEATURES + CAT_JOB              # Job-only model
TARGET = "log_wage"

# Readable names of the features (for charts and texts)
FEATURE_NAMES = {
    "AGEP": "age", "age_sq": "age squared", "SCHL": "education level", "WKHP": "hours per week",
    "WKWN": "weeks worked", "JWMNP": "commute time", "ENG": "English ability", "work_from_home": "working from home",
    "occupation": "occupation", "industry": "industry", "employer": "employer type", "marital": "marital status",
    "degree_field": "degree field", "sex": "sex", "race_eth": "race/ethnicity", "nativity": "place of birth",
    "disability": "disability", "military": "military service",
}

# Colours used in every chart and card
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#9aa3ad"
NAVY, TEAL = "#0f2a5f", "#14b8a6"

# Funnel of the filtering steps in notebook Section 1.3 (the raw 206 MB file is not part of the app)
FILTER_FUNNEL = [
    ("All persons in the Texas file", 292_272),
    ("Age 18-64", 171_498),
    ("Civilian employed", 121_832),
    ("Employees (not self-employed)", 109_092),
    ("Full-time (35+ hours/week)", 92_513),
]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    """Filtered dataset from notebook Section 1 (92,513 full-time employees)."""
    return pd.read_csv(DATA_FILE)


def add_labels(df):
    """Readable labels for charts (same decoding as notebook Section 2)."""
    out = df.copy()
    out["sex"] = out["SEX"].map(codes.SEX)
    out["education"] = codes.edu_level(out["SCHL"])
    out["occupation"] = codes.occupation_group(out["OCCP"])
    out["industry"] = codes.industry_sector(out["INDP"])
    out["employer"] = out["COW"].map(codes.COW)
    out["marital"] = out["MAR"].map(codes.MAR)
    out["race_eth"] = codes.race_ethnicity(out["RAC1P"], out["HISP"])
    out["degree_field"] = codes.degree_field(out["FOD1P"])
    return out


@st.cache_data
def load_labelled():
    """Filtered dataset with readable labels (cached, used by several pages)."""
    return add_labels(load_data())


def prepare(df, min_hourly_wage=MIN_HOURLY_WAGE):
    """Notebook Sections 3.1-3.3: fix errors, fill missing values, create features."""
    data = df.copy()

    # 3.1 inflation adjustment and removal of impossible wages
    data["wage"] = data["WAGP"] * data["ADJINC"] / 1_000_000
    data["hourly_wage"] = data["wage"] / (data["WKHP"] * data["WKWN"])
    data = data[data["hourly_wage"] >= min_hourly_wage].copy()
    data["log_wage"] = np.log(data["wage"])

    # 3.2 structural missing values
    data["ENG"] = data["ENG"].fillna(0)        # blank = speaks only English
    data["JWMNP"] = data["JWMNP"].fillna(0)    # blank = works from home / not at work

    # 3.3 feature engineering
    data["occupation"] = codes.occupation_group(data["OCCP"])
    data["industry"] = codes.industry_sector(data["INDP"])
    data["employer"] = data["COW"].map(codes.COW)
    data["marital"] = data["MAR"].map(codes.MAR)
    data["degree_field"] = codes.degree_field(data["FOD1P"])
    data["age_sq"] = data["AGEP"] ** 2
    data["work_from_home"] = (data["JWTRNS"].fillna(0) == 11).astype(int)
    data["sex"] = data["SEX"].map(codes.SEX)
    data["race_eth"] = codes.race_ethnicity(data["RAC1P"], data["HISP"])
    data["nativity"] = data["NATIVITY"].map(codes.NATIVITY)
    data["disability"] = data["DIS"].map(codes.DIS)
    data["military"] = data["MIL"].map(codes.MIL)
    return data


@st.cache_data
def load_prepared():
    return prepare(load_data())


@st.cache_data
def train_test_data():
    """Notebook Section 3.5: the same 80/20 split, stratified by wage decile."""
    data = load_prepared()
    model_data = data[FEATURES + [TARGET, "wage"]].reset_index(drop=True)
    wage_bins = pd.qcut(model_data[TARGET], q=10, labels=False)
    train_df, test_df = train_test_split(model_data, test_size=0.2, random_state=RANDOM_STATE,
                                         stratify=wage_bins)
    return train_df, test_df


def make_preprocessor(categorical_features):
    """Notebook Section 3.6: scaling for numbers, one-hot encoding for categories."""
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
    ])


# ---------------------------------------------------------------------------
# Saved models and results (created by notebook Section 5.9)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model(kind="full"):
    """kind = 'full' (with demographics) or 'job_only'."""
    with open(MODEL_DIR / f"wage_model_{kind}.pkl", "rb") as f:
        return pickle.load(f)


def final_model_name():
    """The final model = best cross-validation score (notebook 5.3), chosen before looking at the test set."""
    return load_result("cv_results").index[0]


def load_result(name, index_col=0):
    """Read one of the result tables saved by the notebook (e.g. 'test_results').
    Use index_col=None for tables saved without an index (fairness, test_predictions_sample)."""
    return pd.read_csv(MODEL_DIR / f"{name}.csv", index_col=index_col)


# ---------------------------------------------------------------------------
# Look of the app: one Plotly template for all charts + CSS for cards and headers
# ---------------------------------------------------------------------------
pio.templates["wage"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, sans-serif", size=13, color="#334155"),
    title=dict(font=dict(size=16, color=NAVY), x=0, xanchor="left"),
    colorway=[BLUE, ORANGE, TEAL, NAVY, GREY],
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(gridcolor="#eef2f7", linecolor="#e2e8f0", zerolinecolor="#e2e8f0"),
    yaxis=dict(gridcolor="#eef2f7", linecolor="#e2e8f0", zerolinecolor="#e2e8f0"),
    hoverlabel=dict(bgcolor="white", bordercolor="#e2e8f0", font=dict(size=13, color=NAVY)),
    bargap=0.25, barcornerradius=6,
))

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, .stApp {font-family: 'Inter', sans-serif;}
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp li, .stApp label {font-family: 'Inter', sans-serif !important;}
.stApp h2, .stApp h3 {color: #0f2a5f; font-weight: 700 !important; letter-spacing: -0.01em;}
[data-testid="stAppDeployButton"], .stDeployButton {display: none;}
section[data-testid="stSidebar"] {background: #f5f8fc; border-right: 1px solid #e6ebf2;}

/* metric cards */
div[data-testid="stMetric"] {background: #fff; border: 1px solid #e6ebf2; border-top: 4px solid #2a78d6;
    border-radius: 14px; padding: 14px 18px 12px; box-shadow: 0 2px 8px rgba(15, 42, 95, 0.06);}
div[data-testid="stMetricLabel"] p {font-size: 0.76rem !important; font-weight: 600 !important;
    text-transform: uppercase; letter-spacing: 0.05em; color: #64748b !important;}
div[data-testid="stMetricValue"] {font-size: 1.9rem; font-weight: 700; color: #0f2a5f;}

/* tabs and buttons */
.stTabs [data-baseweb="tab-list"] {gap: 0.3rem;}
.stTabs [data-baseweb="tab"] {font-weight: 600; padding: 0.5rem 0.9rem; border-radius: 10px 10px 0 0;}
.stTabs [aria-selected="true"] {background: #eef4fd;}
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"], .stButton > button[kind="primary"] {
    background: linear-gradient(120deg, #1e4fa3, #2a78d6); border: 0; border-radius: 10px; font-weight: 600;
    box-shadow: 0 4px 14px rgba(42, 120, 214, 0.3);}

/* page header (banner) */
.hero {display: flex; align-items: center; gap: 1.1rem; padding: 1.5rem 1.8rem; border-radius: 18px; color: #fff;
    background: linear-gradient(120deg, #0f2a5f 0%, #1e4fa3 55%, #2a78d6 100%); margin-bottom: 1.2rem;
    box-shadow: 0 10px 30px rgba(30, 79, 163, 0.22);}
.hero-icon {font-size: 2.4rem; line-height: 1; background: rgba(255, 255, 255, 0.15); border-radius: 14px; padding: 0.6rem 0.7rem;}
.hero-title {font-size: 2rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.15;}
.hero-sub {font-size: 1rem; opacity: 0.9; margin-top: 0.35rem;}
.badge {display: inline-block; background: rgba(255, 255, 255, 0.16); border: 1px solid rgba(255, 255, 255, 0.28);
    border-radius: 999px; padding: 0.15rem 0.75rem; font-size: 0.8rem; margin: 0.7rem 0.4rem 0 0;}

/* small cards */
.card {background: #fff; border: 1px solid #e6ebf2; border-radius: 14px; padding: 14px 16px; height: 100%;
    box-shadow: 0 2px 8px rgba(15, 42, 95, 0.06);}
.card-label {font-size: 0.75rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: #64748b;}
.card-value {font-size: 1.6rem; font-weight: 700; color: #0f2a5f; margin-top: 0.2rem;}
.card-note {font-size: 0.85rem; color: #64748b; margin-top: 0.15rem;}

/* big result card (Predict Wage) */
.result {background: linear-gradient(135deg, #0f2a5f, #2a78d6); color: #fff; border-radius: 18px; padding: 1.4rem 1.6rem;
    box-shadow: 0 10px 30px rgba(30, 79, 163, 0.25);}
.result-label {font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em; opacity: 0.85; font-weight: 600;}
.result-value {font-size: 3rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.1; margin: 0.3rem 0;}
.result-range {font-size: 1rem; opacity: 0.92;}

/* pipeline steps and insights (Home) */
.row {display: flex; flex-wrap: wrap; gap: 0.8rem; margin: 0.4rem 0 1rem;}
.row > .card {flex: 1 1 170px; height: auto;}
.step-num {width: 28px; height: 28px; border-radius: 50%; background: #eef4fd; color: #1e4fa3; font-weight: 700;
    display: flex; align-items: center; justify-content: center; font-size: 0.85rem;}
.step-icon {font-size: 1.6rem; margin: 0.5rem 0 0.2rem;}
.step-title {font-weight: 700; color: #0f2a5f; font-size: 1.1rem;}
.insight {border-left: 4px solid #2a78d6;}
.insight .card-value {display: none;}
.insight .card-note {color: #334155; font-size: 0.92rem; line-height: 1.5;}

/* sidebar "about" box */
.about {background: #fff; border: 1px solid #e6ebf2; border-radius: 12px; padding: 0.8rem 0.9rem; font-size: 0.82rem;
    color: #475569; line-height: 1.5;}
.about b {color: #0f2a5f;}
</style>
"""


def apply_style():
    """Add the CSS above to the page (called once in Home.py, the entry point)."""
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(icon, title, subtitle, badges=()):
    """Coloured banner at the top of each page."""
    badge_html = "".join(f'<span class="badge">{html.escape(b)}</span>' for b in badges)
    st.markdown(f'<div class="hero"><div class="hero-icon">{icon}</div><div><div class="hero-title">{html.escape(title)}</div>'
                f'<div class="hero-sub">{subtitle}</div><div>{badge_html}</div></div></div>', unsafe_allow_html=True)


def card(label, value, note="", extra_class=""):
    """HTML for one small card (label, big value, small note). Several cards can be put in a <div class="row">."""
    return (f'<div class="card {extra_class}"><div class="card-label">{label}</div>'
            f'<div class="card-value">{value}</div><div class="card-note">{note}</div></div>')


def dollars(x):
    """Dollar amount for HTML text. '&#36;' is the $ sign: two plain '$' in one text would be read as a maths formula."""
    return f"&#36;{x:,.0f}"


def sidebar_about():
    """Short project information under the page menu."""
    st.sidebar.markdown(
        '<div class="about"><b>Texas Wage Predictor</b><br>6COSC017C · Coursework 1<br>Student ID 00017665<br>'
        'Data: ACS 2024 PUMS, U.S. Census Bureau<br>Final model: ' + html.escape(final_model_name()) + '</div>',
        unsafe_allow_html=True)


def style(fig, height=380):
    """Same layout for every Plotly chart."""
    fig.update_layout(height=height, template="plotly_white+wage", margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=1.1, x=0, title=dict(text="")))
    return fig


def chart(fig, height=380):
    """Show a Plotly chart with the app's own style (theme=None keeps our colours and fonts)."""
    st.plotly_chart(style(fig, height), theme=None, config={"displaylogo": False})


def predict_wage(model, profile, features):
    """Predicted annual wage in dollars for one person described by a dict."""
    person = dict(profile)
    person["age_sq"] = person["AGEP"] ** 2
    if person["SCHL"] < 21:
        person["degree_field"] = "No degree"      # a degree field only exists with a bachelor's degree
    return float(np.exp(model.predict(pd.DataFrame([person])[features])[0]))
