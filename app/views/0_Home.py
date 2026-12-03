"""Home page: what the project does, key numbers, pipeline and main findings."""

import html

import numpy as np
import plotly.express as px
import streamlit as st

from utils import (BLUE, CAT_DEMO, FEATURE_NAMES, GREY, ORANGE, card, chart, codes, final_model_name, load_data,
                   load_labelled, load_prepared, load_result, page_header)

data = load_data()
prepared = load_prepared()
test_results = load_result("test_results")
best = final_model_name()
r2 = test_results.loc[best, "R²"]
typical_error = test_results.loc[best, "Median % error"]

page_header("💼", "Predicting Annual Wages of Full-Time Workers in Texas",
            "An end-to-end machine learning project on <b>2024 U.S. Census survey data</b>: from raw data to a deployed wage predictor.",
            badges=["6COSC017C · Coursework 1", "Student ID 00017665", "ACS 2024 PUMS", f"Final model: {best}"])

st.markdown("""
The app predicts the **annual wage** of a full-time employee in Texas from their education, occupation, industry,
job characteristics and demographics. **Why it matters:** wage estimates support **salary benchmarking** (what is a fair
market salary for a profile), **pay-equity audits** and **career and education decisions**.
""")

# --- Key numbers ---------------------------------------------------------------
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Full-time employees", f"{len(data):,}")
col2.metric("After cleaning", f"{len(prepared):,}")
col3.metric("Final model", best)
col4.metric("Test R²", f"{r2:.3f}")
col5.metric("Typical error", f"±{typical_error:.1f}%")

# --- Pipeline -------------------------------------------------------------------
st.subheader("Project pipeline")
steps = [
    ("📥", "Data", "ACS 2024 PUMS, Texas: 292k people → 92.5k full-time employees"),
    ("🔍", "EDA", "Distributions, outliers, correlations, wage gaps"),
    ("🧹", "Preparation", "Error removal, missing values, new features, encoding"),
    ("🤖", "Models", "Linear Regression, KNN, Random Forest, XGBoost, neural network"),
    ("📈", "Evaluation", "Test metrics, overfitting, error analysis, fairness"),
]
cards = "".join(card(f'<div class="step-num">{i}</div><div class="step-icon">{icon}</div>',
                     f'<div class="step-title">{name}</div>', text)
                for i, (icon, name, text) in enumerate(steps, start=1))
st.markdown(f'<div class="row">{cards}</div>', unsafe_allow_html=True)

# --- Two headline charts -----------------------------------------------------------
left, right = st.columns(2)
with left:
    labelled = load_labelled()
    edu = (labelled.groupby("education", observed=True)["WAGP"].median() / 1000).reset_index()
    fig = px.bar(edu, x="education", y="WAGP", color_discrete_sequence=[BLUE],
                 labels={"WAGP": "Median wage, $ thousand", "education": ""},
                 category_orders={"education": codes.EDU_LEVELS},
                 title="Median wage rises with education")
    fig.update_traces(texttemplate="%{y:.0f}k", textposition="outside")
    chart(fig)
with right:
    order = test_results.sort_values("R²").reset_index(names="model")
    order["type"] = np.where(order["model"] == best, "Final model", "Other models")
    fig = px.bar(order, x="R²", y="model", orientation="h", text_auto=".3f", color="type",
                 color_discrete_map={"Final model": ORANGE, "Other models": GREY},
                 labels={"model": "", "type": ""}, title="Model accuracy on unseen test data (R²)")
    chart(fig)

# --- Key findings ---------------------------------------------------------------------
importance = load_result("importance")["importance"]          # sorted from most to least important
top_features = ", ".join(FEATURE_NAMES[f] for f in importance.index[:4])
top_demographic = FEATURE_NAMES[next(f for f in importance.index if f in CAT_DEMO)]
st.subheader("Key findings")
findings = [
    ("🏆 Final model", f"<b>{html.escape(best)}</b> has the best cross-validation score: it explains about <b>{r2:.0%}</b> of the "
                      f"variation in (log) wages, with a typical error of <b>±{typical_error:.1f}%</b>."),
    ("🧩 What drives wages", f"The most important features are <b>{top_features}</b>; among demographics, "
                            f"<b>{top_demographic}</b> matters most."),
    ("🔍 Why errors remain", "Most of the remaining error comes from information that is <b>not in the survey</b> - "
                            "employer, skills, experience in the role, performance pay."),
    ("⚖️ Fairness", "Women earn less than men at every education level; part of this gap is <b>not explained</b> by job "
                   "and qualifications (see Model Evaluation → Fairness)."),
]
cards = "".join(card(title, "", text, extra_class="insight") for title, text in findings)
st.markdown(f'<div class="row">{cards}</div>', unsafe_allow_html=True)

st.subheader("How to use this app")
st.markdown("""
Use the menu on the left, in order: **Data Exploration** (interactive dashboard) → **Preprocessing** (how the data
was cleaned) → **Model Training** (train a model yourself) → **Predict Wage** (estimate a salary and explore "what-if"
scenarios) → **Model Evaluation** (test results, errors and fairness).
""")

with st.expander("Data source and licence"):
    st.markdown("""
American Community Survey (ACS) **2024 1-Year Public Use Microdata Sample (PUMS)**, Texas person file -
U.S. Census Bureau, public domain.
[Download page](https://www2.census.gov/programs-surveys/acs/data/pums/2024/1-Year/) (`csv_ptx.zip`).
Filtered to civilian employees aged 18–64 working 35+ hours per week with a positive wage.
""")
