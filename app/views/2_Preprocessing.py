"""Page 2: the data preparation steps and their effect (notebook Sections 1.3 and 3)."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import (BLUE, CAT_DEMO, CAT_JOB, FEATURES, FILTER_FUNNEL, GREY, JOB_FEATURES, MIN_HOURLY_WAGE,
                   NUM_FEATURES, ORANGE, chart, load_data, make_preprocessor, page_header, prepare, train_test_data)

page_header("🧹", "Preprocessing",
            "How the raw survey became a model-ready dataset. Each step is justified by a finding from the exploratory analysis.")

raw = load_data()
cleaned_default = prepare(raw)

# --- Step 0: from raw file to working dataset (funnel) -------------------------------------
st.header("0. Instance selection: who is in the dataset")
stages = FILTER_FUNNEL + [("After removing impossible wages", len(cleaned_default))]
fig = go.Figure(go.Funnel(y=[name for name, _ in stages], x=[count for _, count in stages],
                          texttemplate="%{value:,}<br>%{percentInitial:.0%}", marker=dict(color=BLUE)))
chart(fig, height=420)
st.caption("Children and retirees, people not in work, the self-employed (business income, not wages) and part-time "
           "workers are outside the research question and are filtered out.")

# --- Step 1: error removal (interactive) --------------------------------------------------------
st.header("1. Correcting errors")
st.markdown("""
Wages are converted to 2024 dollars with the Census adjustment factor `ADJINC`. The **implied hourly wage**
= annual wage / (hours per week × weeks worked) is then checked: a full-time employee cannot legally earn less than the
**federal minimum wage of \\$7.25/hour**, so lower values are treated as reporting errors and removed.
**Move the slider** to see how the threshold changes the data.
""")
threshold = st.slider("Minimum hourly wage ($)", 0.0, 15.0, MIN_HOURLY_WAGE, 0.25)
cleaned = prepare(raw, min_hourly_wage=threshold)

col1, col2, col3 = st.columns(3)
col1.metric("Rows before", f"{len(raw):,}")
col2.metric("Rows removed", f"{len(raw) - len(cleaned):,}", f"{(len(raw) - len(cleaned)) / len(raw):.1%} of the data",
            delta_color="off")
col3.metric("Skewness of log(wage) after cleaning", f"{cleaned['log_wage'].skew():.2f}")

# Show which part of the distribution is removed
all_wages = raw["WAGP"] * raw["ADJINC"] / 1_000_000
hourly = all_wages / (raw["WKHP"] * raw["WKWN"])
plot_df = pd.DataFrame({"log(wage)": np.log(all_wages),
                        "status": np.where(hourly >= threshold, "kept", "removed as error")})
fig = px.histogram(plot_df, x="log(wage)", color="status", nbins=100, barmode="overlay", opacity=0.75,
                   color_discrete_map={"kept": BLUE, "removed as error": ORANGE},
                   title="The removed rows form the implausible left tail of the distribution")
chart(fig)

# --- Step 2: missing values ---------------------------------------------------------------------
st.header("2. Missing values")
st.markdown("All missing values are **structural** - the blank has a meaning - so they are filled with that meaning "
            "instead of an average.")
missing = pd.DataFrame({
    "Column": ["ENG", "FOD1P", "JWMNP", "JWTRNS"],
    "Missing": [raw[c].isna().mean() * 100 for c in ["ENG", "FOD1P", "JWMNP", "JWTRNS"]],
    "Blank means": ["speaks only English", "no bachelor's degree", "works from home / not at work", "not at work last week"],
    "Filled with": ["0 (best English on the 0-4 scale)", "degree field 'No degree'", "0 minutes",
                    "used only for the work_from_home flag"],
})
left, right = st.columns([1, 1.4])
with left:
    fig = px.bar(missing, x="Missing", y="Column", orientation="h", text_auto=".1f", color_discrete_sequence=[BLUE],
                 labels={"Missing": "% of rows missing", "Column": ""}, title="Missing values before cleaning")
    fig.update_xaxes(range=[0, 100])
    chart(fig, height=300)
with right:
    st.dataframe(missing.style.format({"Missing": "{:.1f}%"}), hide_index=True)

# --- Step 3: feature engineering and the two feature sets -------------------------------------------
st.header("3. Feature engineering")
features = pd.DataFrame({
    "Feature": ["occupation", "industry", "degree_field", "employer", "marital", "age_sq", "work_from_home",
                "sex, race_eth, nativity, disability, military"],
    "Created from": ["~520 OCCP codes → 25 groups", "~250 INDP codes → 17 sectors", "~170 FOD1P codes → 9 fields + 'No degree'",
                     "COW codes", "MAR codes", "AGEP²", "JWTRNS = 11", "decoded demographic codes"],
    "Why": ["too many rare codes", "too many rare codes", "the subject studied affects pay", "readable categories",
            "readable categories", "wages rise with age, then flatten", "remote workers earn more on average",
            "real wage differences between groups"],
})
st.dataframe(features, hide_index=True)

left, right = st.columns(2)
with left.container(border=True):
    st.markdown("**Full model (main)** - job & skills + demographics")
    st.markdown(f"Numerical: `{', '.join(NUM_FEATURES)}`  \nCategorical: `{', '.join(CAT_JOB + CAT_DEMO)}`")
with right.container(border=True):
    st.markdown("**Job-only model (comparison)** - job & skills only")
    st.markdown(f"Numerical: `{', '.join(NUM_FEATURES)}`  \nCategorical: `{', '.join(CAT_JOB)}`")
st.caption("`hourly_wage` is never a feature: it is computed from the wage itself, so it would leak the answer.")

# --- Step 4: split, encoding and scaling ----------------------------------------------------------------
st.header("4. Train/test split, encoding and scaling")
train_df, test_df = train_test_data()
n_full = make_preprocessor(CAT_JOB + CAT_DEMO).fit(train_df[FEATURES]).transform(test_df[FEATURES].head(1)).shape[1]
n_job = make_preprocessor(CAT_JOB).fit(train_df[JOB_FEATURES]).transform(test_df[JOB_FEATURES].head(1)).shape[1]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Training set", f"{len(train_df):,}")
col2.metric("Test set", f"{len(test_df):,}")
col3.metric("Columns after encoding (full)", f"{n_full}")
col4.metric("Columns after encoding (job-only)", f"{n_job}")

split = pd.DataFrame({"set": ["Train", "Test"], "people": [len(train_df), len(test_df)]})
fig = px.pie(split, names="set", values="people", hole=0.55, color="set",
             color_discrete_map={"Train": BLUE, "Test": GREY}, title="80/20 split, stratified by wage decile")
left, right = st.columns([1, 1.6])
with left:
    chart(fig, height=300)
right.markdown("""
* The split is done **before** any scaling or encoding is learned → no data leakage.
* **Stratified by wage decile**, so train and test have the same mix of low and high earners.
* Hyperparameters are tuned with **5-fold cross-validation on the training set**, which plays the role of a validation set.
* **StandardScaler** for numerical features (needed by KNN and the neural network).
* **One-hot encoding** for categorical features (no natural order); education and English ability stay numeric (ordinal).
* Everything runs inside a scikit-learn `Pipeline`, fitted on the training data only.
""")
