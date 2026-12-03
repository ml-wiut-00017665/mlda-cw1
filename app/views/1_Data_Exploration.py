"""Page 1: interactive dashboard for exploring the dataset (notebook Section 2)."""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils import BLUE, ORANGE, chart, codes, load_labelled, page_header

page_header("📊", "Data Exploration",
            "Interactive dashboard of the <b>92,513 full-time employees</b>. Use the filters in the sidebar - every number "
            "and chart on this page updates. Hover over a chart to see exact values.")

df = load_labelled()
st.caption("Wages on this page are as reported in the survey (WAGP), before the 1.5% inflation adjustment and the removal "
           "of impossible wages described on the Preprocessing page.")

# --- Sidebar filters ---------------------------------------------------------------
st.sidebar.header("Filters")
sexes = st.sidebar.multiselect("Sex", ["Male", "Female"], default=["Male", "Female"])
education = st.sidebar.multiselect("Education", codes.EDU_LEVELS, default=codes.EDU_LEVELS)
occupations = sorted(df["occupation"].dropna().unique())
chosen_occ = st.sidebar.multiselect("Occupation group", occupations, default=occupations)
age_range = st.sidebar.slider("Age", 18, 64, (18, 64))

view = df[
    df["sex"].isin(sexes)
    & df["education"].isin(education)
    & df["occupation"].isin(chosen_occ)
    & df["AGEP"].between(age_range[0], age_range[1])
]
if len(view) == 0:
    st.warning("No people match these filters - please widen the selection.")
    st.stop()

# --- Key figures ---------------------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("People", f"{len(view):,}")
col2.metric("Median wage", f"${view['WAGP'].median():,.0f}")
col3.metric("Mean wage", f"${view['WAGP'].mean():,.0f}")
col4.metric("Women", f"{(view['sex'] == 'Female').mean():.0%}")

tabs = st.tabs(["📈 Wage distribution", "👥 Wages by group", "🎂 Age & hours", "⚖️ Pay gap", "🔗 Correlations", "📋 Data"])

# --- Tab 1: distribution of the target ---------------------------------------------------
with tabs[0]:
    log_scale = st.toggle("Show log(wage) instead of wage", value=False)
    plot_df = pd.DataFrame({"value": np.log(view["WAGP"]) if log_scale else view["WAGP"] / 1000})
    fig = px.histogram(plot_df, x="value", nbins=80, color_discrete_sequence=[BLUE],
                       labels={"value": "log(wage)" if log_scale else "Annual wage, $ thousand"},
                       title=f"Skewness: {plot_df['value'].skew():.2f}")
    if not log_scale:
        fig.add_vline(x=view["WAGP"].median() / 1000, line_dash="dash", line_color="black",
                      annotation_text=f"median ${view['WAGP'].median() / 1000:,.0f}k")
        fig.add_vline(x=view["WAGP"].mean() / 1000, line_dash="dot", line_color=ORANGE,
                      annotation_text=f"mean ${view['WAGP'].mean() / 1000:,.0f}k", annotation_position="bottom right")
    chart(fig)
    with st.expander("How to read this chart"):
        st.markdown("Raw wages have a long right tail (mean > median, skewness ≈ 4). The log transformation makes the "
                    "distribution almost symmetric - this is why the models predict **log(wage)**. The bar at $601k is "
                    "the Census **top-code** (the highest wages are capped for anonymity).")

# --- Tab 2: wages by a chosen group --------------------------------------------------------
with tabs[1]:
    group_options = {"Education": "education", "Occupation group": "occupation", "Industry": "industry",
                     "Employer type": "employer", "Degree field": "degree_field", "Sex": "sex",
                     "Race / ethnicity": "race_eth", "Marital status": "marital"}
    group_label = st.selectbox("Compare wages by", list(group_options))
    group_col = group_options[group_label]
    groups = view[group_col].astype(str)
    order = view.groupby(groups)["WAGP"].median().sort_values().index.tolist()   # sort groups by median wage
    fig = px.box(pd.DataFrame({group_label: groups, "Annual wage ($)": view["WAGP"]}),
                 x="Annual wage ($)", y=group_label, orientation="h", points=False, log_x=True,
                 category_orders={group_label: order}, color_discrete_sequence=[BLUE],
                 title=f"Wage distribution by {group_label.lower()} (log scale)")
    chart(fig, height=max(380, 28 * len(order)))
    summary = view.groupby(groups)["WAGP"].agg(people="count", median_wage="median").sort_values("median_wage", ascending=False)
    st.dataframe(summary.style.format({"people": "{:,}", "median_wage": "${:,.0f}"}))

# --- Tab 3: age and hours ---------------------------------------------------------------------
with tabs[2]:
    left, right = st.columns(2)
    with left:
        by_age = view.groupby(["AGEP", "sex"])["WAGP"].median().reset_index()
        fig = px.line(by_age, x="AGEP", y="WAGP", color="sex", color_discrete_map={"Male": BLUE, "Female": ORANGE},
                      labels={"AGEP": "Age", "WAGP": "Median wage ($)", "sex": ""},
                      title="Wages rise until the mid-30s, then flatten")
        chart(fig)
    with right:
        bands = pd.cut(view["WKHP"], [34, 39, 40, 44, 49, 54, 59, 99],
                       labels=["35-39", "40", "41-44", "45-49", "50-54", "55-59", "60+"])
        by_hours = view.groupby(bands, observed=True)["WAGP"].median().reset_index()
        by_hours["WKHP"] = by_hours["WKHP"].astype(str)
        fig = px.bar(by_hours, x="WKHP", y="WAGP", text_auto=",.0f", color_discrete_sequence=[BLUE],
                     labels={"WKHP": "Usual hours per week", "WAGP": "Median wage ($)"},
                     title="Longer hours, higher pay")
        chart(fig)

# --- Tab 4: pay gap ---------------------------------------------------------------------------
with tabs[3]:
    gap = view.groupby(["education", "sex"], observed=True)["WAGP"].median().reset_index()
    fig = px.bar(gap, x="education", y="WAGP", color="sex", barmode="group",
                 color_discrete_map={"Male": BLUE, "Female": ORANGE}, category_orders={"education": codes.EDU_LEVELS},
                 labels={"education": "", "WAGP": "Median wage ($)", "sex": ""},
                 title="Median wage by education and sex")
    chart(fig)
    ratio = gap.pivot(index="education", columns="sex", values="WAGP")
    if {"Male", "Female"} <= set(ratio.columns):
        ratio["Women's wage as % of men's"] = ratio["Female"] / ratio["Male"] * 100
        st.dataframe(ratio.style.format({"Male": "${:,.0f}", "Female": "${:,.0f}",
                                         "Women's wage as % of men's": "{:.0f}%"}))
    st.caption("Women earn less than men at every education level. Part of this gap is explained by different "
               "occupations and hours; the rest is examined in Model Evaluation → Fairness.")

# --- Tab 5: correlation matrix ------------------------------------------------------------------
with tabs[4]:
    method = st.radio("Correlation method", ["spearman", "pearson"], horizontal=True)
    corr = view.assign(log_wage=np.log(view["WAGP"]))[["log_wage", "SCHL", "AGEP", "WKHP", "WKWN", "JWMNP"]].corr(method=method)
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                    title=f"{method.capitalize()} correlation matrix")
    chart(fig, height=480)
    st.caption("SCHL = education level, AGEP = age, WKHP = hours per week, WKWN = weeks worked, JWMNP = commute minutes. "
               "Spearman is recommended for the ordinal education variable and is robust to outliers.")

# --- Tab 6: data and summary statistics ----------------------------------------------------------
with tabs[5]:
    st.subheader("Summary statistics")
    stats = view[["WAGP", "AGEP", "WKHP", "WKWN", "JWMNP"]].describe().T
    stats["variance"] = view[["WAGP", "AGEP", "WKHP", "WKWN", "JWMNP"]].var()
    stats["skewness"] = view[["WAGP", "AGEP", "WKHP", "WKWN", "JWMNP"]].skew()
    st.dataframe(stats.style.format("{:,.2f}"))
    st.subheader("First 100 rows")
    st.dataframe(view[["AGEP", "sex", "education", "degree_field", "occupation", "industry", "employer",
                       "WKHP", "WKWN", "WAGP"]].head(100))
