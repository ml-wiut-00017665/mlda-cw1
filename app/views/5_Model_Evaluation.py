"""Page 5: model comparison and evaluation results (notebook Sections 4.8 and 5)."""

import numpy as np
import plotly.express as px
import streamlit as st

from utils import BLUE, CAT_DEMO, FEATURE_NAMES, ORANGE, chart, final_model_name, load_result, page_header

page_header("📈", "Model Evaluation",
            "Results from the notebook: all models were tuned with 5-fold cross-validation and evaluated <b>once</b> "
            "on the held-out test set (17,788 people).")

cv = load_result("cv_results")
test = load_result("test_results")
fit = load_result("fit_check")
best = final_model_name()      # chosen by cross-validation, before looking at the test set
METRIC_FORMAT = {"MAE (log)": "{:.4f}", "RMSE (log)": "{:.4f}", "R²": "{:.3f}", "MAE ($)": "${:,.0f}",
                 "Median % error": "{:.1f}%"}

col1, col2, col3, col4 = st.columns(4)
col1.metric("Final model", best)
col2.metric("Test R²", f"{test.loc[best, 'R²']:.3f}")
col3.metric("Mean absolute error", f"${test.loc[best, 'MAE ($)']:,.0f}")
col4.metric("Typical error", f"±{test.loc[best, 'Median % error']:.1f}%")

tabs = st.tabs(["🏆 Model comparison", "🎯 Overfitting check", "🔍 Error analysis", "🧩 Feature importance", "⚖️ Fairness"])

# --- Tab 1: comparison ---------------------------------------------------------------------------------
with tabs[0]:
    order = test.sort_values("R²").reset_index(names="Model")
    order["type"] = np.where(order["Model"] == best, "Final model", "Other models")
    fig = px.bar(order, x="R²", y="Model", orientation="h", text_auto=".3f", color="type",
                 color_discrete_map={"Final model": ORANGE, "Other models": BLUE},
                 labels={"type": ""}, title="Test R² (higher is better)")
    chart(fig)
    st.markdown("**Test set results**")
    st.dataframe(test.style.format(METRIC_FORMAT))
    st.markdown("**Cross-validation results** (used to choose the final model before looking at the test set)")
    st.dataframe(cv.style.format("{:.4f}"))
    if test.index[0] != best:
        st.caption(f"{test.index[0]} is marginally better on the test set, but the final model stays {best}: choosing by the "
                   "test score would turn the test set into a validation set and make the reported error over-optimistic.")
    with st.expander("What do the metrics mean?"):
        st.markdown("""
* **MAE** - average size of the error; **RMSE** - like MAE but large errors count more; **R²** - share of the variation
  explained (0 = no better than predicting the average, 1 = perfect). These are computed on log(wage).
* **MAE ($)** and **median % error** convert the predictions back to dollars: for a typical person the prediction is within
  this percentage of the true wage.
""")

# --- Tab 2: overfitting ------------------------------------------------------------------------------------
with tabs[1]:
    long = fit.drop(index="Baseline (mean)", errors="ignore")[["Train R²", "Test R²"]].reset_index(names="Model")
    long = long.melt(id_vars="Model", var_name="Set", value_name="R²")
    fig = px.bar(long, x="Model", y="R²", color="Set", barmode="group", text_auto=".2f",
                 color_discrete_map={"Train R²": BLUE, "Test R²": ORANGE},
                 title="Train vs test R² - a large gap between the bars means overfitting")
    chart(fig, height=420)
    st.dataframe(fit.style.format("{:.3f}"))
    st.markdown("""
* **Linear Regression** has almost no gap - a simple model cannot memorise the data.
* **KNN** and the deep **Random Forest** fit the training data almost perfectly (each training person is their own nearest
  neighbour / sits in a pure leaf), so a large gap is expected - what matters is that their test score is still good.
* **XGBoost** (limited depth, L1/L2 regularisation) and the **neural network** (L2 + early stopping) have much smaller gaps.
""")

# --- Tab 3: error analysis -----------------------------------------------------------------------------------
with tabs[2]:
    points = load_result("test_predictions_sample", index_col=None)
    points.columns = ["Actual wage ($)", "Predicted wage ($)"]
    left, right = st.columns(2)
    with left:
        fig = px.scatter(points, x="Actual wage ($)", y="Predicted wage ($)", log_x=True, log_y=True, opacity=0.35,
                         color_discrete_sequence=[BLUE], title=f"{best}: actual vs predicted (3,000 test people)")
        fig.add_scatter(x=[1_000, 700_000], y=[1_000, 700_000], mode="lines", line=dict(color=ORANGE, width=2),
                        name="perfect prediction")
        fig.update_xaxes(dtick=1)      # log axes: one tick per power of ten (1k, 10k, 100k)
        fig.update_yaxes(dtick=1)
        chart(fig, height=420)
    with right:
        deciles = load_result("error_by_decile").reset_index()
        deciles["direction"] = np.where(deciles["median_error_pct"] > 0, "over-predicted", "under-predicted")
        fig = px.bar(deciles, x="wage decile", y="median_error_pct", color="direction", text_auto=".0f",
                     color_discrete_map={"over-predicted": ORANGE, "under-predicted": BLUE},
                     labels={"median_error_pct": "Median error (%)", "wage decile": "Actual wage decile (D1 = lowest)",
                             "direction": ""},
                     title="Error by wage level: regression to the mean")
        chart(fig, height=420)
    occ = load_result("error_by_occupation").reset_index()
    lowest, highest = ", ".join(occ["occupation"][:3]), ", ".join(occ["occupation"][-3:])
    fig = px.bar(occ, x="median_abs_error_pct", y="occupation", orientation="h", text_auto=".0f",
                 color_discrete_sequence=[BLUE],
                 labels={"median_abs_error_pct": "Median absolute error (%)", "occupation": ""},
                 title="Typical error by occupation group")
    chart(fig, height=650)
    st.markdown(f"""
**Hypotheses:**
* The model **over-predicts low wages and under-predicts high wages** (regression to the mean): it knows the job and qualifications,
  but not who will be the exceptional earner within a profile (employer, performance, bonuses, part-year work), so it predicts
  close to the typical wage for that profile.
* Errors are **smallest** for {lowest} and **largest** for {highest}. Hypothesis: where pay is **standardised** (salary scales,
  fixed rates) the model is more accurate; where pay depends on **commissions, tips, bonuses or seasonal work**, the error is larger.
* The vertical column on the scatter plot is the Census **top-code** ($601k): the true wage is even higher and cannot be predicted.
""")

# --- Tab 4: feature importance ----------------------------------------------------------------------------------
with tabs[3]:
    imp = load_result("importance").reset_index(names="feature")
    imp["type"] = np.where(imp["feature"].isin(CAT_DEMO), "demographic", "job & qualifications")
    top_features = ", ".join(FEATURE_NAMES[f] for f in imp["feature"][:4])
    top_demographic = FEATURE_NAMES[imp.loc[imp["type"] == "demographic", "feature"].iloc[0]]
    fig = px.bar(imp.sort_values("importance"), x="importance", y="feature", orientation="h", color="type",
                 color_discrete_map={"demographic": ORANGE, "job & qualifications": BLUE},
                 labels={"importance": "Increase in MAE (log-wage) when the feature is shuffled", "feature": "", "type": ""},
                 title=f"Permutation importance ({best}, test set)")
    chart(fig, height=520)
    st.markdown(f"The model relies most on **{top_features}**; among demographics, **{top_demographic}** matters most. "
                "A feature with importance close to zero adds little once the other features are known.")

# --- Tab 5: fairness -----------------------------------------------------------------------------------------------
with tabs[4]:
    comparison = load_result("full_vs_job_only")
    st.markdown("**Accuracy with and without demographic features**")
    st.dataframe(comparison.style.format(METRIC_FORMAT))
    fairness = load_result("fairness", index_col=None)
    left, right = st.columns([1, 2])
    for column, group_type, title in [(left, "sex", "By sex"), (right, "race_eth", "By race / ethnicity")]:
        table = fairness[fairness["group type"] == group_type]
        fig = px.bar(table, x="group", y="median error (%)", color="model", barmode="group", text_auto=".1f",
                     color_discrete_map={"Full (with demographics)": BLUE, "Job-only": ORANGE},
                     labels={"group": "", "model": ""}, title=f"Median error {title.lower()}")
        fig.add_hline(y=0, line_color="black", line_width=1)
        with column:
            chart(fig, height=400)
    st.markdown("""
**Median error > 0** means the model typically over-predicts that group's wages.

* The **job-only** model pays everyone "for the job", so it **over-predicts women's wages and under-predicts men's**:
  part of the real pay gap is not explained by occupation, industry, education or hours.
* The **full** model has learned the real differences, so its errors by sex are close to zero and the largest errors by
  race/ethnicity shrink - it reproduces the pay gap that exists in the 2024 data.
* **Use:** the full model *describes* the market (e.g. for a pay-equity audit); the job-only model is the fair choice for
  *setting* salaries (benchmarking). The difference between them estimates the **unexplained pay gap**.
""")
