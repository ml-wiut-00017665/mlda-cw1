"""Page 3: train a model interactively and evaluate it on the test set (notebook Section 4)."""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from utils import (BLUE, CAT_DEMO, CAT_JOB, FEATURES, JOB_FEATURES, ORANGE, RANDOM_STATE, TARGET,
                   chart, final_model_name, load_result, make_preprocessor, page_header, train_test_data)

page_header("🏋️", "Model Training",
            "Choose a model and its hyperparameters, train it on a sample of the training data and see how it performs on the "
            "<b>test set</b>. Sensible starting values are pre-selected (the tuned values are in notebook Section 4) - "
            "try changing them to see under- and overfitting.")

train_df, test_df = train_test_data()

# --- Choose features, model and hyperparameters ---------------------------------------------------
left, right = st.columns([1, 2])
with left.container(border=True):
    use_demo = st.toggle("Include demographic features", value=True,
                         help="Sex, race/ethnicity, nativity, disability and military service.")
    features = FEATURES if use_demo else JOB_FEATURES
    categorical = CAT_JOB + CAT_DEMO if use_demo else CAT_JOB
    model_name = st.selectbox("Model", ["XGBoost", "Random Forest", "KNN", "Neural network (MLP)", "Linear Regression"])
    sample_size = st.slider("Training sample size (rows)", 5_000, 70_000, 20_000, 5_000,
                            help="Smaller samples train faster; the notebook's final model uses the full training set.")

with right.container(border=True):
    st.markdown(f"**Hyperparameters - {model_name}**")
    if model_name == "XGBoost":
        c1, c2 = st.columns(2)
        learning_rate = c1.select_slider("learning_rate", [0.01, 0.03, 0.05, 0.1, 0.2, 0.3], value=0.1)
        n_estimators = c2.slider("n_estimators (trees)", 50, 600, 200, 50)
        max_depth = c1.slider("max_depth", 2, 8, 5)
        reg_lambda = c2.select_slider("reg_lambda (L2)", [0, 1, 5, 10, 50], value=1)
        model = XGBRegressor(learning_rate=learning_rate, n_estimators=n_estimators, max_depth=max_depth,
                             reg_lambda=reg_lambda, random_state=RANDOM_STATE, n_jobs=-1)
    elif model_name == "Random Forest":
        c1, c2 = st.columns(2)
        n_estimators = c1.slider("n_estimators (trees)", 50, 300, 100, 50)
        max_depth = c2.select_slider("max_depth", [5, 10, 20, None], value=20)
        min_samples_leaf = c1.slider("min_samples_leaf", 1, 20, 1)
        model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                      max_features="sqrt", random_state=RANDOM_STATE, n_jobs=-1)
    elif model_name == "KNN":
        c1, c2 = st.columns(2)
        n_neighbors = c1.slider("n_neighbors (k)", 1, 100, 30)
        weights = c2.radio("weights", ["distance", "uniform"], horizontal=True)
        metric = c2.radio("metric", ["manhattan", "euclidean"], horizontal=True)
        model = KNeighborsRegressor(n_neighbors=n_neighbors, weights=weights, metric=metric)
        st.caption("KNN is slow to predict (it compares every test person with every training person) - "
                   "training can take up to a minute.")
    elif model_name == "Neural network (MLP)":
        c1, c2 = st.columns(2)
        layers = c1.selectbox("hidden_layer_sizes", ["(64,)", "(128, 64)", "(32,)"])
        alpha = c2.select_slider("alpha (L2 regularisation)", [0.0001, 0.001, 0.01, 0.1], value=0.0001)
        hidden = {"(64,)": (64,), "(128, 64)": (128, 64), "(32,)": (32,)}[layers]
        model = MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha, activation="relu", solver="adam",
                             early_stopping=True, max_iter=300, random_state=RANDOM_STATE)
    else:
        st.info("Linear Regression has no hyperparameters to tune.")
        model = LinearRegression()

# --- Train and evaluate ------------------------------------------------------------------------------
if st.button("🚀 Train model", type="primary"):
    sample = train_df.sample(sample_size, random_state=RANDOM_STATE)
    pipeline = Pipeline([("prep", make_preprocessor(categorical)), ("model", model)])

    with st.spinner(f"Training {model_name} on {sample_size:,} rows..."):
        pipeline.fit(sample[features], sample[TARGET])
        train_pred = pipeline.predict(sample[features])
        test_pred = pipeline.predict(test_df[features])

    train_r2 = r2_score(sample[TARGET], train_pred)
    test_r2 = r2_score(test_df[TARGET], test_pred)
    true_wage, pred_wage = np.exp(test_df[TARGET]), np.exp(test_pred)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Train R²", f"{train_r2:.3f}")
    col2.metric("Test R²", f"{test_r2:.3f}")
    col3.metric("Test MAE ($)", f"${mean_absolute_error(true_wage, pred_wage):,.0f}")
    col4.metric("Typical error", f"±{np.median(np.abs(pred_wage - true_wage) / true_wage) * 100:.1f}%")

    gap = train_r2 - test_r2
    if gap > 0.15:
        st.warning(f"Train R² is {gap:.2f} higher than test R² - the model is **overfitting** the training sample.")
    elif test_r2 < 0.45:
        st.warning("Both scores are low - the model may be **underfitting** (too simple or too strongly regularised).")
    else:
        st.success(f"Train and test R² are close (gap {gap:.2f}) - the model **generalises well**.")

    rows = np.random.RandomState(RANDOM_STATE).choice(len(test_df), 2000, replace=False)
    left, right = st.columns(2)
    with left:
        points = pd.DataFrame({"Actual wage ($)": true_wage.to_numpy()[rows], "Predicted wage ($)": pred_wage[rows]})
        fig = px.scatter(points, x="Actual wage ($)", y="Predicted wage ($)", log_x=True, log_y=True, opacity=0.35,
                         color_discrete_sequence=[BLUE], title="Actual vs predicted (2,000 test people)")
        fig.add_scatter(x=[1_000, 700_000], y=[1_000, 700_000], mode="lines", line=dict(color=ORANGE, width=2),
                        name="perfect prediction")
        fig.update_xaxes(dtick=1)      # log axes: one tick per power of ten (1k, 10k, 100k)
        fig.update_yaxes(dtick=1)
        chart(fig)
    with right:
        residuals = pd.DataFrame({"Residual (log-wage)": test_df[TARGET].to_numpy() - test_pred})
        fig = px.histogram(residuals, x="Residual (log-wage)", nbins=60, color_discrete_sequence=[BLUE],
                           title="Distribution of errors (centred at 0 = no bias)")
        fig.add_vline(x=0, line_color=ORANGE, line_width=2)
        chart(fig)

    final = load_result("test_results")
    best = final_model_name()
    st.caption(f"For comparison, the notebook's final model ({best}, tuned with cross-validation and trained on all "
               f"{len(train_df):,} rows with demographics) reaches a test R² of {final.loc[best, 'R²']:.3f}.")
else:
    st.info("Choose the settings above and press **Train model**.")
