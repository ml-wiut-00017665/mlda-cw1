"""Entry point of the Streamlit app. Run with:  streamlit run app/Home.py

This file sets the page style and the navigation menu; the content of each page is in app/views/.
"""

import streamlit as st

from utils import apply_style, sidebar_about

st.set_page_config(page_title="Texas Wage Predictor", page_icon="💼", layout="wide")
apply_style()

# Menu in the sidebar, grouped by the steps of the ML project
pages = {
    "Overview": [
        st.Page("views/0_Home.py", title="Home", icon=":material/home:", default=True),
    ],
    "Data": [
        st.Page("views/1_Data_Exploration.py", title="Data Exploration", icon=":material/query_stats:"),
        st.Page("views/2_Preprocessing.py", title="Preprocessing", icon=":material/cleaning_services:"),
    ],
    "Models": [
        st.Page("views/3_Model_Training.py", title="Model Training", icon=":material/model_training:"),
        st.Page("views/4_Predict_Wage.py", title="Predict Wage", icon=":material/payments:"),
        st.Page("views/5_Model_Evaluation.py", title="Model Evaluation", icon=":material/leaderboard:"),
    ],
}
navigation = st.navigation(pages)
sidebar_about()
navigation.run()
