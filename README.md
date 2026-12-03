# Predicting Annual Wages of Full-Time Workers in Texas

Machine Learning and Data Analytics (6COSC017C) - Coursework 1, Student ID 00017665.

End-to-end regression project: predict the annual wage of a full-time employee in Texas from education,
occupation, industry, job characteristics and demographics, using the **ACS 2024 1-Year PUMS** person file
(U.S. Census Bureau, public domain).

**Deployed app:** https://texaswagepredictor.streamlit.app

## Project structure

```
mlda-cw1/
├── data/
│   ├── raw/            # psam_p48.csv (206 MB, not in Git - see "Data" below)
│   └── processed/      # acs_tx_2024_fulltime.csv - filtered working dataset
├── notebooks/
│   └── mlda_cw1.ipynb  # full analysis: load -> EDA -> preparation -> models -> evaluation
├── src/mlda_cw1/
│   └── codes.py        # decoding tables for the PUMS numeric codes
├── app/
│   ├── Home.py         # Streamlit entry point: page style and navigation menu
│   ├── utils.py        # shared data loading, preparation, chart style and cards
│   └── views/          # Home, Data Exploration, Preprocessing, Model Training, Predict Wage, Model Evaluation
├── .streamlit/
│   └── config.toml     # app colour theme
├── models/             # two saved models + result tables (created by the notebook)
├── pyproject.toml      # dependencies
├── uv.lock             # exact pinned versions (lock file)
└── requirements.txt    # same dependencies for pip / Streamlit Cloud
```

## Data

1. Download `csv_ptx.zip` from <https://www2.census.gov/programs-surveys/acs/data/pums/2024/1-Year/>.
2. Unzip it and place `psam_p48.csv` in `data/raw/`.

The notebook filters the raw file (292,272 people) to civilian full-time employees aged 18–64 (92,513 people) and saves
the result to `data/processed/`. If the raw file is missing, the notebook loads the processed file instead.

## Setup

Requires [uv](https://docs.astral.sh/uv/) (it installs the correct Python version automatically).

```bash
git clone <this repository's URL>
cd mlda-cw1
uv sync
```

Without uv: `python -m venv .venv`, activate it, then `pip install -r requirements.txt`.

## Run the notebook

Open `notebooks/mlda_cw1.ipynb` in VS Code or Jupyter, select the `.venv` kernel and run all cells
(about 10–20 minutes; hyperparameter tuning is the longest part).

Models compared (all tuned with 5-fold cross-validation on the training set): mean baseline, Linear Regression,
KNN, Random Forest, XGBoost and a neural network (MLP). The model with the best cross-validation score is the final
model. It is trained twice: with demographic features (**full model**) and without them (**job-only model**), to
compare accuracy and fairness.

The notebook saves to `models/`:

* `wage_model_full.pkl`, `wage_model_job_only.pkl` - the two final pipelines (preprocessing + model);
* result tables used by the app: `cv_results.csv`, `test_results.csv`, `fit_check.csv`, `importance.csv`,
  `error_by_decile.csv`, `error_by_occupation.csv`, `full_vs_job_only.csv`, `fairness.csv`, `test_predictions_sample.csv`.

## Run the Streamlit app

Run the notebook once first (it creates the files in `models/`), then:

```bash
uv run streamlit run app/Home.py
```

The app opens in the browser at http://localhost:8501. Pages:

1. **Data Exploration** - interactive dashboard with filters: distributions, wages by group, age and hours, pay gap, correlations.
2. **Preprocessing** - filtering funnel, interactive error threshold, missing values, feature engineering, train/test split.
3. **Model Training** - train Linear Regression, KNN, Random Forest, XGBoost or a neural network with chosen
   hyperparameters, with or without demographic features, and see test metrics and charts.
4. **Predict Wage** - enter a profile and get a wage estimate, with "what-if" charts and a full vs job-only comparison.
5. **Model Evaluation** - model comparison, overfitting check, error analysis, permutation importance and fairness.

All charts use Plotly (interactive: hover for exact values, zoom, download as PNG). If `streamlit run` fails on
Windows with a "trampoline" error, use `uv run python -m streamlit run app/Home.py`.

## Licence

MIT - see [LICENSE](LICENSE).
