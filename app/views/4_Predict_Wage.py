"""Page 4: predict the wage of a new person with the final model (inference) and explore "what-if" scenarios."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import (BLUE, FEATURES, GREY, JOB_FEATURES, NAVY, ORANGE, card, chart, codes, dollars, load_model,
                   load_prepared, load_result, page_header, predict_wage)

page_header("🔮", "Predict a Wage",
            "Describe a full-time employee in Texas and the final model estimates their annual wage (2024 dollars).")

use_demo = st.toggle("Include demographic characteristics (full model)", value=True,
                     help="On: the full model also uses sex, race/ethnicity, nativity, disability and military service. "
                          "Off: the job-only model uses job and qualifications only (salary benchmarking).")
model = load_model("full" if use_demo else "job_only")
features = FEATURES if use_demo else JOB_FEATURES

# Options for the drop-down lists (from the decoding tables)
occupations = sorted({label for _, _, label in codes.OCCP_GROUPS if label != "Military"})
industries = sorted({label for _, _, label in codes.INDP_SECTORS if label != "Military"})
employers = [codes.COW[c] for c in [1, 2, 3, 4, 5]]
education_codes = list(range(15, 25))                                    # Grade 12 (no diploma) ... Doctorate
english_options = {"Only English": 0, "Very well": 1, "Well": 2, "Not well": 3, "Not at all": 4}
race_options = ["White (non-Hisp.)", "Hispanic", "Black (non-Hisp.)", "Asian (non-Hisp.)", "Other (non-Hisp.)"]

# --- Input form -------------------------------------------------------------------------------------
with st.form("profile"):
    st.markdown("**Job and qualifications**")
    c1, c2, c3 = st.columns(3)
    age = c1.slider("Age", 18, 64, 35)
    schl = c1.selectbox("Highest education", education_codes, index=education_codes.index(21),
                        format_func=lambda code: codes.SCHL[code])
    field = c1.selectbox("Field of bachelor's degree", [f for f in codes.DEGREE_FIELD_OPTIONS if f != "No degree"],
                         index=4, help="Ignored if the education level is below a bachelor's degree.")
    occupation = c2.selectbox("Occupation group", occupations, index=occupations.index("Business operations"))
    industry = c2.selectbox("Industry", industries, index=industries.index("Professional & admin services"))
    employer = c2.selectbox("Employer type", employers)
    hours = c3.slider("Usual hours worked per week", 35, 80, 40)
    weeks = c3.slider("Weeks worked in the last 12 months", 1, 52, 52)
    work_from_home = c3.checkbox("Works from home", value=False)
    commute = c3.slider("Commute time (minutes, one way)", 0, 120, 25, help="Set to 0 automatically if working from home.")
    c4, c5 = st.columns(2)
    english = c4.selectbox("English (if another language is spoken at home)", list(english_options))
    marital = c5.selectbox("Marital status", list(codes.MAR.values()))

    if use_demo:
        st.markdown("**Demographic characteristics**")
        d1, d2, d3, d4, d5 = st.columns(5)
        sex = d1.selectbox("Sex", ["Male", "Female"])
        race = d2.selectbox("Race / ethnicity", race_options)
        nativity = d3.selectbox("Place of birth", ["US-born", "Foreign-born"])
        disability = d4.selectbox("Disability", ["No disability", "With disability"])
        military = d5.selectbox("Military service", ["Never served", "Veteran", "Reserve/Guard training only"])
    else:
        sex, race, nativity, disability, military = "Male", "White (non-Hisp.)", "US-born", "No disability", "Never served"
    submitted = st.form_submit_button("🔮 Predict wage", type="primary")

if not submitted:
    st.info("Fill in the profile and press **Predict wage**.")
    st.stop()

profile = {
    "AGEP": age, "SCHL": schl, "WKHP": hours, "WKWN": weeks, "JWMNP": 0 if work_from_home else commute,
    "ENG": english_options[english], "work_from_home": int(work_from_home),
    "occupation": occupation, "industry": industry, "employer": employer, "marital": marital,
    "degree_field": field, "sex": sex, "race_eth": race, "nativity": nativity, "disability": disability,
    "military": military,
}
wage = predict_wage(model, profile, features)


def changed(column, value):
    """Copy of the profile with one characteristic changed (for the comparisons and what-if charts)."""
    new_profile = profile.copy()
    new_profile[column] = value
    return new_profile


model_name = "Full (with demographics)" if use_demo else "Job-only"
typical_error = load_result("full_vs_job_only").loc[model_name, "Median % error"] / 100   # test-set error of this model
all_wages = load_prepared()["wage"]
percentile = (all_wages < wage).mean() * 100

# --- Result: big card + gauge ----------------------------------------------------------------------
left, right = st.columns([1.3, 1])
with left:
    model_label = "full model (with demographics)" if use_demo else "job-only model"
    st.markdown(f'<div class="result"><div class="result-label">Estimated annual wage · {model_label}</div>'
                f'<div class="result-value">{dollars(wage)}</div>'
                f'<div class="result-range">Typical range {dollars(wage * (1 - typical_error))} – '
                f'{dollars(wage * (1 + typical_error))} (± {typical_error:.1%}, the median error on the test set)</div></div>',
                unsafe_allow_html=True)
    cards = [card("Per hour", dollars(wage / (hours * weeks)), f"{hours} h × {weeks} weeks"),
             card("Per month", dollars(wage / 12), "annual wage / 12")]
    if use_demo:
        other = "Female" if sex == "Male" else "Male"
        job_wage = predict_wage(load_model("job_only"), profile, JOB_FEATURES)
        other_wage = predict_wage(model, changed("sex", other), features)
        cards += [card("Job-only model", dollars(job_wage), "same job, no demographic features"),
                  card(f"Same person, {other.lower()}", dollars(other_wage), f"{other_wage / wage - 1:+.1%} vs this profile")]
    else:
        cards += [card("Model", "Job-only", "job & qualifications only - for salary benchmarking")]
    st.markdown(f'<div class="row">{"".join(cards)}</div>', unsafe_allow_html=True)

with right:
    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=percentile, number=dict(suffix="%", font=dict(size=44, color=NAVY)),
        title=dict(text="Higher than this share of<br>Texas full-time employees", font=dict(size=15, color="#475569")),
        gauge=dict(axis=dict(range=[0, 100], ticksuffix="%"), bar=dict(color=ORANGE, thickness=0.3),
                   steps=[dict(range=[0, 25], color="#eef4fd"), dict(range=[25, 50], color="#dbe8fb"),
                          dict(range=[50, 75], color="#c3d9f7"), dict(range=[75, 100], color="#a5c5f2")]),
    ))
    chart(gauge, height=300)

if use_demo:
    st.caption("The **job-only** model estimates what the job is worth (salary benchmarking). The **full** model also "
               "reflects real differences between groups in the 2024 data - including the pay gap - so it describes the "
               "market as it is, not as it should be.")

hist_df = pd.DataFrame({"Annual wage ($)": all_wages.clip(upper=300_000)})
fig = px.histogram(hist_df, x="Annual wage ($)", nbins=80, color_discrete_sequence=[GREY],
                   title="Where this prediction sits among all full-time employees (wages above $300k shown at $300k)")
fig.add_vline(x=wage, line_color=ORANGE, line_width=3, annotation_text=f"${wage:,.0f}")
chart(fig, height=320)

# --- What-if analysis ---------------------------------------------------------------------------------------
st.subheader("What if...?")
st.markdown("The same person with **one characteristic changed** - this shows what the model has learned.")
tabs = st.tabs(["🎓 Education", "🎂 Age", "⏱️ Hours"])

with tabs[0]:
    rows = [{"Education": codes.SCHL[code], "Predicted wage ($)": predict_wage(model, changed("SCHL", code), features)}
            for code in [16, 19, 20, 21, 22, 23, 24]]
    fig = px.bar(pd.DataFrame(rows), x="Education", y="Predicted wage ($)", color_discrete_sequence=[BLUE],
                 title="Predicted wage by education level")
    fig.update_traces(texttemplate="$%{y:,.0f}", textposition="outside")
    chart(fig, height=420)

with tabs[1]:
    rows = [{"Age": a, "Predicted wage ($)": predict_wage(model, changed("AGEP", a), features)} for a in range(18, 65)]
    fig = px.line(pd.DataFrame(rows), x="Age", y="Predicted wage ($)", color_discrete_sequence=[BLUE],
                  title="Predicted wage by age")
    fig.add_vline(x=age, line_dash="dash", line_color=ORANGE)
    chart(fig)

with tabs[2]:
    rows = [{"Hours per week": h, "Predicted wage ($)": predict_wage(model, changed("WKHP", h), features)}
            for h in range(35, 81, 5)]
    fig = px.line(pd.DataFrame(rows), x="Hours per week", y="Predicted wage ($)", markers=True,
                  color_discrete_sequence=[BLUE], title="Predicted wage by usual hours per week")
    chart(fig)

st.caption("The model cannot see the employer, specific skills or experience in the role, which is why individual "
           "wages vary around the estimate.")
