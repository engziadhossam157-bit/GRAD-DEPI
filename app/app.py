"""AMR early prediction & antibiotic recommendation: research prototype dashboard.
Run locally:  streamlit run app/app.py"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ASSETS = Path(__file__).resolve().parent / "assets"
st.set_page_config(page_title="AMR antibiotic recommendation", page_icon="🩺", layout="wide")

CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1300px;}
.hero {padding: 1.6rem 1.8rem; border-radius: 16px; margin-bottom: 1rem; color: #FFFFFF;
       background: linear-gradient(135deg, #0F766E 0%, #115E59 55%, #134E4A 100%);}
.hero h1 {color: #FFFFFF; font-size: 2rem; font-weight: 700; margin: .5rem 0 .3rem 0; padding: 0;}
.hero p {margin: 0; font-size: 1.02rem; opacity: .92; max-width: 760px;}
.pill {display: inline-block; padding: .2rem .7rem; border-radius: 999px; font-size: .72rem; font-weight: 700;
       letter-spacing: .08em; background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35);}
.card {border: 1px solid #E2E8F0; border-radius: 14px; padding: 1.1rem 1.3rem; background: #FFFFFF;
       box-shadow: 0 1px 2px rgba(15,23,42,.05), 0 6px 16px rgba(15,23,42,.05); margin-bottom: 1rem;}
[data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
                          padding: .8rem 1rem; box-shadow: 0 1px 2px rgba(15,23,42,.05);}
[data-testid="stExpander"] {background: #FFFFFF; border-radius: 12px;}
.rec-ok {border-left: 6px solid #16A34A;}
.rec-none {border-left: 6px solid #DC2626;}
.label {font-size: .78rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; opacity: .65;}
.rec-name {font-size: 1.9rem; font-weight: 700; margin: .25rem 0 .4rem 0; line-height: 1.2;}
.chance {font-size: 2.3rem; font-weight: 700; margin-top: .6rem; line-height: 1;}
.chance span {font-size: .95rem; font-weight: 500; opacity: .7; margin-left: .5rem;}
.badge {display: inline-block; padding: .15rem .65rem; border-radius: 999px; font-size: .75rem; font-weight: 700;}
.b-access {background: #DCFCE7; color: #166534;}
.b-watch {background: #FEF3C7; color: #92400E;}
.b-reserve {background: #FEE2E2; color: #991B1B;}
.why {display: flex; justify-content: space-between; gap: 1rem; padding: .55rem 0;
      border-bottom: 1px solid rgba(127,127,127,.2); font-size: .95rem;}
.why:last-child {border-bottom: none;}
.up {color: #DC2626; font-weight: 600; white-space: nowrap;}
.down {color: #16A34A; font-weight: 600; white-space: nowrap;}
.small {font-size: .85rem; opacity: .75;}
.footer {margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid rgba(127,127,127,.25);
         font-size: .82rem; opacity: .7; text-align: center;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def load_assets():
    meta = json.load(open(ASSETS / "meta.json"))
    models = {ab: joblib.load(ASSETS / "models" / f"{ab.replace('/', '_').replace(' ', '_')}.joblib")
              for ab in meta["targets"]}
    return meta, models


@st.cache_data
def load_tables():
    return (pd.read_csv(ASSETS / "final_models.csv"), pd.read_csv(ASSETS / "resistance_by_year.csv"),
            pd.read_csv(ASSETS / "recommendation_results.csv"))


META, MODELS = load_assets()
FINAL, STATS, REC = load_tables()
FEATS, FILL, AWARE, LADDERS = META["features"], META["fill"], META["aware"], META["ladders"]


def options(prefix):
    summary = {"n", "min_time", "min_days"}
    return [f[len(prefix):] for f in FEATS if f.startswith(prefix) and f[len(prefix):] not in summary]


def label(value):
    return str(value).replace("_", " ")


def pretty(feature):
    rules = [("past_R_", "Earlier culture resistant to "), ("prior_abx_", "Earlier antibiotic class: "),
             ("prior_org_", "Earlier culture grew "), ("proc_", "Earlier procedure: "),
             ("sub_", "Earlier antibiotic subclass: "), ("hosp_ward_", "Ward: "),
             ("culture_description_", "Sample: "), ("ordering_mode_", "Ordered as: "),
             ("vit_median_", "Vital sign: "), ("lab_median_", "Lab value: ")]
    special = {"age_num": "Age", "gender": "Sex = male", "nursing_home_visit_culture": "Recent nursing home stay",
               "prior_abx_n": "Number of earlier antibiotic exposures", "past_R_n": "Number of earlier resistant results",
               "prior_abx_min_time": "Time since last antibiotic", "proc_min_time": "Time since last procedure",
               "prior_org_min_days": "Days since last positive culture", "adi_score": "Area deprivation index",
               "adi_missing": "Area deprivation index unknown", "has_vitals": "Vitals recorded",
               "has_labs": "Labs recorded"}
    if feature in special:
        return special[feature]
    for p, text in rules:
        if feature.startswith(p):
            return text + feature[len(p):].replace("_", " ")
    return feature.replace("_", " ")


def describe(feature, row):
    """Plain-language description of one feature with this patient's value."""
    raw = row.iloc[0]
    if feature == "gender":
        return f"Sex: {'male' if raw['gender'] == 1 else 'female'}"
    if feature == "age_num":
        return f"Age about {raw['age_num']:.0f}"
    for col in ["culture_description", "ordering_mode"]:
        if feature.startswith(col + "_"):
            level = feature[len(col) + 1:]
            text = "Sample" if col == "culture_description" else "Ordered as"
            return f"{text}: {level.lower()}" if raw[col] == level else f"{text}: not {level.lower()}"
    if feature in ("prior_abx_min_time", "proc_min_time", "prior_org_min_days"):
        if raw[feature] >= FILL[feature]:
            return pretty(feature) + ": none on record"
        return f"{pretty(feature)}: {raw[feature]:.0f} days"
    if feature in ("prior_abx_n", "past_R_n", "adi_score"):
        return f"{pretty(feature)}: {raw[feature]:.0f}"
    if feature in raw.index and set(np.unique([raw[feature]])) <= {0.0, 1.0}:
        return f"{pretty(feature)} = {'yes' if raw[feature] == 1 else 'no'}"
    return pretty(feature)


def explain(ab, row, top=5):
    """Top factors behind the predicted resistance for one patient (SHAP for trees, linear SHAP for LR)."""
    pipe = MODELS[ab].estimator.estimator
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    x = prep.transform(row)
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    if hasattr(model, "coef_"):
        contrib = model.coef_[0] * (x[0] - np.array(META["lr_means"][ab]))
    else:
        import shap
        sv = shap.TreeExplainer(model)(x)
        vals = sv.values[0]
        contrib = vals[:, 1] if vals.ndim == 2 else vals
    s = pd.Series(contrib, index=names)
    s = s[s.abs() > 1e-6]
    s = s.reindex(s.abs().sort_values(ascending=False).index).head(top)
    s.index = [describe(f, row) for f in s.index]
    return s


def aware_badge(group):
    return f'<span class="badge b-{str(group).lower()}">WHO AWaRe: {group}</span>'


def factor_rows(factors):
    return "".join(
        f'<div class="why"><span>{name}</span>'
        f'<span class="{"up" if v > 0 else "down"}">{"▲ raises" if v > 0 else "▼ lowers"} resistance risk</span></div>'
        for name, v in factors.items())


PROGRESS = st.column_config.ProgressColumn("Chance it works", min_value=0, max_value=100, format="%d%%")
SMALL = st.column_config.Column(width="small")

st.markdown(
    '<div class="hero"><span class="pill">RESEARCH PROTOTYPE</span>'
    "<h1>Antibiotic resistance prediction</h1>"
    "<p>Suggests which antibiotic is most likely to work from the moment the sample is taken, "
    "before the lab result arrives. Trained on Stanford ARMD data (2007-2024).</p></div>",
    unsafe_allow_html=True)

tab_patient, tab_stats, tab_model = st.tabs(["Recommendation", "Resistance statistics", "About the model"])

# ?example=1 in the URL pre-fills a demo patient (for presentations)
EX = st.query_params.get("example") == "1"
K = "ex" if EX else "std"
AGES = list(META["age_map"])

with st.sidebar:
    st.markdown("### Patient information")
    st.caption("Only what is known when the sample is taken.")
    b1, b2 = st.columns(2)
    if b1.button("Load example"):
        st.query_params["example"] = "1"
        st.rerun()
    if b2.button("Reset"):
        st.query_params.clear()
        st.rerun()

    with st.expander("Sample and patient", expanded=True):
        sample = st.selectbox("Sample type", ["URINE", "BLOOD", "RESPIRATORY"], key=f"sample_{K}")
        age_band = st.selectbox("Age band", AGES, index=AGES.index("75-84 years") if EX else 4, key=f"age_{K}")
        sex = st.radio("Sex", ["Female", "Male"], horizontal=True, key=f"sex_{K}")
        mode = st.selectbox("Ordered as", ["Outpatient", "Inpatient", "Unknown"], key=f"mode_{K}")
        wards = st.multiselect("Ward", ["ER", "ICU", "IP", "OP"], key=f"wards_{K}",
                               help="ER = emergency, IP = inpatient ward, OP = outpatient clinic")
        nursing = st.checkbox("Recent nursing home stay", key=f"nursing_{K}")

    with st.expander("Medical history", expanded=True):
        abx = st.multiselect("Antibiotic classes taken before", options("prior_abx_"), format_func=label,
                             default=["Fluoroquinolone", "Beta_Lactam"] if EX else [], key=f"abx_{K}")
        abx_n = st.number_input("Number of earlier antibiotic orders", 0, 300, 2 if EX else 1,
                                key=f"abx_n_{K}") if abx else 0
        abx_days = st.number_input("Days since the last antibiotic (0 = unknown)", 0, 5000, 30 if EX else 0,
                                   key=f"abx_days_{K}") if abx else 0
        past_r = st.multiselect("Earlier cultures were RESISTANT to", options("past_R_"), format_func=label,
                                default=["Nitrofurantoin", "Ciprofloxacin"] if EX else [], key=f"past_r_{K}")
        orgs = st.multiselect("Earlier cultures grew", options("prior_org_"), format_func=label,
                              default=["Escherichia"] if EX else [], key=f"orgs_{K}")
        org_days = st.number_input("Days since that culture (0 = unknown)", 0, 5000, 0,
                                   key=f"org_days_{K}") if orgs else 0
        procs = st.multiselect("Earlier procedures", options("proc_"), format_func=label, key=f"procs_{K}")

    with st.expander("Decision setting", expanded=True):
        threshold = st.select_slider("Required chance the drug works", [0.80, 0.85, 0.90], value=0.80,
                                     format_func=lambda v: f"{int(v * 100)}%", key=f"threshold_{K}")

row = {f: FILL.get(f, 0.0) for f in FEATS}
row.update({"culture_description": sample, "ordering_mode": mode, "age_num": META["age_map"][age_band],
            "gender": 1.0 if sex == "Male" else 0.0, "nursing_home_visit_culture": float(nursing),
            "has_vitals": 0.0, "has_labs": 0.0, "adi_missing": 1.0})
for w in wards:
    row[f"hosp_ward_{w}"] = 1.0
for a in abx:
    row[f"prior_abx_{a}"] = 1.0
TYPICAL = META["typical_days"]
row["prior_abx_n"] = float(abx_n)
if abx:
    row["prior_abx_min_time"] = float(abx_days or TYPICAL["prior_abx_min_time"])
for a in past_r:
    row[f"past_R_{a}"] = 1.0
row["past_R_n"] = float(len(past_r))
for o in orgs:
    row[f"prior_org_{o}"] = 1.0
if orgs:
    row["prior_org_min_days"] = float(org_days or TYPICAL["prior_org_min_days"])
for p in procs:
    row[f"proc_{p}"] = 1.0
if procs:
    row["proc_min_time"] = TYPICAL["proc_min_time"]
X = pd.DataFrame([row])[FEATS]

p_works = {ab: float(1 - m.predict_proba(X)[0, 1]) for ab, m in MODELS.items()}
ladder = LADDERS[sample]
choice = next((ab for ab in ladder if p_works[ab] >= threshold), None)

with tab_patient:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sample", sample.title())
    m2.metric("Age band", age_band.replace(" years", ""))
    m3.metric("Sex", sex)
    m4.metric("Required chance", f"{int(threshold * 100)}%")

    left, right = st.columns([6, 5], gap="large")
    with left:
        if choice:
            st.markdown(f'<div class="card rec-ok"><div class="label">Recommended antibiotic</div>'
                        f'<div class="rec-name">{choice}</div>{aware_badge(AWARE[choice])}'
                        f'<div class="chance">{p_works[choice]:.0%}<span>predicted chance it works</span></div></div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="card rec-none"><div class="label">No recommendation</div>'
                        f'<div class="rec-name">No drug reaches {threshold:.0%}</div>'
                        f'<div class="small">No drug on the {sample.lower()} list reaches the required chance. '
                        "Do not force a choice: consider specialist advice and wait for the culture result.</div></div>",
                        unsafe_allow_html=True)
        st.markdown("##### Candidate list for this sample type")
        st.caption("Rule: go down the list from narrow to broad and stop at the first drug whose predicted chance "
                   "of working reaches the chosen level.")
        table = pd.DataFrame({"Step": range(1, len(ladder) + 1), "Antibiotic": ladder,
                              "AWaRe": [AWARE[a] for a in ladder],
                              "Chance it works": [round(100 * p_works[a]) for a in ladder],
                              "Meets level": ["Yes" if p_works[a] >= threshold else "No" for a in ladder]})
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={"Chance it works": PROGRESS, "Step": SMALL, "AWaRe": SMALL, "Meets level": SMALL})
    with right:
        target = choice or ladder[0]
        factors = explain(target, X)
        why_body = (factor_rows(factors) if not factors.empty else
                    '<div class="small" style="margin-top:.5rem">No patient-specific factor stands out; the '
                    "prediction is close to the average for this sample type.</div>")
        st.markdown(f'<div class="card"><div class="label">Why: main factors for {target}</div>'
                    f'<div style="margin-top:.4rem">{why_body}</div></div>', unsafe_allow_html=True)
        if choice and ladder.index(choice) > 0:
            first = ladder[0]
            st.markdown(f'<div class="card"><div class="label">Why not {first}?</div>'
                        f'<div class="small" style="margin:.3rem 0 .5rem 0">Predicted chance it works is '
                        f"{p_works[first]:.0%}, below {threshold:.0%}.</div>"
                        + factor_rows(explain(first, X, 3)) + "</div>", unsafe_allow_html=True)
    with st.expander("All 28 antibiotics (read with care)"):
        st.caption("Each model learned only from cultures where the lab tested that drug. Drugs the lab tests on a "
                   "special group (for example Vancomycin on Gram-positive bacteria) can look better than they are. "
                   "That is why only the list above is used for the recommendation.")
        allt = pd.DataFrame({"Antibiotic": list(p_works), "AWaRe": [AWARE[a] for a in p_works],
                             "Chance it works": [round(100 * v) for v in p_works.values()]}
                            ).sort_values("Chance it works", ascending=False)
        st.dataframe(allt, hide_index=True, width="stretch", column_config={"Chance it works": PROGRESS})

with tab_stats:
    st.markdown("#### Share of tested cultures that were resistant, by year")
    c1, c2 = st.columns(2)
    s_type = c1.selectbox("Sample type ", ["URINE", "BLOOD", "RESPIRATORY"])
    drugs = sorted(STATS[STATS["sample"] == s_type].antibiotic.unique())
    pick = c2.multiselect("Antibiotics", drugs, default=[d for d in ["Ciprofloxacin", "Ceftriaxone",
                                                                     "Trimethoprim/Sulfamethoxazole"] if d in drugs])
    view = STATS[(STATS["sample"] == s_type) & STATS.antibiotic.isin(pick)]
    if view.empty:
        st.info("Select at least one antibiotic to draw the chart.")
    else:
        st.line_chart(view.assign(year=view.year.astype(str)).pivot(index="year", columns="antibiotic",
                                                                    values="resistant_pct"),
                      y_label="% resistant", x_label="year")
    st.caption("Only years with at least 100 tested cultures are shown.")

with tab_model:
    st.markdown("#### Final model per antibiotic")
    st.write(f"Chosen on validation AUROC (2020-2021), calibrated, and scored on the test years "
             f"{META['test_years']}.")
    st.dataframe(FINAL[["antibiotic", "model", "aware", "val_auroc", "test_auroc", "n_test"]],
                 hide_index=True, width="stretch",
                 column_config={"val_auroc": st.column_config.NumberColumn("Validation AUROC", format="%.3f"),
                                "test_auroc": st.column_config.NumberColumn("Test AUROC", format="%.3f"),
                                "n_test": st.column_config.NumberColumn("Test cultures")})
    st.markdown("#### Recommendation results on the test years")
    st.dataframe(REC.drop(columns=["most_common"]), hide_index=True, width="stretch")
    st.markdown("#### Limitations")
    st.markdown("- Trained on one US hospital system; a hospital in Egypt would need retraining on local data.\n"
                "- Success can only be checked when the lab tested the recommended drug.\n"
                "- Real empirical therapy for blood and lung infections often uses two drugs; this prototype "
                "recommends one.\n"
                "- The candidate lists follow WHO AWaRe and lab testing frequency and were not reviewed by a "
                "clinician.")

st.markdown('<div class="footer">AMR antibiotic recommendation · graduation project · research prototype, '
            "not for clinical use</div>", unsafe_allow_html=True)
