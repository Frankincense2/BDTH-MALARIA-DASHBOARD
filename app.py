import json, io
import numpy as np, pandas as pd, joblib, plotly.express as px, plotly.graph_objects as go, streamlit as st
import bdth_pipeline as bp

st.set_page_config(page_title="BDTH Malaria Prescription Pattern Analysis", layout="wide")

@st.cache_data
def load_default():
    return pd.read_pickle("encounters_deid.pkl")

@st.cache_data
def load_results():
    return (pd.read_csv("metrics.csv"), pd.read_csv("per_class.csv"), pd.read_csv("importance.csv"),
            pd.read_csv("odds_ratios.csv", index_col=0), json.load(open("results.json")))

@st.cache_resource
def load_models():
    return joblib.load("models.joblib")

st.sidebar.title("Malaria Prescription Pattern Analysis")
st.sidebar.caption("Barau Dikko Teaching Hospital, Kaduna (2022-2025)")
page = st.sidebar.radio("Go to", ["1. Data upload & quality", "2. Patient profile", "3. Prescribing indicators",
                                  "4. Model results", "5. Important predictors", "6. Predict regimen", "7. Report"])

if "data" not in st.session_state:
    st.session_state["data"] = load_default(); st.session_state["source"] = "Bundled de-identified BDTH dataset"
metrics, perclass, imp, odds, res = load_results()
g = st.session_state["data"]

if page.startswith("1"):
    st.header("Data upload and quality")
    up = st.file_uploader("Upload a BDTH extract (Excel) to re-run the pre-processing", type=["xlsx", "csv"])
    if up is not None:
        raw = pd.read_excel(up) if up.name.endswith("xlsx") else pd.read_csv(up)
        need = ["encounter_nr", "pid", "encounter_date", "date_birth", "sex", "civil_status", "Name_of_Ward",
                "icd_10_codes", "non_icd_remarks", "prescribed_medications"]
        missing = [c for c in need if c not in raw.columns]
        if missing:
            st.error(f"File rejected. Missing required fields: {', '.join(missing)}")
        else:
            with st.spinner("Pre-processing..."):
                g = bp.prepare(raw)
            st.session_state["data"] = g; st.session_state["source"] = f"Uploaded file: {up.name}"
            st.session_state["raw_rows"] = len(raw); st.success("File validated and processed.")
    st.write("**Current data source:**", st.session_state["source"])
    c = st.columns(4)
    c[0].metric("Malaria encounters", f"{len(g):,}"); c[1].metric("Patients", f"{g['patient_code'].nunique():,}")
    c[2].metric("With recorded antimalarial", f"{int(g['has_antimalarial'].sum()):,}")
    c[3].metric("Invalid/missing age", int(g['age'].isna().sum()))
    st.dataframe(pd.DataFrame({"Missing values": g[["age", "sex", "civil", "service_point", "diagnosis_category"]].isna().sum()}))

elif page.startswith("2"):
    st.header("Patient and clinical profile")
    a, b = st.columns(2)
    for col, title, holder in [("age_group", "Age group", a), ("sex", "Sex", b), ("civil", "Civil status", a),
                               ("service_point", "Service point", b), ("diagnosis_category", "Diagnosis category", a)]:
        d = g[col].value_counts().reset_index(); d.columns = [title, "Encounters"]
        holder.plotly_chart(px.bar(d, x=title, y="Encounters", title=title), width="stretch")
    yr = g.groupby("year").size().reset_index(name="Encounters")
    b.plotly_chart(px.bar(yr, x="year", y="Encounters", title="Encounters by year"), width="stretch")
    st.subheader("Clinical characteristics")
    flags = {"Pregnancy": "pregnancy", "Sickle-cell crisis": "sickle_cell", "Peptic ulcer disease": "pud", "Hypertension": "hypertension",
             "Respiratory tract infection": "rti", "Gastroenteritis": "gastroenteritis", "Admitted (bed occupancy)": "inpatient",
             "Malaria parasite smear ordered": "mps", "Full blood count ordered": "fbc"}
    fl = pd.DataFrame({"Characteristic": list(flags), "% of encounters": [100 * g[c].astype(float).mean() for c in flags.values()]})
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(fl, x="% of encounters", y="Characteristic", orientation="h", title="Co-presenting conditions, admission and investigations"), width="stretch")
    c2.dataframe(fl.assign(**{"% of encounters": fl["% of encounters"].round(1)}), hide_index=True, width="stretch")

elif page.startswith("3"):
    st.header("Prescribing indicators (WHO/INRUD and malaria-specific)")
    ind = bp.indicators(g)
    cols = st.columns(4)
    for i, r in ind.iloc[1:5].iterrows():
        cols[i - 1].metric(r["Indicator"], f"{r['Value']:.1f}")
    st.dataframe(ind.assign(Value=ind["Value"].round(1)), width="stretch", hide_index=True)
    a = g[g["has_antimalarial"]]
    d = a["regimen"].value_counts().reset_index(); d.columns = ["Regimen class", "Encounters"]
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(d, x="Regimen class", y="Encounters", title="Antimalarial regimen classes"), width="stretch")
    t = a.groupby(["year", "regimen"]).size().reset_index(name="Encounters")
    c2.plotly_chart(px.line(t, x="year", y="Encounters", color="regimen", markers=True, title="Regimen use by year"), width="stretch")
    forms = pd.Series([x for l in a["am_forms"] for x in l]).value_counts().reset_index(); forms.columns = ["Dosage form", "Antimalarial items"]
    forms["%"] = (100 * forms["Antimalarial items"] / forms["Antimalarial items"].sum()).round(1)
    combo = a["combination"].value_counts().reset_index(); combo.columns = ["Regimen combination", "Encounters"]
    combo["%"] = (100 * combo["Encounters"] / combo["Encounters"].sum()).round(1)
    c3, c4 = st.columns(2)
    c3.plotly_chart(px.bar(forms, x="Dosage form", y="Antimalarial items", title="Dosage forms of antimalarial items"), width="stretch")
    c3.dataframe(forms, hide_index=True, width="stretch")
    c4.plotly_chart(px.bar(combo.head(8).iloc[::-1], x="Encounters", y="Regimen combination", orientation="h", title="Most common regimen combinations"), width="stretch")
    c4.dataframe(combo, hide_index=True, width="stretch")

elif page.startswith("4"):
    st.header("Model performance")
    st.caption(f"Classification set: {res['n_model']:,} encounters; train {res['n_train']:,} / test {res['n_test']:,} (split by patient).")
    sel = st.radio("Evaluation set", ["Hold-out test", "Temporal (2025)"], horizontal=True)
    m = metrics[metrics["Set"] == sel].drop(columns=["Set"]).round(3)
    st.dataframe(m, width="stretch", hide_index=True)
    model = st.selectbox("Model for confusion matrix / ROC", list(res["cms"].keys()), index=list(res["cms"].keys()).index(res["best"]))
    c1, c2 = st.columns(2)
    cm = np.array(res["cms"][model])
    c1.plotly_chart(px.imshow(cm, x=res["classes"], y=res["classes"], text_auto=True, color_continuous_scale="Blues",
                              labels=dict(x="Predicted", y="Actual"), title=f"Confusion matrix: {model}"), width="stretch")
    fig = go.Figure()
    for c, v in res["rocs"][model].items():
        fig.add_trace(go.Scatter(x=v["fpr"], y=v["tpr"], mode="lines", name=c))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"), name="Chance"))
    fig.update_layout(title=f"ROC curves (one-vs-rest): {model}", xaxis_title="False positive rate", yaxis_title="True positive rate")
    c2.plotly_chart(fig, width="stretch")
    st.dataframe(perclass[perclass["Model"] == model].round(3), hide_index=True)

elif page.startswith("5"):
    st.header("Factors associated with regimen choice")
    st.caption(f"Permutation importance on the hold-out test set for the best model ({res['best']}). Associations, not proof of clinical reasoning.")
    top = imp.head(15).iloc[::-1]
    st.plotly_chart(px.bar(top, x="Importance", y="Predictor", orientation="h", error_x="SD",
                           title="Fall in macro-F1 when the predictor is shuffled"), width="stretch")
    with st.expander("Logistic regression odds ratios (per feature, per class)"):
        st.dataframe(odds.round(2))

elif page.startswith("6"):
    st.header("Predict the likely antimalarial regimen class")
    st.caption("Decision-support illustration based on past BDTH prescribing; it does not replace clinical judgement or national guidelines.")
    models = load_models(); name = st.selectbox("Model", list(models.keys()), index=list(models.keys()).index(res["best"]))
    c = st.columns(3)
    age = c[0].number_input("Age (years)", 0.0, 110.0, 25.0)
    sex = c[0].selectbox("Sex", ["Female", "Male"])
    civil = c[0].selectbox("Civil status", ["Single", "Married", "Widowed/Divorced/Separated"])
    sp = c[1].selectbox("Service point", ["General outpatient", "Paediatric", "NHIS clinic", "Accident & Emergency", "Intermediate care / ICU", "Other"])
    dx = c[1].selectbox("Diagnosis category", ["Unspecified", "Suspected", "Uncomplicated", "Severe/complicated"])
    inpat = c[1].checkbox("Admitted (bed occupancy)")
    mps = c[2].checkbox("Malaria parasite smear ordered", True); fbc = c[2].checkbox("Full blood count ordered", True)
    ninv = c[2].number_input("Number of investigations ordered", 0, 30, 3)
    preg = c[2].checkbox("Pregnancy"); prior = c[0].number_input("Previous malaria encounters", 0, 50, 0)
    prev = c[1].selectbox("Previous regimen", ["None"] + bp.CLASSES)
    when = pd.Timestamp.today()
    ag = "<5" if age < 5 else "5-14" if age < 15 else "15-24" if age < 25 else "25-44" if age < 45 else "45-64" if age < 65 else "65+"
    row = pd.DataFrame([dict(age=age, n_investigations=ninv, prior_malaria_enc=prior, year=2025, month=when.month, quarter=(when.month - 1) // 3 + 1,
        dow=when.dayofweek, nhis=int(sp == "NHIS clinic"), inpatient=int(inpat), pregnancy=int(preg), sickle_cell=0, pud=0, hypertension=0, rti=0,
        gastroenteritis=0, mps=int(mps), fbc=int(fbc), age_group=ag, sex=sex, civil=civil, service_point=sp, diagnosis_category=dx,
        season="Wet" if 4 <= when.month <= 10 else "Dry", prev_regimen=prev)])[bp.FEATURES]
    if st.button("Predict"):
        mod = models[name]; pr = mod.predict_proba(row)[0]
        out = pd.DataFrame({"Regimen class": mod.classes_, "Probability": pr}).sort_values("Probability", ascending=False)
        st.success(f"Most likely regimen class: **{out.iloc[0]['Regimen class']}** ({out.iloc[0]['Probability']:.0%})")
        st.plotly_chart(px.bar(out, x="Probability", y="Regimen class", orientation="h", range_x=[0, 1]), width="stretch")

else:
    st.header("Report")
    ind = bp.indicators(g)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        ind.to_excel(xw, sheet_name="Indicators", index=False); metrics.to_excel(xw, sheet_name="Model performance", index=False)
        perclass.to_excel(xw, sheet_name="Per-class", index=False)
        a_ = g[g["has_antimalarial"]]
        pd.Series([x for l in a_["am_forms"] for x in l]).value_counts().rename_axis("Dosage form").reset_index(name="Items").to_excel(xw, sheet_name="Dosage forms", index=False)
        a_["combination"].value_counts().rename_axis("Combination").reset_index(name="Encounters").to_excel(xw, sheet_name="Combinations", index=False); imp.to_excel(xw, sheet_name="Predictors", index=False)
    st.download_button("Download results (Excel)", buf.getvalue(), "BDTH_malaria_prescribing_results.xlsx")
    st.download_button("Download indicators (CSV)", ind.to_csv(index=False), "indicators.csv")
    st.dataframe(ind.assign(Value=ind["Value"].round(1)), hide_index=True)
