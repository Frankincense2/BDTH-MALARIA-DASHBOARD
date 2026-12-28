# BDTH Malaria Prescription Pattern Analysis - Dashboard

Streamlit dashboard for the thesis "Analysis of Drugs Prescription Patterns for Malaria Treatment (2022-2025) Using Machine Learning: BDTH, Kaduna".

## Run it
1. Install Python 3.10+ and then:  `pip install -r requirements.txt`
2. Start the dashboard:  `streamlit run app.py`
3. Open the address shown in the terminal (normally http://localhost:8501).

Tested with: scikit-learn 1.9.1, pandas 3.0.6, numpy 2.5.4, plotly 7.3.0, streamlit 1.69.0, joblib 1.6.0.
If you use different library versions and see a model-loading warning, retrain (below) - it takes a few minutes.

## Files
- `app.py` - the dashboard (7 pages: data upload & quality, patient profile, prescribing indicators, model results, important predictors, predict regimen, report)
- `bdth_pipeline.py` - pre-processing, item classification, indicators
- `prepare_data.py` - builds the encounter dataset from the raw Excel extract
- `train.py` - trains and evaluates logistic regression, decision tree, random forest and gradient boosting; writes the result files
- `models.joblib`, `metrics.csv`, `per_class.csv`, `importance.csv`, `odds_ratios.csv`, `results.json` - results shown by the dashboard
- `encounters_deid.pkl` - de-identified encounter data (no names, phone numbers, patient IDs or free text)

## Retrain from the raw extract
```
python prepare_data.py data_on_patients_BDTH_2022-2025.xlsx
python train.py
streamlit run app.py
```
Keep the raw Excel file private: it contains names and phone numbers.

## Notes
- The Predict page is a decision-support illustration of past BDTH prescribing, not a clinical tool.
- Uploading a new extract on page 1 re-runs pre-processing and updates pages 2, 3 and 7. Model pages use the stored trained models.
