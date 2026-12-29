"""Step 1: build the encounter dataset from the raw BDTH Excel extract.
Usage: python prepare_data.py data_on_patients_BDTH_2022-2025.xlsx"""
import sys, pandas as pd, bdth_pipeline as bp
raw = pd.read_excel(sys.argv[1])
g = bp.prepare(raw); g.to_pickle('g.pkl')   # working file (contains identifiers - keep private)
keep = ['patient_code','dt','year','month','age','age_group','sex','civil','service_point','diagnosis_category','regimen','combination','am_classes','am_forms','has_antimalarial','n_medicines','n_generic','has_antibiotic','has_injection','mps','fbc','inpatient','n_investigations','nhis','pregnancy','sickle_cell','pud','hypertension','rti','gastroenteritis','quarter','dow','season','prior_malaria_enc','prev_regimen']
g[keep].to_pickle('encounters_deid.pkl')       # de-identified file used by the dashboard
print(len(g), 'malaria encounters;', int(g.has_antimalarial.sum()), 'with an antimalarial recorded')
