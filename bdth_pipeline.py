"""BDTH antimalarial prescription pattern pipeline: pre-processing, indicators, features."""
import re
import numpy as np
import pandas as pd

AM_PATTERNS = [
 ('IV_artesunate', r'(?=.*(artesunate|artesunte|camosunate))(?=.*(inj|iv|i\.v|ivf|0,\s?12|0 12))'),
 ('IM_artemether_arteether', r'arteether|arthemether inj|artemether 80mg/ml|\(nemether\)|im artemeter|artebeta|a-b-artemether|artemeter 80mg/ml inj|killmal\) injection|beta - t'),
 ('Quinine', r'quinine'),
 ('SP', r'fansidar|sulfadox'),
 ('Atovaquone_proguanil', r'atovaquone'),
 ('ACT_DHA_PQP', r'piperaquin|p-alaxin|p alaxin|upxin|zomal|arthelad|artthelad|tamasure|aquart|d-artepp|coaxin|remal|falcirid|combimal|artequick|artequine|artequ'),
 ('ACT_AL', r'lumef|lumen|coartem|amatem|havax|actimax|killmal|lonart|grutha|kart-lu|ecofan|falcither|bg mal|act ii|artemisinin combination|artemether lumefantrin|arthemeter lumefantrin|artemeter lumefantrin|artemeter-lum|artemeter \+ lumef|arthemeter/lum|artemether 20mg'),
 ('Artesunate_oral_or_other', r'camosunate|artesunate'),
]
INVESTIGATION = r'\bmps\b|\bfbc\b|urinalysis|\bpcv\b|e/u/cr|\bwbc\b|differential|m/c/s|cross-?match|pylori|glucose|\bhcv\b|hbsag|genotype|electrophoresis|\brvs\b|widal|grouping|platelet|\bplt\b|scan|calcium|\blfts?\b|screening|pregnancy test|chest \(|\besr\b|uric acid|\bcsf\b|gene expert|phosph|lipid|hba1c|^blood$|\bhiv\b|sickling|x-ray|\becg\b|culture|stool|retro|\bhb\b|haemoglobin|bilirubin|creatinine|electrolyte|urea|\bmrdt\b|\brdt\b|blood film'
SERVICE = r'\bfee\b|\bbed\b|laundry|consumable|oxygen|referral|\bcharge\b|registration|cafeteria|admission|theatre|dressing|cannula|ward round|\bsurcharge\b|folder|card'
ANTIBIOTIC = r'ciprofloxacin|ceftriaxone|amoxicillin|augmentin|clavulan|azithromycin|metronidazole|gentamicin|cefuroxime|ceftazidime|cefixime|levofloxacin|flucloxacillin|ampiclox|doxycycline|erythromycin|meropenem|cotrimoxazole|septrin|clindamycin|ofloxacin|tinidazole|amikacin|penicillin|cloxacillin|sulbactam|cefpodoxime|cephalexin|ceftin|zinnat|flagyl|ciprotab|\bcipro\b'
INJECTABLE = r'\binj\b|injection|\biv\b|\bim\b|infusion|\bivf\b|/ml\b'
INN_FIRST = r'^(a&e\s+)?(paracetamol|ciprofloxacin|artesunate|ceftriaxone|omeprazole|rabeprazole|albendazole|loratadine|metronidazole|amoxicillin|gentamicin|ibuprofen|diclofenac|vitamin|folic|ferrous|zinc|ors|artemether|dihydroartemisinin|quinine|cetirizine|chlorpheniramine|promethazine|ranitidine|tramadol|hyoscine|dexamethasone|hydrocortisone|diazepam|normal saline|dextrose|ringer|metoclopramide|aspirin|prednisolone|azithromycin|levofloxacin|cefuroxime|ceftazidime|cefixime|doxycycline)'

def classify_am(text):
    s = text.lower()
    for cls, pat in AM_PATTERNS:
        if re.search(pat, s):
            return cls
    return None

def classify_item(text):
    t = text.strip(); s = t.lower()
    am = classify_am(t)
    if am: return 'antimalarial', am
    if re.search(INVESTIGATION, s): return 'investigation', None
    if re.search(SERVICE, s): return 'service', None
    return 'medicine', None

def dosage_form(text, cls=None):
    s = text.lower()
    if cls in ('IV_artesunate', 'IM_artemether_arteether') or re.search(INJECTABLE, s): return 'Injection'
    if re.search(r'\bsup\b|suppos', s): return 'Suppository'
    if re.search(r'susp|syrup|\bsol\b|\bmls?\b|drops', s): return 'Oral liquid'
    if re.search(r'soft ?gel|\btabs?\b|tablet|capsule|\bcap\b|forte|dispers|killmal|bg mal', s): return 'Oral solid (tablet/softgel)'
    return 'Not stated'

COMBO_NAMES = {'ACT_AL': 'AL (oral)', 'ACT_DHA_PQP': 'Art-PQP (oral)', 'IV_artesunate': 'IV artesunate',
               'IM_artemether_arteether': 'IM artemether/arteether', 'Quinine': 'Quinine', 'SP': 'SP',
               'Atovaquone_proguanil': 'Atovaquone-proguanil', 'Artesunate_oral_or_other': 'Oral artesunate'}
def combination_label(classes):
    s = sorted(set(classes), key=lambda c: list(COMBO_NAMES).index(c) if c in COMBO_NAMES else 99)
    return ' + '.join(COMBO_NAMES.get(c, c) for c in s) if s else None

def regimen_class(classes):
    s = set(classes)
    if not s: return None
    if s & {'IV_artesunate', 'IM_artemether_arteether'}: return 'Injectable artemisinin'
    if s == {'ACT_AL'}: return 'Artemether-lumefantrine'
    if s == {'ACT_DHA_PQP'}: return 'Artemisinin-piperaquine'
    return 'Other'

def service_group(w):
    if pd.isna(w): return 'Unspecified'
    w = str(w).lower()
    if 'nhis' in w: return 'NHIS clinic'
    if 'pediatric' in w or 'paediatric' in w: return 'Paediatric'
    if 'emergency' in w or 'a&e' in w or 'accident' in w: return 'Accident & Emergency'
    if 'intermediate' in w or 'intensive' in w: return 'Intermediate care / ICU'
    if 'gopd' in w or 'general outpatient' in w or 'staff' in w or 'epu' in w: return 'General outpatient'
    return 'Other'

def diagnosis_category(icd, rem):
    r = (rem or '').lower(); i = (icd or '').upper()
    if 'B50.0' in i or 'B50.8' in i: return 'Severe/complicated'
    if re.search(r'\buncomplicated\b|\bsimple malaria', r): return 'Uncomplicated'
    if re.search(r'severe|cerebral|complicated', r): return 'Severe/complicated'
    if re.search(r'r/o|\?|query|suspect|\bro\b', r) and 'malaria' in r: return 'Suspected'
    return 'Unspecified'

def prepare(df):
    """Return encounter-level DataFrame (no names/phones) from the raw BDTH extract."""
    d = df.copy()
    d['dt'] = pd.to_datetime(d['encounter_date'], errors='coerce')
    d['dob'] = pd.to_datetime(d['date_birth'], errors='coerce')
    g = d.groupby('encounter_nr').agg(
        pid=('pid', 'first'), dt=('dt', 'first'), dob=('dob', 'first'), sex=('sex', 'first'),
        civil=('civil_status', 'first'), ward=('Name_of_Ward', 'first'),
        icd=('icd_10_codes', lambda x: ';'.join(sorted(set(x.dropna().astype(str))))),
        rem=('non_icd_remarks', lambda x: ' ; '.join(sorted(set(x.dropna().astype(str))))),
        meds=('prescribed_medications', lambda x: '; '.join(x.dropna().astype(str)))).reset_index()
    g = g[g['dt'].notna()].copy()
    rows = []
    for t in g['meds']:
        items = [i.strip() for i in t.split(';') if i.strip()]
        cats = [classify_item(i) for i in items]
        am = [c[1] for c in cats if c[0] == 'antimalarial']
        forms = [dosage_form(i, c[1]) for i, c in zip(items, cats) if c[0] == 'antimalarial']
        med = [i for i, c in zip(items, cats) if c[0] in ('medicine', 'antimalarial')]
        low = [i.lower() for i in med]
        generic = [bool(re.search(INN_FIRST, x)) for x in low]
        rows.append(dict(
            am_classes=am, am_forms=forms, n_medicines=len(med), n_investigations=sum(c[0] == 'investigation' for c in cats),
            n_generic=sum(generic),
            has_antibiotic=any(re.search(ANTIBIOTIC, x) for x in low),
            has_injection=any(re.search(INJECTABLE, x) for x in low),
            mps=bool(re.search(r'\bmps\b', t.lower())), fbc=bool(re.search(r'\bfbc\b', t.lower())),
            inpatient=bool(re.search(r'bed occupancy|bed fee|linen', t.lower()))))
    f = pd.DataFrame(rows, index=g.index)
    g = pd.concat([g, f], axis=1)
    g['has_antimalarial'] = g['am_classes'].map(len) > 0
    g['regimen'] = g['am_classes'].map(regimen_class)
    g['combination'] = g['am_classes'].map(combination_label)
    g['malaria_dx'] = g['icd'].str.contains(r'B5[0-4]') | g['rem'].str.contains('malaria', case=False)
    g = g[g['malaria_dx'] | g['has_antimalarial']].copy()
    age = (g['dt'] - g['dob']).dt.days / 365.25
    g['age'] = age.where((age >= 0) & (age <= 110))
    g['age_group'] = pd.cut(g['age'], [-0.01, 4.99, 14.99, 24.99, 44.99, 64.99, 110],
                            labels=['<5', '5-14', '15-24', '25-44', '45-64', '65+']).astype(object).fillna('Unknown')
    g['sex'] = g['sex'].fillna('Unknown').astype(str).str.title()
    g['civil'] = g['civil'].map(lambda x: 'Unknown' if pd.isna(x) else ('Widowed/Divorced/Separated' if str(x).title() in ('Widowed', 'Divorced', 'Separated') else str(x).title()))
    g['service_point'] = g['ward'].map(service_group)
    g['nhis'] = (g['service_point'] == 'NHIS clinic').astype(int)
    g['diagnosis_category'] = [diagnosis_category(a, b) for a, b in zip(g['icd'], g['rem'])]
    r = g['rem'].str.lower()
    g['pregnancy'] = r.str.contains(r'pregnan|\banc\b|\biup\b|\bedd\b').astype(int)
    g['sickle_cell'] = r.str.contains(r'sickle|\bvoc\b|hbss|crisis').astype(int)
    g['pud'] = r.str.contains(r'\bpud\b|peptic|gastritis|ulcer|dyspepsia').astype(int)
    g['hypertension'] = r.str.contains(r'hypertens|\bhtn\b').astype(int)
    g['rti'] = r.str.contains(r'\brti\b|\buri\b|cough|pneumonia|tonsil').astype(int)
    g['gastroenteritis'] = r.str.contains(r'gastroenteritis|diarrh').astype(int)
    g['year'] = g['dt'].dt.year; g['month'] = g['dt'].dt.month
    g['quarter'] = g['dt'].dt.quarter; g['dow'] = g['dt'].dt.dayofweek
    g['season'] = np.where(g['month'].between(4, 10), 'Wet', 'Dry')
    g = g.sort_values(['pid', 'dt'])
    g['prior_malaria_enc'] = g.groupby('pid').cumcount()
    prev = g.groupby('pid')['regimen'].shift(1)
    g['prev_regimen'] = prev.fillna('None').where(prev.notna(), 'None')
    g['patient_code'] = 'P' + g['pid'].astype('category').cat.codes.astype(str).str.zfill(5)
    return g.sort_values('dt').reset_index(drop=True)

NUM = ['age', 'n_investigations', 'prior_malaria_enc', 'year', 'month', 'quarter', 'dow']
BIN = ['nhis', 'inpatient', 'pregnancy', 'sickle_cell', 'pud', 'hypertension', 'rti', 'gastroenteritis', 'mps', 'fbc']
CAT = ['age_group', 'sex', 'civil', 'service_point', 'diagnosis_category', 'season', 'prev_regimen']
FEATURES = NUM + BIN + CAT
CLASSES = ['Artemether-lumefantrine', 'Artemisinin-piperaquine', 'Injectable artemisinin']

def indicators(g):
    n = len(g); a = g[g['has_antimalarial']]
    sev = g[g['diagnosis_category'] == 'Severe/complicated']
    mono = a['am_classes'].map(lambda c: ('Artesunate_oral_or_other' in c) and not any(x in c for x in ('ACT_AL', 'ACT_DHA_PQP')))
    act = a['am_classes'].map(lambda c: any(x in c for x in ('ACT_AL', 'ACT_DHA_PQP', 'IV_artesunate', 'IM_artemether_arteether')))
    sev_iv = sev['am_classes'].map(lambda c: 'IV_artesunate' in c)
    out = [
     ('Malaria encounters analysed', n, 'count'),
     ('Average medicines per encounter', g['n_medicines'].sum() / n, 'WHO/INRUD'),
     ('% medicines prescribed by generic name', 100 * g['n_generic'].sum() / max(g['n_medicines'].sum(), 1), 'WHO/INRUD'),
     ('% encounters with an antibiotic', 100 * g['has_antibiotic'].mean(), 'WHO/INRUD'),
     ('% encounters with an injection', 100 * g['has_injection'].mean(), 'WHO/INRUD'),
     ('% malaria encounters with a recorded antimalarial', 100 * g['has_antimalarial'].mean(), 'Completeness'),
     ('% antimalarial encounters receiving an ACT', 100 * act.mean() if len(a) else np.nan, 'FMoH 2020'),
     ('% antimalarial encounters with oral artemisinin monotherapy', 100 * mono.mean() if len(a) else np.nan, 'FMoH 2020'),
     ('% severe-malaria encounters with injectable artesunate', 100 * sev_iv.mean() if len(sev) else np.nan, 'FMoH 2020'),
     ('% malaria encounters with parasite smear (MPS)', 100 * g['mps'].mean(), 'FMoH 2020'),
    ]
    return pd.DataFrame(out, columns=['Indicator', 'Value', 'Standard'])
