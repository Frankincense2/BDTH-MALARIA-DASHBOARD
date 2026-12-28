import sys, json, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, label_binarize
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix, roc_curve, f1_score
from sklearn.inspection import permutation_importance
import bdth_pipeline as bp
SEED=42
g=pd.read_pickle('g.pkl')
m=g[g.has_antimalarial & g.regimen.isin(bp.CLASSES)].copy().reset_index(drop=True)
print('modelling n',len(m), m.regimen.value_counts().to_dict())
X=m[bp.FEATURES].copy(); y=m['regimen']; grp=m['pid']
def prep(scale):
    num=[('imp',SimpleImputer(strategy='median'))]+([('sc',StandardScaler())] if scale else [])
    return ColumnTransformer([('num',Pipeline(num),bp.NUM),('bin','passthrough',bp.BIN),
        ('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),bp.CAT)])
specs={
 'Logistic regression':(LogisticRegression(max_iter=2000),True,{'clf__C':[0.01,0.1,1,10,100],'clf__class_weight':[None,'balanced']},'grid'),
 'Decision tree':(DecisionTreeClassifier(random_state=SEED),False,{'clf__max_depth':[3,5,7,10,None],'clf__min_samples_leaf':[1,5,10,20],'clf__criterion':['gini','entropy']},'grid'),
 'Random forest':(RandomForestClassifier(random_state=SEED,n_jobs=-1),False,{'clf__n_estimators':[200,500],'clf__max_depth':[10,20,None],'clf__min_samples_leaf':[1,3,5],'clf__max_features':['sqrt','log2'],'clf__class_weight':[None,'balanced_subsample']},'rand'),
 'Gradient boosting':(GradientBoostingClassifier(random_state=SEED),False,{'clf__n_estimators':[100,200,300],'clf__learning_rate':[0.05,0.1,0.2],'clf__max_depth':[2,3,5],'clf__subsample':[0.8,1.0]},'rand'),
}
gss=GroupShuffleSplit(n_splits=1,test_size=0.2,random_state=SEED)
# stratified grouped hold-out: pick the seed split closest to stratification
best=None
for s in range(40):
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=0.2,random_state=s).split(X,y,grp))
    dev=np.abs(y.iloc[te].value_counts(normalize=True).reindex(bp.CLASSES).values-y.value_counts(normalize=True).reindex(bp.CLASSES).values).sum()
    if best is None or dev<best[0]: best=(dev,tr,te,s)
_,tr,te,s=best; print('split seed',s,'train',len(tr),'test',len(te))
Xtr,Xte,ytr,yte,gtr=X.iloc[tr],X.iloc[te],y.iloc[tr],y.iloc[te],grp.iloc[tr]
cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
folds=list(cv.split(Xtr,ytr,gtr))
fitted={}; rows=[]; perclass=[]; cms={}; rocs={}; cvs={}; bestp={}
def evaluate(name,model,Xe,ye,tag):
    p=model.predict(Xe); pr=model.predict_proba(Xe)
    acc=accuracy_score(ye,p)
    P,R,F,_=precision_recall_fscore_support(ye,p,labels=bp.CLASSES,zero_division=0)
    wP,wR,wF,_=precision_recall_fscore_support(ye,p,average='weighted',zero_division=0)
    Yb=label_binarize(ye,classes=bp.CLASSES)
    idx=[list(model.classes_).index(c) for c in bp.CLASSES]
    auc=roc_auc_score(Yb,pr[:,idx],average='macro',multi_class='ovr')
    return p,pr[:,idx],dict(Model=name,Set=tag,Accuracy=acc,Precision_macro=P.mean(),Recall_macro=R.mean(),F1_macro=F.mean(),F1_weighted=wF,ROC_AUC_macro=auc),(P,R,F)
for name,(est,scale,grid,mode) in specs.items():
    pipe=Pipeline([('prep',prep(scale)),('clf',est)])
    if mode=='grid': gs=GridSearchCV(pipe,grid,cv=folds,scoring='f1_macro',n_jobs=-1)
    else: gs=RandomizedSearchCV(pipe,grid,n_iter=12,cv=folds,scoring='f1_macro',n_jobs=-1,random_state=SEED)
    gs.fit(Xtr,ytr); fitted[name]=gs.best_estimator_; cvs[name]=gs.best_score_
    bestp[name]={k.replace('clf__',''):(v if not isinstance(v,(np.integer,np.floating)) else v.item()) for k,v in gs.best_params_.items()}
    p,pr,r,(P,R,F)=evaluate(name,gs.best_estimator_,Xte,yte,'Hold-out test'); r['CV_F1_macro']=gs.best_score_; rows.append(r)
    for i,c in enumerate(bp.CLASSES): perclass.append(dict(Model=name,Class=c,Precision=P[i],Recall=R[i],F1=F[i]))
    cms[name]=confusion_matrix(yte,p,labels=bp.CLASSES).tolist()
    Yb=label_binarize(yte,classes=bp.CLASSES); rocs[name]={}
    for i,c in enumerate(bp.CLASSES):
        fpr,tpr,_=roc_curve(Yb[:,i],pr[:,i]); rocs[name][c]=dict(fpr=fpr[::max(1,len(fpr)//60)].tolist(),tpr=tpr[::max(1,len(tpr)//60)].tolist())
    print(name,{k:round(v,3) if isinstance(v,float) else v for k,v in r.items()},bestp[name])
base=Pipeline([('prep',prep(False)),('clf',DummyClassifier(strategy='most_frequent'))]).fit(Xtr,ytr)
p,pr,r,_=evaluate('Majority-class baseline',base,Xte,yte,'Hold-out test'); r['CV_F1_macro']=np.nan; rows.append(r)
# temporal validation: train 2022-2024, test 2025
tm=m['year']<=2024
temporal=[]
for name,(est,scale,grid,mode) in specs.items():
    mod=Pipeline([('prep',prep(scale)),('clf',est.__class__(**{**est.get_params(),**{k.replace('clf__',''):v for k,v in bestp[name].items()}}))])
    mod.fit(X[tm],y[tm]); _,_,r,_=evaluate(name,mod,X[~tm],y[~tm],'Temporal (2025)'); temporal.append(r)
res=pd.DataFrame(rows+temporal)
# patient-level bootstrap CI for macro-F1 on test
rng=np.random.default_rng(SEED); gte=grp.iloc[te].values; pids=np.unique(gte); cis={}
bymodel={n:fitted[n].predict(Xte) for n in specs}
for n,pred in bymodel.items():
    vals=[]
    for _ in range(300):
        samp=rng.choice(pids,len(pids)); idx=np.concatenate([np.where(gte==q)[0] for q in samp])
        vals.append(f1_score(yte.values[idx],pred[idx],average='macro',labels=bp.CLASSES))
    cis[n]=(float(np.percentile(vals,2.5)),float(np.percentile(vals,97.5)))
res['F1_macro_CI_low']=res.apply(lambda r:cis.get(r['Model'],(np.nan,np.nan))[0] if r['Set']=='Hold-out test' else np.nan,axis=1)
res['F1_macro_CI_high']=res.apply(lambda r:cis.get(r['Model'],(np.nan,np.nan))[1] if r['Set']=='Hold-out test' else np.nan,axis=1)
res.to_csv('metrics.csv',index=False); pd.DataFrame(perclass).to_csv('per_class.csv',index=False)
bestname=res[(res.Set=='Hold-out test')&(res.Model.isin(specs))].sort_values('F1_macro',ascending=False).iloc[0]['Model']
print('BEST',bestname)
pi=permutation_importance(fitted[bestname],Xte,yte,scoring='f1_macro',n_repeats=8,random_state=SEED,n_jobs=-1)
imp=pd.DataFrame({'Predictor':bp.FEATURES,'Importance':pi.importances_mean,'SD':pi.importances_std}).sort_values('Importance',ascending=False)
imp.to_csv('importance.csv',index=False); print(imp.head(10))
# LR odds ratios
lr=fitted['Logistic regression']; names=lr.named_steps['prep'].get_feature_names_out(); coef=lr.named_steps['clf'].coef_
orr=pd.DataFrame(np.exp(coef.T),index=names,columns=[f'OR_{c}' for c in lr.named_steps['clf'].classes_]); orr.to_csv('odds_ratios.csv')
json.dump(dict(cms=cms,rocs=rocs,best=bestname,best_params=bestp,cv=cvs,n_train=len(tr),n_test=len(te),n_model=len(m),classes=bp.CLASSES,
  class_counts=y.value_counts().to_dict(),temporal_n=int((~tm).sum())),open('results.json','w'))
joblib.dump(fitted,'models.joblib')
print(res.round(3).to_string())
