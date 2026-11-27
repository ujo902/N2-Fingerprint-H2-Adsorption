"""Conventional porosity supplementary, source-matched Vp(0.95) porosity sensitivity.

Place this file and `porosity_benchmark.py` in the NIST_H2_ML project root.
Run from that folder:
    python porosity_vp095_sensitivity.py

Inputs are the original local CSVs in data/processed/ and results/.
This does NOT replace the existing 49-material M3 benchmark. It tests a
near-saturation pore-volume estimate not algebraically identical to q_N2(0.9).
The output is a sensitivity analysis; all BET fits still require validation.
"""
from pathlib import Path
from collections import defaultdict
import csv
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy.stats import wilcoxon
from xgboost import XGBRegressor
from porosity_benchmark import (
    read_rows, save_rows, compute_bet, first_ascending_branch,
    GURVICH_CM3_PER_MMOL,
)

ROOT=Path(__file__).resolve().parent.parent
N2=read_rows(ROOT/'data'/'processed'/'NIST_N2_BET_point_table.csv')
OLD=read_rows(ROOT/'data'/'processed'/'NIST_valid_BET_descriptors.csv')
DEV=read_rows(ROOT/'results'/'XGB_FINAL_clean_OOF_predictions.csv')
OUT=ROOT/'results'/'porosity'
OUT.mkdir(parents=True,exist_ok=True)

# Recompute the very same 49 BET candidate set used in the preceding audit.
bet,_=compute_bet(N2,DEV,OLD,min_points=5)
groups=defaultdict(list)
for r in N2: groups[(r['material_hashkey'],r['doi'])].append(r)
valid={}
for fit in bet:
    key=(fit['material_hashkey'],fit['doi'])
    branch,_,_=first_ascending_branch(groups[key])
    if len(branch)<2 or not (branch[0,0] <= 0.95 <= branch[-1,0]):
        continue # do not extrapolate to a pressure absent from the adsorption branch
    p,q=branch[:,0],branch[:,1]
    if not np.all(np.isfinite(branch)):
        continue
    ix=int(np.searchsorted(p,0.95,side='left'))
    gap=float(p[min(ix,len(p)-1)] - p[max(ix-1,0)]) if 0<ix<len(p) else 0.0
    q95=float(np.interp(0.95,p,q))
    if not np.isfinite(q95) or q95<=0:
        continue
    valid[key]={
        'material_name':fit['material_name'],'doi':fit['doi'],
        'material_hashkey':fit['material_hashkey'],
        'BET_area_m2_g':float(fit['BET_area_m2_g']),
        'Vp095_cm3_g':q95*GURVICH_CM3_PER_MMOL,
        'q095_mmol_g':q95,
        'p095_bracket_gap':gap,
        'p095_wide_bracket_flag':int(gap>0.06),
    }

features={
    'M1_TP_N2_0p9':['temperature_K','log_pressure','n2_0p9'],
    'M2_TP_3point_N2':['temperature_K','log_pressure','n2_0p1','n2_0p3','n2_0p9'],
    'M3_TP_BET_Vp090':['temperature_K','log_pressure','BET_area_m2_g','Vp090_cm3_g'],
    'M3_TP_BET_Vp095':['temperature_K','log_pressure','BET_area_m2_g','Vp095_cm3_g'],
}
rows=[]
for r in DEV:
    key=(r['material_hashkey'],r['doi'])
    if key not in valid:continue
    fit=valid[key]
    try:
        vals={
            'material_hashkey':key[0],'doi':key[1],
            'uptake_wt_pct':float(r['uptake_wt_pct']),
            'temperature_K':float(r['temperature_K']),
            'log_pressure':float(r['log_pressure']),
            'n2_0p1':float(r['n2_uptake_0p1_mmol_g']),
            'n2_0p3':float(r['n2_uptake_0p3_mmol_g']),
            'n2_0p9':float(r['n2_uptake_0p9_mmol_g']),
            'BET_area_m2_g':fit['BET_area_m2_g'],
            'Vp090_cm3_g':float(r['n2_uptake_0p9_mmol_g'])*GURVICH_CM3_PER_MMOL,
            'Vp095_cm3_g':fit['Vp095_cm3_g'],
        }
        if all(np.isfinite(vals[c]) for c in ['uptake_wt_pct']+sum(features.values(),[])):
            rows.append(vals)
    except (TypeError,ValueError,KeyError):continue

if len(rows)==0:raise RuntimeError('No matched rows, verify the original source CSVs.')
Y=np.asarray([r['uptake_wt_pct'] for r in rows]);doi=np.asarray([r['doi'] for r in rows]);mat=np.asarray([r['material_hashkey'] for r in rows]);
folds=list(GroupKFold(n_splits=5).split(np.zeros(len(Y)),Y,doi))
print('=== CONVENTIONAL POROSITY: NEAR-SATURATION PORE-VOLUME SENSITIVITY ===')
print('BET candidates total:',len(bet))
print('BET candidates with observed adsorption branch covering p/p0=0.95:',len(valid))
print('Publications:',len(set(doi)),'H2 measurements:',len(Y))
print('Wide interpolation pressure brackets (>0.06):',sum(r['p095_wide_bracket_flag'] for r in valid.values()))
summary=[]; errors=defaultdict(lambda:defaultdict(list))
for name,cols in features.items():
    X=np.asarray([[r[c] for c in cols] for r in rows]);pred=np.full(len(Y),np.nan)
    for train,test in folds:
        model=XGBRegressor(objective='reg:squarederror',n_estimators=500,learning_rate=0.05,
            max_depth=4,min_child_weight=2,subsample=0.8,colsample_bytree=0.8,
            reg_lambda=1.0,random_state=42,n_jobs=1)
        model.fit(X[train],Y[train]);pred[test]=model.predict(X[test])
    assert np.all(np.isfinite(pred))
    entry={'model':name,'n_points':len(Y),'n_materials':len(valid),'n_DOIs':len(set(doi)),
           'R2':float(r2_score(Y,pred)),
           'RMSE_wt_pct':float(np.sqrt(mean_squared_error(Y,pred))),
           'MAE_wt_pct':float(mean_absolute_error(Y,pred))}
    summary.append(entry)
    for k,err in zip(doi,np.abs(Y-pred)):errors[k][name].append(float(err))
    print(f"{name}: R2={entry['R2']:.4f}, RMSE={entry['RMSE_wt_pct']:.4f}, MAE={entry['MAE_wt_pct']:.4f}")

paired=[]
for id in sorted(errors):
    row={'doi':id,'n_points':len(errors[id]['M2_TP_3point_N2'])}
    for m in features:row[m+'_MAE']=float(np.mean(errors[id][m]))
    row['delta_M3Vp095_minus_M2']=row['M3_TP_BET_Vp095_MAE']-row['M2_TP_3point_N2_MAE']
    row['delta_M3Vp095_minus_M3Vp090']=row['M3_TP_BET_Vp095_MAE']-row['M3_TP_BET_Vp090_MAE']
    paired.append(row)
for k in ['delta_M3Vp095_minus_M2','delta_M3Vp095_minus_M3Vp090']:
    delta=np.asarray([r[k] for r in paired]); rng=np.random.default_rng(42)
    sample=np.mean(delta[rng.integers(0,len(delta),(20000,len(delta)))],axis=1)
    print(f'{k}: mean={np.mean(delta):.5f}, paired Wilcoxon p={wilcoxon(delta).pvalue:.5f}, 95% DOI-bootstrap CI={np.quantile(sample,[.025,.975])}')

save_rows(OUT/'Porosity_Vp095_descriptor_coverage.csv',list(valid.values()))
save_rows(OUT/'Porosity_Vp095_matched_summary.csv',summary)
save_rows(OUT/'Porosity_Vp095_DOI_paired_errors.csv',paired)
print('Saved results to:',OUT)
print('CAUTION: This is a descriptive sensitivity analysis, not a source-level validation of BET fittings or pore-volume accuracy.')
