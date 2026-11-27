"""Conventional porosity: reproducible BET-region audit and DOI-grouped matched M2/M3 benchmark.

Run: python porosity_benchmark.py --input-dir /path/to/inputs --output-dir /path/to/results
The three input files are NIST_N2_BET_point_table.csv, NIST_valid_BET_descriptors.csv,
and XGB_FINAL_clean_OOF_predictions.csv. Do not interpret automatic BET candidates as
source-verified final surface areas.

Primary automated criteria (BET window): first monotonic-pressure adsorption segment;
>=5 consecutive points; p/p0 <= 0.35; monotonic n(1-p/p0) and loading;
C>0; R2>=0.995; monolayer loading in observed window;
calculated monolayer pressure in window and <=20% relative difference to interpolated observed.
BET N2 cross-section: 0.162 nm2/molecule. Vp proxy = 0.03467 * n_N2(0.9) cm3/g.

Model comparison: same 5-fold DOI GroupKFold, same data rows, same fixed XGBoost
parameters used for the published feature ablation (05_ml_baseline.ipynb, Cell 65).
No imputation of missing BET and no external evaluation without external BET descriptors.
"""
import argparse
import collections
import csv
import math
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

N2_CROSS_SECTION_NM2=0.162
AREA_PER_MMOL_G=6.02214076e23 * N2_CROSS_SECTION_NM2 * 1e-18 / 1000.0
GURVICH_CM3_PER_MMOL=0.03467

def read_rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save_rows(p,rows):
    if not rows:return
    with Path(p).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),extrasaction='ignore'); writer.writeheader();writer.writerows(rows)
def fn(x):
    try:return float(x)
    except (TypeError,ValueError):return float('nan')

def first_ascending_branch(rs):
    rs=sorted(rs,key=lambda r:int(float(r['point_index'])))
    # stop at first real pressure reset; do not mix desorption with adsorption
    first_valid=[r for r in rs if np.isfinite(fn(r['relative_pressure']))]
    if not first_valid:return np.empty((0,2)), 0, 'No pressure data'
    kept=[]; reset_count=0;prior=None
    for r in first_valid:
        p=fn(r['relative_pressure'])
        if prior is not None and p < prior - 0.02:
            reset_count+=1;break
        if prior is None or p>0:prior=p
        if 0<p<1 and fn(r['uptake_mmol_g'])>0:kept.append((p,fn(r['uptake_mmol_g'])))
    # mean duplicated pressures, only within the *selected* branch
    bp=collections.defaultdict(list)
    for p,q in kept:bp[p].append(q)
    a=np.array(sorted((p,float(np.mean(v))) for p,v in bp.items()),dtype=float)
    if a.size==0:a=np.empty((0,2))
    return a, reset_count,''

def bet_windows(a,min_points=5,min_r2=.995,max_rel_diff=.2,limit_p=.35):
    a=a[(a[:,0]>0)&(a[:,0]<=limit_p)&(a[:,1]>0)]
    n=len(a);out=[]
    for start in range(n-min_points+1):
        for stop in range(start+min_points,n+1):
            s=a[start:stop];x=s[:,0];q=s[:,1]; transformed=q*(1-x)
            if np.any(np.diff(transformed)<-1e-8):continue
            if np.any(np.diff(q)<-1e-8):continue
            y=x/transformed
            if not np.isfinite(y).all():continue
            dx=x-x.mean();dy=y-y.mean();sx2=np.sum(dx*dx)
            if sx2<1e-20:continue
            slope=np.sum(dx*dy)/sx2
            intercept=y.mean()-slope*x.mean()
            if intercept<=0 or slope+intercept<=0:continue
            C=1+slope/intercept
            qm=1/(slope+intercept)
            if not(np.isfinite(C) and C>0 and qm>0):continue
            predicted=slope*x+intercept
            var=np.sum((y-y.mean())**2)
            if var<=0:continue
            r2=1-np.sum((y-predicted)**2)/var
            if r2<min_r2:continue
            p_calculated=1/(math.sqrt(C)+1)
            if not(x.min()<=p_calculated<=x.max()):continue
            if not(q.min()<=qm<=q.max()):continue
            p_observed=float(np.interp(qm,q,x))
            rel_diff=abs(p_calculated-p_observed)/p_observed if p_observed>0 else float('inf')
            if rel_diff>max_rel_diff:continue
            out.append({'BET_area_m2_g':qm*AREA_PER_MMOL_G,'BET_C':C,'BET_R2':r2,
                'BET_n_points':len(x),'BET_p_min':float(x[0]),'BET_p_max':float(x[-1]),
                'BET_qm_mmol_g':qm,'p_monolayer_BET':p_calculated,
                'p_monolayer_observed':p_observed,'p_monolayer_rel_difference':rel_diff,
                'start_idx_in_lowP':start,'stop_idx_in_lowP_exclusive':stop,'valid_window_count':0})
    out.sort(key=lambda z:(-z['BET_n_points'],-z['BET_R2'],z['p_monolayer_rel_difference'],z['BET_p_min']))
    if out:out[0]['valid_window_count']=len(out)
    return out

def compute_bet(n2,dev,old,min_points=5,min_r2=.995):
    devkeys={(r['material_hashkey'],r['doi']) for r in dev}
    oldkeys={(r['material_hashkey'],r['doi']):r for r in old}
    n2groups=collections.defaultdict(list)
    for r in n2:
        key=(r['material_hashkey'],r['doi'])
        if key in devkeys:n2groups[key].append(r)
    records=[];diagnostics=[]
    for key in sorted(devkeys):
        group=n2groups.get(key,[])
        if not group:
            diagnostics.append({'material_hashkey':key[0],'doi':key[1],'status':'missing_n2'})
            continue
        a,reset,_=first_ascending_branch(group)
        candidates=bet_windows(a,min_points=min_points,min_r2=min_r2)
        prev=oldkeys.get(key)
        row={'material_hashkey':key[0],'doi':key[1],'material_name':group[0]['material_name'],
            'source_json_path':group[0]['source_json_path'],'original_n2_points':len(group),
            'adsorption_branch_points':len(a),'pressure_reset_encountered':bool(reset),
            'prior_BET_area_m2_g':fn(prev['BET_area_m2_g']) if prev else '',
            'status':'candidate' if candidates else 'no_valid_5point_BET_window'}
        if candidates:
            fit=candidates[0].copy();row.update(fit)
            if prev:row['difference_vs_prior_pct']=100*(fit['BET_area_m2_g']/fn(prev['BET_area_m2_g'])-1)
            else:row['difference_vs_prior_pct']=''
            records.append(row)
        diagnostics.append(row)
    return records,diagnostics

def pooled_metrics(y,p,materials):
    errors=np.abs(y-p)
    per=collections.defaultdict(list)
    for mat,e in zip(materials,errors):per[mat].append(float(e))
    return {'R2':float(r2_score(y,p)),'RMSE_wt_pct':float(np.sqrt(mean_squared_error(y,p))),
        'MAE_wt_pct':float(mean_absolute_error(y,p)),
        'material_balanced_MAE_wt_pct':float(np.mean([np.mean(v) for v in per.values()])),
        'n_points':len(y),'n_materials':len(per)}

def do_cv(data,fitrows,model_names=None):
    fits={(r['material_hashkey'],r['doi']):r for r in fitrows}
    matrows=[]
    for row in data:
        k=(row['material_hashkey'],row['doi'])
        if k not in fits:continue
        feat=fits[k]
        try:
            d={'doi':row['doi'],'material_hashkey':row['material_hashkey'],
                'material_name':row['material_name'],'temperature_K':float(row['temperature_K']),
                'log_pressure':float(row['log_pressure']),
                'n2_0p1':float(row['n2_uptake_0p1_mmol_g']),
                'n2_0p3':float(row['n2_uptake_0p3_mmol_g']),
                'n2_0p9':float(row['n2_uptake_0p9_mmol_g']),
                'BET_area_m2_g':float(feat['BET_area_m2_g']),
                'pore_volume_proxy_cm3_g':float(row['n2_uptake_0p9_mmol_g'])*GURVICH_CM3_PER_MMOL,
                'micropore_filling_proxy_cm3_g':float(row['n2_uptake_0p1_mmol_g'])*GURVICH_CM3_PER_MMOL,
                'uptake_wt_pct':float(row['uptake_wt_pct'])}
        except (ValueError,TypeError,KeyError):continue
        matrows.append(d)
    fnames={'M0_TP':['temperature_K','log_pressure'],
       'M1_TP_N2_0p9':['temperature_K','log_pressure','n2_0p9'],
       'M2_TP_3point_N2':['temperature_K','log_pressure','n2_0p1','n2_0p3','n2_0p9'],
       'M3_TP_BET_Vp':['temperature_K','log_pressure','BET_area_m2_g','pore_volume_proxy_cm3_g'],
       'M3_extended_proxy':['temperature_K','log_pressure','BET_area_m2_g','pore_volume_proxy_cm3_g','micropore_filling_proxy_cm3_g'],
       'M2_plus_BET':['temperature_K','log_pressure','n2_0p1','n2_0p3','n2_0p9','BET_area_m2_g']}
    if model_names:fnames={k:v for k,v in fnames.items() if k in model_names}
    y=np.array([r['uptake_wt_pct'] for r in matrows]);doi=np.array([r['doi'] for r in matrows]);mats=np.array([r['material_hashkey'] for r in matrows]);
    assert len(np.unique(doi))>=5
    X0=np.zeros((len(y),1))
    splits=list(GroupKFold(n_splits=5).split(X0,y,doi))
    pred_rows=[];summary=[];fold_results=[]
    for name,features in fnames.items():
        pred=np.full(len(y),np.nan)
        for fold,(train,test) in enumerate(splits,start=1):
            X=np.array([[r[k] for k in features] for r in matrows]);
            model=XGBRegressor(objective='reg:squarederror',n_estimators=500,learning_rate=0.05,
                max_depth=4,min_child_weight=2,subsample=0.8,colsample_bytree=0.8,
                reg_lambda=1.0,random_state=42,n_jobs=1)
            model.fit(X[train],y[train]);p=model.predict(X[test]);pred[test]=p
            fm=pooled_metrics(y[test],p,mats[test]);fm.update({'model':name,'fold':fold,'n_DOIs':len(set(doi[test]))})
            fold_results.append(fm)
        assert np.isfinite(pred).all()
        s=pooled_metrics(y,pred,mats);s.update({'model':name,'n_DOIs':len(set(doi)),'n_features':len(features)})
        summary.append(s)
        for i,r in enumerate(matrows):
            pred_rows.append({'model':name,'material_hashkey':r['material_hashkey'],'doi':r['doi'],
                'material_name':r['material_name'],'uptake_wt_pct':y[i],
                'prediction_wt_pct':float(pred[i]),'abs_error_wt_pct':float(abs(y[i]-pred[i]))})
    # DOI-based differences for matched material rows
    perdoi=[]
    bydoi=collections.defaultdict(lambda:collections.defaultdict(list))
    for r in pred_rows:bydoi[r['doi']][r['model']].append(r['abs_error_wt_pct'])
    for doi_name,vals in sorted(bydoi.items()):
        if 'M2_TP_3point_N2' in vals and 'M3_TP_BET_Vp' in vals:
            perdoi.append({'doi':doi_name,'n_points':len(vals['M2_TP_3point_N2']),
                'M2_MAE_wt_pct':np.mean(vals['M2_TP_3point_N2']),
                'M3_MAE_wt_pct':np.mean(vals['M3_TP_BET_Vp']),
                'M3_minus_M2_MAE_wt_pct':np.mean(vals['M3_TP_BET_Vp'])-np.mean(vals['M2_TP_3point_N2'])})
    return matrows,summary,fold_results,pred_rows,perdoi

def paired_CI(perdoi):
    diff=np.array([r['M3_minus_M2_MAE_wt_pct'] for r in perdoi]);n=len(diff);rng=np.random.default_rng(42)
    B=20000; idx=rng.integers(0,n,(B,n));samples=np.mean(diff[idx],axis=1)
    return {'n_DOIs':n,'mean_M3_minus_M2_MAE':np.mean(diff),'doi_bootstrap_CI95':np.quantile(samples,[.025,.975]).tolist(),
      'median_M3_minus_M2_MAE':np.median(diff),'fraction_DOIs_where_M2_better':float(np.mean(diff>0))}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input-dir',default='data/porosity_inputs');parser.add_argument('--output-dir',default='results/porosity_benchmark');a=parser.parse_args()
    inp=Path(a.input_dir);out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    n2=read_rows(inp/'NIST_N2_BET_point_table.csv');dev=read_rows(inp/'XGB_FINAL_clean_OOF_predictions.csv');old=read_rows(inp/'NIST_valid_BET_descriptors.csv')
    mainfits,audit=compute_bet(n2,dev,old)
    save_rows(out/'Porosity_BET_49candidate_descriptors.csv',mainfits)
    save_rows(out/'Porosity_BET_80material_audit.csv',audit)
    matrows,summary,folds,predrows,perdoi=do_cv(dev,mainfits)
    save_rows(out/'Porosity_M2_M3_matched_summary.csv',summary)
    save_rows(out/'Porosity_M2_M3_fold_metrics.csv',folds)
    save_rows(out/'Porosity_M2_M3_OOF_predictions.csv',predrows)
    save_rows(out/'Porosity_M2_M3_DOI_paired_errors.csv',perdoi)
    print('Matched materials:',len(mainfits),'DOIs:',len({r['doi'] for r in mainfits}),
         'H2 measurements:',len(matrows))
    print('SUMMARY')
    for r in summary:print(r)
    print('PAIRED DOI 95% BOOTSTRAP',paired_CI(perdoi))
    print('Fold coverage')
    for r in folds:
      if r['model']=='M2_TP_3point_N2':print('Fold',r['fold'],'n',r['n_points'],'doi',r['n_DOIs'],'r2',round(r['R2'],3))
    for count in [10,7]:
        small,_=compute_bet(n2,dev,old,min_points=count)
        if len({r['doi'] for r in small})>=5:
            rows,summ,_,_,_=do_cv(dev,small,model_names=['M2_TP_3point_N2','M3_TP_BET_Vp'])
            print('SENSITIVITY',count,'BET points minimum',len(small),'materials',len({r['doi'] for r in small}),'DOIs',len(rows),'H2 points')
            for s in summ:print(' ',s)
            save_rows(out/f'Porosity_robustness_min{count}_summary.csv',summ)
    return summary
if __name__=='__main__':main()
