"""Conventional porosity source verification and clean DOI-grouped benchmark.

Usage:
  python porosity_source_audit.py --input-dir <directory> --output-dir <directory>

Requires porosity_benchmark.py alongside this script, and input CSVs:
  NIST_N2_BET_point_table.csv, NIST_valid_BET_descriptors.csv,
  XGB_FINAL_clean_OOF_predictions.csv

Evidence from primary articles:
  10.1021/acs.jpcc.5b02861, Table 1: Cr-MIL-101 3800, MIL-101FF(Cr)
  2500, Cl@Cr-MIL-101 1650 m²/g; pore volumes 2.09,1.35,1.46 cm³/g.
  10.1039/c3ra45983g, Table 1: parent MIL-101 3190 m²/g; pore vol 1.59.
  Its Figure 2 describes N2 for PdCl2/MIL-101, but its Figure 8 and
  Table 2 give H2 for *reduced Pd/MIL-101*, not PdCl2/MIL-101.
  Hence the three PdCl2-labeled entries cannot be paired with N2 precursors.

Do not mistake publication-level BET verification of 4 matching materials
for source verification of remaining automatically fitted BET descriptors.
"""
import argparse
from pathlib import Path
import csv
import numpy as np
from scipy.stats import wilcoxon
from porosity_benchmark import read_rows, save_rows, compute_bet, do_cv, paired_CI

ACS='10.1021/acs.jpcc.5b02861'; RSC='10.1039/c3ra45983g'
# (DOI, material label): (source BET area m²/g, source pore volume cm³/g, source table)
PUBLISHED={
 (ACS,'Cr-MIL(101)'):(3800,2.09,'Berdonosova et al., Table 1'),
 (ACS,'MIL-101FF(Cr)'):(2500,1.35,'Berdonosova et al., Table 1'),
 (ACS,'MIL-101(Cl@Cr)'):(1650,1.46,'Berdonosova et al., Table 1'),
 (RSC,'MIL-101'):(3190,1.59,'Qin et al., Table 1'),
 (RSC,'1wt% PdCl2/MIL-101'):(3038,1.53,'Qin et al., Table 1, precursor PdCl2'),
 (RSC,'3wt% PdCl2/MIL-101'):(2850,1.46,'Qin et al., Table 1, precursor PdCl2'),
 (RSC,'5wt% PdCl2/MIL-101'):(2511,1.27,'Qin et al., Table 1, precursor PdCl2'),
}
BAD={(RSC,n) for n in ['1wt% PdCl2/MIL-101','3wt% PdCl2/MIL-101','5wt% PdCl2/MIL-101']}

def perform(label, dev, fits, out):
    rows, summ, folds, pred, paired=do_cv(dev,fits,model_names=['M1_TP_N2_0p9','M2_TP_3point_N2','M3_TP_BET_Vp','M2_plus_BET'])
    save_rows(out/f'{label}_summary.csv',summ)
    save_rows(out/f'{label}_doi_paired_errors.csv',paired)
    save_rows(out/f'{label}_oof_predictions.csv',pred)
    print('\n===',label,'===')
    print(f'Materials: {len(set(r["material_hashkey"] for r in rows))}, DOIs: {len(set(r["doi"] for r in rows))}, H2 measurements: {len(rows)}')
    for r in summ:print(f'{r["model"]}: R2={r["R2"]:.4f}, RMSE={r["RMSE_wt_pct"]:.4f}, MAE={r["MAE_wt_pct"]:.4f}')
    if paired:
        diff=np.array([r['M3_minus_M2_MAE_wt_pct'] for r in paired],float)
        print(f'M3-M2 mean DOI MAE difference: {diff.mean():+.5f}; Wilcoxon p={wilcoxon(diff).pvalue:.5f}; DOI bootstrap CI={np.round(paired_CI(paired)["doi_bootstrap_CI95"],5)}')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input-dir',default='data/porosity_inputs')
    p.add_argument('--output-dir',default='results/porosity_benchmark/source_checked')
    a=p.parse_args();out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    inp=Path(a.input_dir)
    n2=read_rows(inp/'NIST_N2_BET_point_table.csv')
    dev=read_rows(inp/'XGB_FINAL_clean_OOF_predictions.csv')
    old=read_rows(inp/'NIST_valid_BET_descriptors.csv')
    fits,_=compute_bet(n2,dev,old)
    # Publish exact source-vs-derived comparison; a match of experimental state is essential
    comp=[]
    for r in fits:
        key=r['doi'],r['material_name']
        if key not in PUBLISHED: continue
        bet,v,reference=PUBLISHED[key]
        is_bad=key in BAD
        comp.append({'doi':r['doi'],'material_name':r['material_name'],
           'material_state_matched':not is_bad,
           'published_BET_m2_g':bet,'digitized_BET_m2_g':r['BET_area_m2_g'],
           'BET_difference_pct':100*(float(r['BET_area_m2_g'])/bet-1),
           'published_pore_volume_cm3_g':v,'source_table':reference,
           'data_quality_note':('H2 on metallic Pd/MIL-101 but N2 on PdCl2/MIL-101' if is_bad else 'Material state matched by article description')})
    save_rows(out/'source_BET_comparison_and_material_state.csv',comp)
    print('Source-area audit (published vs digitized BET):')
    for r in comp:
        print(f'{r["material_name"]}: published={r["published_BET_m2_g"]}, fitted={float(r["digitized_BET_m2_g"]):.1f}, deviation={r["BET_difference_pct"]:+.1f}%, state_matched={r["material_state_matched"]}')
    # Scenario A: same calculated BET scheme; only delete incorrect material-state pairings
    clean=[r.copy() for r in fits if (r['doi'],r['material_name']) not in BAD]
    clean_dev=[r for r in dev if (r['doi'],r['material_name']) not in BAD]
    print('\nRemoved H2 rows:',len(dev)-len(clean_dev),'for 3 PdCl2 precursor/palladium metal mismatches.')
    perform('clean46_digitized_BET',clean_dev,clean,out)
    # Scenario B: four source-confirmed matching materials use reported BET. All other fit candidates retain their derived BET.
    hybrid=[r.copy() for r in clean]
    for r in hybrid:
        k=(r['doi'],r['material_name'])
        if k in PUBLISHED: r['BET_area_m2_g']=PUBLISHED[k][0]
    perform('clean46_four_published_BET',clean_dev,hybrid,out)
    # Conservative sensitivity: remove the entire potentially affected publication
    conservative=[r for r in hybrid if r['doi']!=RSC]
    dev_conservative=[r for r in clean_dev if r['doi']!=RSC]
    perform('conservative45_no_RSC_DOI',dev_conservative,conservative,out)
    print('\nCAUTION: The remaining automatically fitted BET descriptors are not independently source-verified. This is a sensitivity/audit step, not final approval of the 49-candidate benchmark.')
