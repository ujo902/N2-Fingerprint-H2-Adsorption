#!/usr/bin/env python3
"""Recalculate reported manuscript metrics from included evaluation data.

This script does not retrain models and does not download restricted data.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

def load(root, relative):
    path = root / relative
    if not path.exists():
        raise FileNotFoundError(f"Missing required local data: {relative}")
    return pd.read_csv(path)

def near(observed, expected, label, tol=0.001):
    if abs(observed - expected) > tol:
        raise AssertionError(f"{label}: observed {observed:.6f}, expected {expected:.6f}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('.'))
    args = parser.parse_args()
    root = args.root.resolve()
    dev = load(root, 'data/processed/NIST_H2_descriptor_rich_final_clean.csv')
    oof = load(root, 'data/derived/XGB_FINAL_clean_OOF_predictions.csv')
    ext = load(root, 'data/derived/FINAL_external_632_predictions.csv')
    fair = load(root, 'data/derived/final_seven_model_common_predictions.csv')
    anchors = load(root, 'data/derived/temperature_langmuir_external_anchor_audit.csv')
    assert len(dev) == 4525 and dev['material_hashkey'].nunique() == 80
    assert len(oof) == 4525
    assert len(ext) == 632 and ext['material'].nunique() == 16 and ext['doi'].nunique() == 5
    assert len(fair) == 521 and len(anchors) == 19
    print('PASS: Development (4,525), external (632), fair comparison (521), anchors (19)')
    # External zero-shot
    y = ext['uptake_wt'].to_numpy(float)
    xgb = ext['pred_xgb'].to_numpy(float)
    r2 = r2_score(y, xgb); rmse = np.sqrt(mean_squared_error(y, xgb)); mae=mean_absolute_error(y,xgb)
    near(r2, 0.7436, 'external XGB R2')
    near(rmse, 0.4159, 'external XGB RMSE')
    near(mae, 0.3137, 'external XGB MAE')
    print(f'PASS: External XGBoost R2={r2:.4f}, RMSE={rmse:.4f}, MAE={mae:.4f}')
    expected = {
        'Median_primary': 0.068268,
        'Median_AlOH_sensitivity': 0.069432,
        'XGBoost_calibrated': 0.090582,
        'mDA_A_calibrated': 0.087187,
        'mDA_B_calibrated': 0.087207,
        'Global_Langmuir': 0.193311,
        'Temperature_Langmuir': 0.117367,
    }
    truth = fair['uptake_wt'].to_numpy(float)
    for name, target in expected.items():
        value = mean_absolute_error(truth, fair[name].to_numpy(float))
        near(value, target, f'521-point {name} MAE', tol=0.0001)
        print(f'PASS: {name}: MAE={value:.6f} wt%')
    scenarios = [
        ('data/derived/porosity_comparison_summary.csv', 2471,49,23, (0.713666,0.756003),(0.325602,0.312097)),
        ('data/derived/material_state_corrected_summary.csv',2418,46,23,(0.752330,0.761357),(0.308827,0.299716)),
        ('data/derived/material_state_corrected_published_BET_summary.csv',2418,46,23,(0.752330,0.762730),(0.308827,0.297669)),
        ('data/derived/conservative_publication_exclusion_summary.csv',2404,45,22,(0.707347,0.728377),(0.332500,0.315984)),
    ]
    for relative, n, mats, dois, r2s, maes in scenarios:
        t = load(root, relative).set_index('model')
        for i, model in enumerate(('M2_TP_3point_N2','M3_TP_BET_Vp')):
            rec=t.loc[model]
            assert int(rec['n_points']) == n and int(rec['n_materials']) == mats and int(rec['n_DOIs']) == dois
            near(float(rec['R2']),r2s[i],relative+' '+model+' R2',tol=0.0001)
            near(float(rec['MAE_wt_pct']),maes[i],relative+' '+model+' MAE',tol=0.0001)
        print('PASS: Table S10', relative)
    print('PASS: Saved-prediction evaluation checks. Full training reproduction NOT tested.')

if __name__=='__main__':
    main()
