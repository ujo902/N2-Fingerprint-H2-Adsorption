"""Re-run nested DOI-grouped XGBoost on 77 corrected materials with ORIGINAL outer folds.

Run from any working directory:
    python material_state_nested_cv_sensitivity.py --root "Z:\\Machine Learning Works\\NIST_H2_ML"

Follows 05_ml_baseline.ipynb cells 145-151 with saved ORIGINAL outer DOI folds:
    Outer GroupKFold(5) by DOI, inner GroupKFold(4) by DOI,
    RandomizedSearchCV(n_iter=30, scoring='neg_root_mean_squared_error',
                       random_state=42), XGBRegressor(random_state=42).

It does not overwrite the original main-model results or trained model.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor

FEATURES = [
    "temperature_K",
    "log_pressure",
    "n2_uptake_0p1_mmol_g",
    "n2_uptake_0p3_mmol_g",
    "n2_uptake_0p9_mmol_g",
]
TARGET = "uptake_wt_pct"
PARAM_GRID = {
    "n_estimators": [200, 400, 600, 800],
    "max_depth": [2, 3, 4, 5, 6],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "min_child_weight": [1, 2, 4, 6],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "reg_lambda": [0.5, 1.0, 2.0, 5.0],
    "reg_alpha": [0.0, 0.01, 0.1, 0.5],
}


def main(root: Path):
    infile = root / "results" / "porosity" / "H2_development_corrected_77materials.csv"
    outdir = root / "results" / "porosity" / "main77_original_outer_folds"
    if not infile.is_file():
        raise FileNotFoundError(f"Corrected source data not found: {infile}")
    df = pd.read_csv(infile)
    needed = FEATURES + [TARGET, "doi", "material_hashkey", "isotherm_id"]
    missing = [col for col in needed if col not in df.columns]
    if missing:
        raise ValueError(f"Required columns missing: {missing}")
    if df[needed].isna().any().any():
        print("NaN counts:", df[needed].isna().sum().loc[lambda s: s.gt(0)].to_dict())
        raise ValueError("Null values in modeling columns. Resolve before fitting.")
    if len(df) != 4472 or df.material_hashkey.nunique() != 77 or df.doi.nunique() != 35:
        raise ValueError("Dataset count unexpected: verify the corrected development data.")
    pd_pairs = df.loc[df.doi.astype(str).str.lower().eq('10.1039/c3ra45983g'), 'material_name']
    forbidden = {'1wt% PdCl2/MIL-101', '3wt% PdCl2/MIL-101', '5wt% PdCl2/MIL-101'}
    if pd_pairs.isin(forbidden).any():
        raise ValueError('Mispaired PdCl2 material rows still present.')

    # Before saving, explicitly discard any old out-of-fold fields.
    df = df.drop(columns=['fold', 'prediction', 'residual'], errors='ignore').reset_index(drop=True)
    outdir.mkdir(parents=True, exist_ok=True)

    # Retrieve ORIGINAL outer DOI assignments from the original validated OOF file.
    # This avoids changing the test DOI groups after removing three bad materials.
    original = pd.read_csv(root / 'results' / 'XGB_FINAL_clean_OOF_predictions.csv',
                           usecols=['doi', 'fold'])
    if original.groupby('doi')['fold'].nunique().max() != 1:
        raise ValueError('The original folds are inconsistent within a DOI.')
    original_map = original.drop_duplicates('doi').set_index('doi')['fold']
    if set(df.doi) - set(original_map.index):
        raise ValueError('One or more corrected DOIs are missing from original folds.')
    original_folds = df.doi.map(original_map).astype(int).to_numpy()
    assert set(original_folds) == {1, 2, 3, 4, 5}
    for k in range(1, 6):
        test_dois = set(df.loc[original_folds == k, 'doi'])
        train_dois = set(df.loc[original_folds != k, 'doi'])
        assert not test_dois.intersection(train_dois)

    print('Comparison: original DOI outer folds preserved on 77 materials.', flush=True)
    print('Rows:', len(df), 'DOIs:', df.doi.nunique(), flush=True)
    print('Original fold test rows:',
          {k: int((original_folds == k).sum()) for k in range(1, 6)}, flush=True)

    oof = np.full(len(df), np.nan)
    fold_ids = np.full(len(df), -1, dtype=int)
    fold_rows, best_rows = [], []
    for fold in range(1, 6):
        tr = np.flatnonzero(original_folds != fold)
        te = np.flatnonzero(original_folds == fold)
        train = df.iloc[tr]
        test = df.iloc[te]
        assert set(train.doi).isdisjoint(set(test.doi)), 'DOI leakage detected.'
        base = XGBRegressor(objective='reg:squarederror', random_state=42, n_jobs=1)
        search = RandomizedSearchCV(
            estimator=base,
            param_distributions=PARAM_GRID,
            n_iter=30,
            scoring='neg_root_mean_squared_error',
            cv=GroupKFold(n_splits=4),
            random_state=42,
            n_jobs=-1,
            verbose=0,
        )
        search.fit(train[FEATURES], train[TARGET], groups=train['doi'])
        pred = search.best_estimator_.predict(test[FEATURES])
        oof[te] = pred
        fold_ids[te] = fold
        abs_error = abs(test[TARGET].to_numpy() - pred)
        material_mae = (pd.DataFrame({
            'material_hashkey': test.material_hashkey.to_numpy(),
            'absolute_error': abs_error,
        }).groupby('material_hashkey')['absolute_error'].mean().mean())
        fold_stats = {
            'fold': fold,
            'R2': float(r2_score(test[TARGET], pred)),
            'RMSE': float(np.sqrt(mean_squared_error(test[TARGET], pred))),
            'MAE': float(mean_absolute_error(test[TARGET], pred)),
            'material_balanced_MAE': float(material_mae),
            'test_rows': len(te),
            'test_materials': test.material_hashkey.nunique(),
            'test_DOIs': test.doi.nunique(),
        }
        fold_rows.append(fold_stats)
        best_rows.append({'fold': fold, **search.best_params_, 'inner_CV_RMSE': float(-search.best_score_)})
        print(f"Fold {fold}/5 complete: rows={len(te)}, DOIs={test.doi.nunique()}, "
              f"R2={fold_stats['R2']:.4f}, RMSE={fold_stats['RMSE']:.4f}, "
              f"MAE={fold_stats['MAE']:.4f}", flush=True)

    if not np.isfinite(oof).all() or (fold_ids < 1).any():
        raise RuntimeError('Some observations did not receive out-of-fold predictions.')
    all_fold = pd.DataFrame(fold_rows)
    summary = {
        'n_rows': len(df),
        'n_materials': df.material_hashkey.nunique(),
        'n_DOIs': df.doi.nunique(),
        'n_isotherms': df.isotherm_id.nunique(),
        'pooled_R2': float(r2_score(df[TARGET], oof)),
        'pooled_RMSE_wt_pct': float(np.sqrt(mean_squared_error(df[TARGET], oof))),
        'pooled_MAE_wt_pct': float(mean_absolute_error(df[TARGET], oof)),
        'mean_fold_material_balanced_MAE_wt_pct': float(all_fold.material_balanced_MAE.mean()),
    }
    oof_df = df.copy()
    oof_df['fold'] = fold_ids
    oof_df['prediction'] = oof
    oof_df['residual'] = oof_df[TARGET] - oof
    oof_df.to_csv(outdir / 'XGB_main77_nested_DOI_OOF_predictions.csv', index=False)
    all_fold.to_csv(outdir / 'XGB_main77_nested_DOI_fold_metrics.csv', index=False)
    pd.DataFrame(best_rows).to_csv(outdir / 'XGB_main77_nested_DOI_best_params.csv', index=False)
    with (outdir / 'XGB_main77_nested_DOI_summary.json').open('w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print('\n=== CORRECTED MAIN NESTED DOI-GROUPED XGBOOST ===')
    for key, val in summary.items():
        print(f'{key}: {val}')
    print('\nResults saved to:', outdir)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, type=Path, help='Root folder of NIST_H2_ML')
    args = ap.parse_args()
    main(args.root)
