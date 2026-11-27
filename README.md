# Nitrogen adsorption fingerprints for hydrogen uptake prediction

Research code and associated analysis datasets for the manuscript **“Nitrogen Adsorption Fingerprints Enable Transferable Machine-Learning Prediction of Hydrogen Uptake across Porous Materials.”**

This repository provides the original research notebooks and analysis scripts, together with the processed development dataset, supplementary porosity inputs, and **derived prediction datasets required to independently calculate the reported evaluation metrics**. It contains **no pre-rendered figures and no `results/` directory**. Figures and computational outputs may be generated locally as needed.

## Quick start

Python 3.11 is recommended. From the repository root:

```bash
python -m pip install -r requirements.txt
python scripts/verify_all.py
```

The final command verifies dataset SHA-256 checksums, checks script and notebook structures, and recalculates the primary reported external XGBoost statistics, the seven-way 521-observation comparison, and the corrected conventional-porosity benchmark summaries. A passing run will end with `ALL SUPPORTED VERIFICATIONS PASSED.`

## Repository layout

- `data/processed/`: processed development observations (4,525 rows) and N₂ porosity inputs.
- `data/porosity_inputs/`: matched descriptors required by the porosity-analysis scripts.
- `data/derived/`: derived out-of-fold and external prediction datasets, the fair-baseline comparison, and compact porosity-summary inputs. These are **data used to recalculate results**, not figure files.
- `scripts/`: original model and sensitivity-analysis source code plus tested calculation-verification scripts.
- `notebooks/`: research history for data cleaning, DOI validation, model training, external validation, and supporting analyses.
- `DATA_PROVENANCE.md`, `DATA_LICENSE.md`: source attribution, copyright, and redistribution caveats.

## Evaluation cohorts and numerical checks

| Cohort | Observations | Purpose |
|---|---:|---|
| Development | 4,525 | DOI-grouped internal study (80 materials) |
| External | 632 | Zero-shot external evaluation (16 materials, 5 publications) |
| External anchors | 19 | Isotherm-wise calibration observations |
| Fair comparison | 521 | Matched non-anchor low-pressure comparison |

The verification script checks the external XGBoost scores (R² 0.7436, RMSE 0.4159 wt%, MAE 0.3137 wt%), seven-model low-pressure errors and the four conventional-porosity scenarios in Supplementary Table S10.

### Verified reproducibility boundary

**The command above recalculates metrics from the supplied prediction data. It does not refit every trained model.** The original Jupyter notebooks and model scripts remain available for methodological inspection and further experiments, but an end-to-end full retraining pipeline has **not been independently demonstrated** from a fresh clone. Some historical notebooks contain local-directory references and previously executed state. Do not interpret the verified metrics as evidence that all notebook cells can be rerun unattended.

The provided `data/derived/` values are the original numerical prediction data and are intentionally necessary for verification. No fabricated predictions or figures were introduced.

## Conventional-porosity calculations

The `scripts/porosity_benchmark.py` and `scripts/porosity_source_audit.py` implementations describe the BET/porosity comparison and material-state corrections. Their original XGBoost refits may differ modestly across machine-learning package versions. The repository includes the matched analysis inputs and exact published evaluation snapshots as derived data, so the reported summaries can be checked independently of package-version drift.

## Data use and licensing

The MIT `LICENSE` applies only to original code owned by its contributors. NIST- and literature-derived records are **not automatically licensed under MIT**. See `DATA_PROVENANCE.md` and `DATA_LICENSE.md` before making a data-containing GitHub repository public. If redistribution rights are unresolved, distribute the full package confidentially to authorized journal reviewers rather than publishing the underlying data unrestrictedly.

## Citation

Please cite the associated manuscript and consult `CITATION.cff` for citation metadata. DOI fields can be added when an archival release is available.
