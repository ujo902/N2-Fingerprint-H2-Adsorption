# Data provenance and publication scope

The dataset contains processed adsorption records collected from published scientific literature and NIST-derived sources. The `data/processed/` folder represents the development dataset; `data/porosity_inputs/` includes inputs to the conventional-porosity benchmark; and `data/derived/` includes out-of-fold/external predictions and compact evaluation summaries that are needed for an independent reviewer to recalculate reported metrics.

**Redistribution caveat:** The inclusion of records in this audit bundle does not demonstrate that redistribution of each original publisher-sourced adsorption trace is permitted. Publication/source attribution is retained in the relevant dataset DOI and provenance fields. Prior to public release, validate the reuse conditions and obtain permissions where required. If permissions cannot be established, provide these datasets through a journal-approved confidential reviewer channel or implement a lawful access/reconstruction pathway.

SHA-256 checksums in `data/SHA256SUMS.csv` identify the exact dataset snapshots verified by `scripts/check_data_integrity.py`.

The 4,525-observation frozen development population is distinct from the 4,472-observation material-state audit branch; the latter does not replace the primary evaluation cohort.
