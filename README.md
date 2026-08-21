# TDPE-thesis

Reproducible code for comparing two-dimensional pattern entropy (TDPE) with
the SCR-TDPE variant for bearing-fault diagnosis.

## Main entry points

- `scr_tdpe_unified.py`: TDPE/SCR-TDPE feature extraction and KNN evaluation.
- `reproduce_section3_all_metrics.py`: Section 3 simulation experiments.
- `run_diagnosis_experiments.py`: repeated multi-classifier diagnosis tests.
- `run_p2_experiments.py`: t-SNE and advanced entropy comparisons.

Raw datasets and generated feature bundles are intentionally excluded from
the repository. Place the datasets locally and follow the command-line help
in each script to reproduce the experiments.
