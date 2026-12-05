# DensePulmoNet: Explainable Deep Learning for Pulmonary Embolism Detection

This repository provides the reproducible dataset partitioning scripts, exact slice-level partition manifests (`random_state = 42`), and the DenseNet-169 training and evaluation pipeline for our study on Pulmonary Embolism (PE) detection using the RSNA CTPA dataset.

## Repository Contents

* **`splits.py`**: Deterministic Python script used to generate all primary development and disjoint multi-scale evaluation partitions from the balanced RSNA slice repository (`trainBalanceado.csv`, 124,006 slices across 7,101 unique examinations) using `random_state = 42`.
* **`primary_20000_splits_seed42.csv`**: Combined manifest of the 20,000-slice primary development cohort.
  * `train_16000.csv` (16,000 slices: 8,000 PE+, 8,000 PE-)
  * `val_2000.csv` (2,000 slices: 1,000 PE+, 1,000 PE-)
  * `test_2000.csv` (2,000 primary held-out test slices: 1,000 PE+, 1,000 PE-)
* **Disjoint Multi-Scale Evaluation Subsets** (sampled from the remaining 104,006 unused slices with `random_state = 42`):
  * `external_test_1500.csv` (1,500 slices)
  * `external_test_4000.csv` (4,000 slices)
  * `external_test_20000.csv` (20,000 slices)
  * `external_test_42000.csv` (42,000 slices)
* **`DensePulmonet.py`**: Clean Python script containing the DenseNet-169 architecture, deterministic seed setup (`SEED = 42`), training callbacks, and evaluation metrics.

## Reproducibility

All data splits, weight initializations, data generators, and dropout layers use a fixed seed (`SEED = 42`) to ensure full experimental reproducibility.
