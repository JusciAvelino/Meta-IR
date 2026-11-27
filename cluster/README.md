# Meta-IR: experiment scripts

This folder contains the scripts used to run the experiments reported in:

> J. G. Avelino, G. D. C. Cavalcanti, R. M. O. Cruz. *Imbalanced regression pipeline recommendation*. Machine Learning, 114(6), 2025.

The scripts are kept as they were run on the SLURM cluster, so that the results in the paper can be reproduced. For a packaged version of Meta-IR that trains the meta-models and recommends pipelines for new datasets, see [MetaIR-Framework](https://github.com/JusciAvelino/MetaIR-Framework).

## Pipeline

1. **Base-level experiments** (`experiments/`). For each resampling strategy and regressor, every dataset in `data/` is evaluated with repeated k-fold cross-validation (10 folds × 2 repetitions, `random_state=42`) and a grid search over the regressor's hyperparameters. The predictions of each fold are saved as CSV files.
   - Strategies: GN (Gaussian noise), RO (random oversampling), RU (random undersampling), SG (SMOGN), SMT (SMOTER), WC (WERCS) and NONE (no resampling).
   - Regressors: BG (Bagging), DT (Decision Tree), MLP, RF (Random Forest), SVM (SVR) and XG (XGBoost).
   - GN, RO, SG, SMT and WC have one script per regressor (`resample<STRATEGY>-<REGRESSOR>.py`). RU and NONE have one script that runs all six regressors.
   - Before resampling, each training fold is written to and read back from a CSV file, so that the target column has a string name (`"0"`), as required by the resampling libraries.
2. **Cluster jobs** (`jobs/`). One SLURM script per experiment script (Python 3.10).
3. **Aggregation** (`results/aggregate_results.R`). Reads the saved predictions and computes F1-scoreR and SERA (mean and standard deviation over the 20 folds) for each dataset and configuration.
4. **Meta-features** (`meta_features/meta-features.R`). Complexity measures from the ECoL package (linearity, dimensionality, correlation and smoothness, summarised by mean, min, max and sd).
5. **Meta-learning** (`meta_learning/meta_aprendizado.py`). Leave-one-out evaluation of the Random Forest meta-classifier on the meta-base (`MetaBase.csv` in the root of the repository).
6. **Runtime** (`runtime/time.py`). Measures training and test time of the pipelines.

## Requirements

Python 3.10 with pandas, numpy, scikit-learn, xgboost, smogn, resreg and ImbalancedLearningRegression; R with the packages ECoL, IRon, uba and UBL.

## Notes on running the scripts

The scripts contain the paths used on the cluster and on the author's machine. Before running them elsewhere:

- Datasets are read from `data/*.csv`, with the target in the first column (`target` in the R scripts).
- Predictions are written to `/project/def-menelau/jga/NEW/<STRATEGY>/...`. Replace this prefix with a local folder.
- `results/aggregate_results.R` reads datasets and predictions from `/home/juscimara/Documentos/NOVOSRESULTADOS/...`. Replace these paths with the local ones.
- The SLURM scripts load modules and a virtual environment specific to the cluster.

## Citation

```bibtex
@article{avelino2025imbalanced,
  title   = {Imbalanced regression pipeline recommendation},
  author  = {Avelino, Juscimara G. and Cavalcanti, George D. C. and Cruz, Rafael M. O.},
  journal = {Machine Learning},
  volume  = {114},
  number  = {6},
  year    = {2025}
}
