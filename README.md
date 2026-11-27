# Meta-IR: Meta-Learning for Imbalanced Regression

## Introduction

Meta-Learning for Imbalanced Regression (Meta-IR) is a recommendation system designed to address imbalanced regression tasks. The goal of Meta-IR is to recommend suitable algorithms and techniques based on problem meta-features, which are used as input to the meta-classifier. The meta-classifier then suggests an optimal resampling strategy and learning algorithm, effectively creating a customized pipeline tailored to a new problem's meta-features.

## Contents
This file contains:
- **META_IR.ipynb** with the code implemented.
- **data** with the 218 datasets.
- **Recommendations.csv** with the recommendations of Meta-IR and of the baselines (Majority and Random) for each dataset.
- **MetaBase.csv** with the meta-base of the 218 datasets: meta-features and meta-targets (best model and best strategy by F1-scoreR and by SERA).
- **cluster** with the scripts used to run the experiments of the paper on the SLURM cluster (see `cluster/README.md`).

## Experimental setup

The notebook reproduces the setup used in the paper:

- 6 regressors (Bagging, Decision Tree, MLP, Random Forest, SVR and XGBoost), each tuned with a grid search;
- 7 resampling strategies (SMOGN, random undersampling, random oversampling, SMOTER, Gaussian noise, WERCS and no resampling), each evaluated with the parameter values used in the paper;
- repeated k-fold cross-validation (10 folds × 2 repetitions, `random_state=42`), evaluated with F1-scoreR and SERA (relevance threshold 0.8);
- the meta-target of each dataset is the best of the 42 pipelines (regressor + strategy), keeping the best strategy configuration of each pipeline.

## Example:

```python
def run_full_meta_ir_pipeline(folder_path):
    """
    Executes the full META_IR pipeline, including concatenation of meta-targets
    and applying independent training, model-first, and strategy-first evaluations.

    Args:
        folder_path (str): Path to the folder containing the datasets.
    """
    # Load datasets from the folder
    print(f"Loading datasets from folder: {folder_path}")
    data_sets = [os.path.join(folder_path, file) for file in os.listdir(folder_path) if file.endswith('.csv')]
    if not data_sets:
        raise ValueError("No CSV files found in the specified folder.")

    # Instantiate the META_IR class
    meta_ir = META_IR(data_sets=data_sets)

    #Installs the required R packages for the META_IR pipeline.
    print("Installing R packages...")
    meta_ir.install_rpackages()
    print("R packages installed successfully.")

    # Extract meta-features
    print("Extracting meta-features...")
    meta_features = meta_ir.meta_feature_extraction()

    # Define meta-targets
    print("Defining meta-targets...")
    meta_target = meta_ir.meta_target_definition()

    sera_meta_target = meta_target[meta_target['metric'] == 'sera']
    f1_meta_target = meta_target[meta_target['metric'] == 'f1score']

    print("Concatenating meta-targets with meta-features...")

    # Match meta-targets and meta-features by dataset name.
    m_sera = sera_meta_target[['dataset', 'model', 'strategy']].merge(meta_features, on='dataset')
    m_f1 = f1_meta_target[['dataset', 'model', 'strategy']].merge(meta_features, on='dataset')

    # Save the meta-bases so that the costly meta-target step is not lost.
    meta_target.to_csv('meta_target.csv', index=False)
    m_sera.to_csv('meta_base_sera.csv', index=False)
    m_f1.to_csv('meta_base_f1.csv', index=False)

    # Run independent training
    print("Running independent training...")
    df_independent_training = meta_ir.independent_training(m_sera)
    print("Independent training results:")
    print(df_independent_training)

    # Run model-first evaluation
    print("Running model-first evaluation...")
    df_model_first = meta_ir.model_first(m_sera)
    print("Model-first evaluation results:")
    print(df_model_first)

    # Run strategy-first evaluation
    print("Running strategy-first evaluation...")
    df_strategy_first = meta_ir.strategy_first(m_sera)
    print("Strategy-first evaluation results:")
    print(df_strategy_first)

    print("META_IR pipeline execution completed.")

# Path to the folder containing datasets
folder_path = "/content/drive/MyDrive/Colab Notebooks/ds_30"  # Replace with your folder path

# Execute the full pipeline
run_full_meta_ir_pipeline(folder_path)
```

## Dependencies:

To run this project you will need the following dependencies:

* Python >= 3.10
* pandas
* numpy
* scikit-learn
* rpy2
* smogn
* resreg
* ImbalancedLearningRegression
* UBL (R Package)
* IRon (R Package)
* uba (R Package)

Note: the R package uba (0.7.7) does not compile on R >= 4.5, so use R 4.4.x.


