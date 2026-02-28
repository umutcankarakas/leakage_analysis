# Sensitive Feature Analysis for Fairness

Reproducible code for the experiments in the paper on sensitive feature handling and fairness evaluation.

## Setup

Run the first cell of the notebook to install dependencies, or install manually:

```bash
pip install -r requirements.txt
# or
pip install fairlearn aif360 aequitas ucimlrepo shap scikit-posthocs
```

The notebook is self-contained: it applies a small compatibility patch to `aequitas` so preprocessing imports work even when the optional `fairgbm` native library is incompatible with your system (e.g. architecture mismatch). If aequitas preprocessing still fails, the notebook falls back to baseline for those methods so it can run from start to finish.

## Usage

Open and run `sensitive-feature.ipynb` in order. The notebook:

1. **Installs dependencies** and imports libraries.
2. **Defines preprocessing methods** (baseline, Data Repairer, Prevalence Sampling, Label Flipping, Massaging, Correlation Suppression, Feature Importance Suppression) and fairness metrics (statistical parity, equal opportunity, average odds difference, disparate impact, Theil index).
3. **Runs fairness evaluation** (`evaluate`) and **leakage evaluation** (`leakage`) over multiple datasets (Adult, German Credit, Predict Dropout, Bank Marketing, Student Performance), classifiers (Logistic Regression, SVC, Random Forest, MLP), and methods.
4. **Saves results** to CSV (e.g. `fairness_avg.csv`, `fairness_all.csv`, `leakage_avg.csv`, `leakage_all.csv`).
5. **Computes baseline feature importances** for leakage analysis and optional SHAP plots.
6. **Plots** fairness grids, leakage grids, and model accuracy (F1) grids.
7. **Runs statistical tests**: Friedman + Nemenyi post-hoc via `full_statistical_summary_v2`, and optional rank ANOVA. Exports `friedman.csv`, `pairwise.csv`, `rankings.csv`.

## Datasets

Datasets are loaded via [UCI ML Repository](https://archive.ics.uci.edu/ml/index.php) using `ucimlrepo` (IDs: 2=Adult, 144=German Credit, 697=Predict Dropout, 222=Bank Marketing, 320=Student Performance). Internet access is required on first run.

## Outputs

- `fairness_avg.csv`, `fairness_all.csv` – fairness metrics (and F1) per run, plus averages.
- `leakage_avg.csv`, `leakage_all.csv` – leakage accuracy per run, plus averages.
- `feature_importances_baseline.csv` – top features for predicting the sensitive attribute (baseline).
- `friedman.csv`, `pairwise.csv`, `rankings.csv` – statistical test results from `full_statistical_summary_v2`.
- `fairness_grid.png`, `leakage_grid.png`, `model_accuracy_grid.png` – summary figures.
- `shap_plots/` – SHAP summary plots when feature importance computation is run with plotting.

## License

See the paper and repository for license and citation information.
