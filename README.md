# Toyota Corolla — Tree-Based Regression & Classification

Clean, reproducible workflows showing **tree-based regression** and **classification** on the Toyota Corolla dataset. Includes notebooks for exploration and scripts for repeatable training/evaluation.

## Highlights
- Decision Tree–based workflows for regression and classification
- Clear separation of **notebooks** (exploration) and **CLI scripts** (reproducible runs)
- Solid evaluation: CV on train, holdout metrics, helpful plots
- Lightweight tests and simple project structure

## Data
Place the dataset in `data/ToyotaCorolla.csv` (original UCI Machine Learning Repository variant). Adjust `--input` if using a different path.

## Quickstart
```bash
# Create a virtual environment and install deps
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# (Recommended) Make the package importable
pip install -e .
```

## Notebooks
Open in JupyterLab and run top-to-bottom:
- `notebooks/0-preprocessing.ipynb`
- `notebooks/1-regression.ipynb`
- `notebooks/2-Classification (Balanced, Reproduced).ipynb`

## CLI Usage
Show options:
```bash
python -m toyota_tree.train_regressor --help
python -m toyota_tree.train_classifier --help
```

Train examples:
```bash
# Regression
python -m toyota_tree.train_regressor   --input data/ToyotaCorolla.csv --target Price --test-size 0.2 --seed 42

# Classification (with optional balancing)
python -m toyota_tree.train_classifier   --input data/ToyotaCorolla.csv --target price_bin --balance none
```

### Class balancing (optional)
`--balance {none,class_weight,over,under,smote}`  

Resampling (when used) is applied **only to training folds** within CV.

**Tip:** If you bin `Price` by tertiles or by the median, classes are usually near-balanced—start with `--balance none`. Use `class_weight`/`smote` only if bins end up skewed.

## Evaluation & Plots
- Regression: RMSE/MAE, feature importance
- Classification: accuracy, balanced accuracy, macro-F1, confusion matrix

## Structure
```
toyota-tree-workflow/
├── data/
├── notebooks/
├── src/toyota_tree/        # train_* scripts, utilities, tests
├── requirements.txt
├── pyproject.toml
└── README.md
```