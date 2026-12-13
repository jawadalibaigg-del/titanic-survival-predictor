# Titanic Survival Predictor 🚢

A small machine-learning project that predicts whether a Titanic passenger
survived, using ticket class, sex, age, family size and fare.

## What it does
- Loads the classic Titanic passenger dataset (891 passengers).
- Cleans the data: builds a `FamilySize` feature and converts `Sex` to numbers.
- Trains two models and compares them:
  - **Logistic Regression** — 81.6% accuracy
  - **Random Forest** — 80.4% accuracy
- Predicts the survival chance for a new passenger
  (1st class, female, age 28 → **92.5%**).

## Concepts used
- Train/test split (80/20) with `stratify`
- Missing-value imputation (median)
- Feature scaling with `StandardScaler`
- Scikit-learn `Pipeline`
- Accuracy, precision, recall and F1-score

## Run it
```bash
pip install -r requirements.txt
python main.py
```

## Files
- `main.py` — the full project code
- `data/titanic.csv` — passenger dataset
- `requirements.txt` — Python packages needed

Built by Jawad Alam while learning machine learning.
