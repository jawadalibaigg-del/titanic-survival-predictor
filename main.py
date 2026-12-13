"""
Titanic Survival Predictor
--------------------------
A small machine-learning project that predicts whether a Titanic passenger
survived, using ticket class, sex, age, family size and fare.

Two models are compared:
  1. Logistic Regression  (simple, easy to explain)
  2. Random Forest        (many decision trees voting together)
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_and_clean(path="data/titanic.csv"):
    """Load the CSV and keep only the columns the model needs."""
    df = pd.read_csv(path)

    # FamilySize = siblings/spouses + parents/children + the passenger.
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

    # Turn text into numbers: female = 0, male = 1.
    df["Sex"] = df["Sex"].map({"female": 0, "male": 1})

    features = ["Pclass", "Sex", "Age", "FamilySize", "Fare"]
    X = df[features]
    y = df["Survived"]  # 1 = survived, 0 = did not survive
    return X, y


def build_models():
    """Return the two models, each with its own preprocessing pipeline."""
    logistic = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),  # fill missing Age
        ("scaler", StandardScaler()),                   # same scale for all
        ("model", LogisticRegression(max_iter=1000)),
    ])

    forest = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(n_estimators=200, random_state=42)),
    ])

    return {"Logistic Regression": logistic, "Random Forest": forest}


def main():
    X, y = load_and_clean()

    # 80% data for training, 20% for testing. stratify keeps the
    # survived / not-survived ratio the same in both parts.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training rows: {len(X_train)} | Testing rows: {len(X_test)}")

    for name, model in build_models().items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        print(f"\n{name}: accuracy = {accuracy:.1%}")
        print(classification_report(y_test, predictions,
                                    target_names=["Not survived", "Survived"]))

    # Predict for one new passenger: 1st class, female, age 28,
    # travelling with 2 family members, fare 80.
    new_passenger = pd.DataFrame(
        [[1, 0, 28, 3, 80.0]],
        columns=["Pclass", "Sex", "Age", "FamilySize", "Fare"],
    )
    # Logistic Regression scored higher, so use it for the final prediction.
    best = build_models()["Logistic Regression"]
    best.fit(X_train, y_train)
    chance = best.predict_proba(new_passenger)[0][1]
    print(f"New passenger survival chance: {chance:.1%}")


if __name__ == "__main__":
    main()
