"""Command-line inference.

Usage:
    python predict.py                      # runs built-in example passengers
    python predict.py passengers.csv       # CSV with raw Kaggle-style columns
"""
import sys
import joblib
import pandas as pd

MODEL_PATH = "titanic_model.joblib"
REQUIRED = ["Pclass", "Name", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin", "Embarked"]


def predict(df: pd.DataFrame, model=None) -> pd.DataFrame:
    model = model or joblib.load(MODEL_PATH)
    df = df.copy()
    for col in REQUIRED:                       # tolerate missing optional columns
        if col not in df:
            df[col] = None
    proba = model.predict_proba(df[REQUIRED])[:, 1]
    out = df[["Name"]].copy()
    out["survival_probability"] = proba.round(3)
    out["prediction"] = ["Survived" if p >= 0.5 else "Died" for p in proba]
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1:
        data = pd.read_csv(sys.argv[1])
    else:
        data = pd.DataFrame([
            {"Pclass": 1, "Name": "Allen, Mrs. Eleanor", "Sex": "female", "Age": 35, "SibSp": 1, "Parch": 0,
             "Fare": 83.5, "Cabin": "C85", "Embarked": "S"},
            {"Pclass": 3, "Name": "Smith, Mr. John", "Sex": "male", "Age": None, "SibSp": 0, "Parch": 0,
             "Fare": 7.75, "Cabin": None, "Embarked": "Q"},
        ])
    print(predict(data).to_string(index=False))
