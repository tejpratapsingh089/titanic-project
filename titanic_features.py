"""Feature engineering for the Titanic survival model.

Kept in its own module so the saved pipeline can be unpickled anywhere
(joblib stores a reference to this class, so this file must be importable).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TITLE_MAP = {
    "Mr": "Mr", "Mrs": "Mrs", "Miss": "Miss", "Master": "Master",
    "Mme": "Mrs", "Ms": "Miss", "Mlle": "Miss", "Lady": "Rare",
    "Countess": "Rare", "Dona": "Rare", "Sir": "Rare", "Don": "Rare",
    "Jonkheer": "Rare", "Dr": "Rare", "Rev": "Rare", "Col": "Rare",
    "Major": "Rare", "Capt": "Rare",
}

CATEGORICAL = ["Sex", "Embarked", "Title", "Deck"]
NUMERIC = ["Pclass", "Age", "AgeMissing", "Fare", "SibSp", "Parch",
           "FamilySize", "IsAlone", "HasCabin", "FarePerPerson"]


def extract_title(name: str) -> str:
    """'Braund, Mr. Owen Harris' -> 'Mr' (rare titles grouped to 'Rare')."""
    raw = name.split(",")[1].split(".")[0].strip()
    return TITLE_MAP.get(raw, "Rare")


class TitanicFeatures(BaseEstimator, TransformerMixin):
    """Create features and impute missing values.

    Everything data-dependent (medians, modes) is learned in `fit` on the
    training data only, so there is no leakage into validation/test folds.

    Missing-value strategy
    ----------------------
    * Age      : median by (Title, Pclass) -> fallback median by Title -> global
                 median. A binary `AgeMissing` flag is kept as a signal.
    * Cabin    : ~77% missing, so we do not impute; we use `HasCabin` and the
                 deck letter ('U' = unknown).
    * Embarked : most frequent port.
    * Fare     : median by Pclass.
    """

    def fit(self, X, y=None):
        X = X.copy()
        X["Title"] = X["Name"].map(extract_title)
        self.age_by_title_class_ = X.groupby(["Title", "Pclass"])["Age"].median()
        self.age_by_title_ = X.groupby("Title")["Age"].median()
        self.age_global_ = X["Age"].median()
        self.fare_by_class_ = X.groupby("Pclass")["Fare"].median()
        self.fare_global_ = X["Fare"].median()
        self.embarked_mode_ = X["Embarked"].mode().iloc[0]
        return self

    def _impute_age(self, row):
        if not np.isnan(row["Age"]):
            return row["Age"]
        key = (row["Title"], row["Pclass"])
        if key in self.age_by_title_class_.index and not np.isnan(self.age_by_title_class_[key]):
            return self.age_by_title_class_[key]
        v = self.age_by_title_.get(row["Title"], np.nan)
        return v if not np.isnan(v) else self.age_global_

    def transform(self, X):
        X = X.copy()
        out = pd.DataFrame(index=X.index)
        X["Title"] = X["Name"].map(extract_title)

        out["Title"] = X["Title"]
        out["Sex"] = X["Sex"].str.lower()
        out["Pclass"] = X["Pclass"].astype(int)
        out["AgeMissing"] = X["Age"].isna().astype(int)
        out["Age"] = X.apply(self._impute_age, axis=1)

        fare = X["Fare"].copy()
        fare = fare.fillna(X["Pclass"].map(self.fare_by_class_)).fillna(self.fare_global_)
        out["Fare"] = fare
        out["Embarked"] = X["Embarked"].fillna(self.embarked_mode_)

        out["SibSp"] = X["SibSp"]
        out["Parch"] = X["Parch"]
        out["FamilySize"] = X["SibSp"] + X["Parch"] + 1
        out["IsAlone"] = (out["FamilySize"] == 1).astype(int)
        out["FarePerPerson"] = out["Fare"] / out["FamilySize"]

        cabin = X["Cabin"] if "Cabin" in X else pd.Series(np.nan, index=X.index)
        out["HasCabin"] = cabin.notna().astype(int)
        out["Deck"] = cabin.fillna("U").astype(str).str[0]
        out.loc[out["Deck"] == "T", "Deck"] = "U"  # single odd record
        return out
