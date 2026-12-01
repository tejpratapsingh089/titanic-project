# Titanic Survival Prediction

Predicts passenger survival on the Titanic with an emphasis on **feature engineering**, **missing-value handling** and **explainability (SHAP)**.

Dataset: Kaggle *Titanic survival datasets* (891 labelled passengers).

## Files
| File | Purpose |
|---|---|
| `titanic_survival.ipynb` | Full workflow: EDA, features, imputation, models, metrics, SHAP, saving, inference |
| `titanic_features.py` | Feature-engineering / imputation transformer (**must be importable to load the model**) |
| `titanic_model.joblib` | Saved end-to-end pipeline (features -> encoding -> XGBoost), accepts raw passenger data |
| `predict.py` | Command-line / importable inference |
| `train.csv` | Data used (Kaggle Titanic training set) |
| `metrics.json` | CV + test metrics |
| `requirements.txt` | Package versions used |

## Approach
**Engineered features:** `Title` (from name), `FamilySize`, `IsAlone`, `HasCabin`, `Deck`, `FarePerPerson`, `AgeMissing`.

**Missing data**
- *Age* (20%): median by (Title, Pclass), with fallbacks; plus an `AgeMissing` flag.
- *Cabin* (77%): not imputed; converted to `HasCabin` + `Deck` (`U` = unknown).
- *Embarked*: most frequent port. *Fare*: median by class.
- All statistics are learned on training data only (inside the pipeline, no leakage).

**Models:** Logistic Regression, Random Forest, XGBoost. 80/20 stratified split; 5-fold CV and grid search on the 80%. The deployed model is chosen by **CV AUC** (XGBoost); the test set is used only for final reporting. The saved model is refit on all 891 rows.

## Results
| Model | CV AUC | Test accuracy | Test F1 | Test AUC |
|---|---|---|---|---|
| Logistic Regression | 0.871 | 0.849 | 0.800 | 0.874 |
| Random Forest | 0.885 | 0.804 | 0.729 | 0.844 |
| **XGBoost (selected)** | **0.895** | 0.782 | 0.693 | 0.833 |

Caveat: the test set has only 179 rows (about +/-3 pts standard error), so model differences are within noise; logistic regression is a strong, simpler baseline here. Typical performance on this dataset is ~80-85% accuracy.

**Explainability:** top SHAP drivers are `Title_Mr`, `FarePerPerson`, `Age`, `Pclass`, `Sex`, `Fare`, `FamilySize`. Plots (importance, permutation importance, SHAP summary and per-passenger waterfalls) are in the notebook.

## Setup & inference
```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute titanic_survival.ipynb   # re-run everything
python predict.py                    # built-in examples
python predict.py passengers.csv     # your own CSV
```
```python
import joblib, pandas as pd
model = joblib.load("titanic_model.joblib")      # titanic_features.py must be in the same folder
passenger = pd.DataFrame([{
    "Pclass": 1, "Name": "Allen, Mrs. Eleanor", "Sex": "female", "Age": 35,
    "SibSp": 1, "Parch": 0, "Fare": 83.5, "Cabin": "C85", "Embarked": "S"}])
print(model.predict_proba(passenger)[:, 1])      # ~0.97 survival probability
```
Input columns: `Pclass, Name, Sex, Age, SibSp, Parch, Fare, Cabin, Embarked` (`Age` and `Cabin` may be missing; `Name` should look like `"Last, Title. First"`).
