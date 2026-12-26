"""Data loading, preprocessing and model evaluation for the insurance fraud detection app."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
# Identifiers and raw dates carry no general signal and would only let a model memorise single claims.
DROP = ["policy_number", "policy_bind_date", "incident_date", "insured_zip", "incident_location", "_c39"]


def load_data():
    here = Path(__file__).parent
    path = next(p for p in (here / "data" / "insurance_claims.csv", here / "insurance_claims.csv") if p.exists())
    df = pd.read_csv(path).drop(columns=DROP, errors="ignore")
    y = (df.pop("fraud_reported") == "Y").astype(int)
    return df, y


def make_models(X: pd.DataFrame) -> dict:
    num = X.select_dtypes("number").columns.tolist()
    cat = X.select_dtypes(exclude="number").columns.tolist()

    def prep(scale: bool):
        return ColumnTransformer(
            [("num", StandardScaler() if scale else "passthrough", num), ("cat", OneHotEncoder(handle_unknown="ignore"), cat)]
        )

    return {
        "Logistic regression": Pipeline(
            [("prep", prep(True)), ("clf", LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced"))]
        ),
        "Random forest": Pipeline(
            [
                ("prep", prep(False)),
                ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1)),
            ]
        ),
        "Gradient boosting": Pipeline([("prep", prep(False)), ("clf", GradientBoostingClassifier(random_state=SEED))]),
    }


def compare_models(X, y, models: dict) -> pd.DataFrame:
    """5-fold stratified cross-validation. Returns mean and standard deviation of ROC AUC, plus average precision."""
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows = {}
    for name, model in models.items():
        s = cross_validate(model, X, y, cv=cv, scoring={"auc": "roc_auc", "ap": "average_precision"})
        rows[name] = {"ROC AUC": s["test_auc"].mean(), "AUC std": s["test_auc"].std(), "Average precision": s["test_ap"].mean()}
    return pd.DataFrame(rows).T


def split(X, y):
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)


if __name__ == "__main__":
    X, y = load_data()
    print(f"{len(X)} claims, {y.mean():.1%} fraud")
    print(compare_models(X, y, make_models(X)).round(3))
