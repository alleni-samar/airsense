"""
experiments_xgb.py : comment faire apprendre à XGBoost une cible plus adaptée ? (phase 5)

Usage :
    python src/experiments_xgb.py
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from xgboost import XGBRegressor

from features import HORIZON, TARGET, build_features
from train import DATA_PATH, SEED, scores


class DeltaRegressor(BaseEstimator, RegressorMixin):
    """Apprend l'écart à la persistance (y - pm2_5 actuel), puis le rajoute."""
    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        self.model_ = clone(self.model).fit(X, y - X["pm2_5"])
        return self

    def predict(self, X):
        return self.model_.predict(X) + X["pm2_5"].to_numpy()


def xgb(**kwargs):
    params = dict(n_estimators=300, learning_rate=0.05, max_depth=4,
                  subsample=0.8, colsample_bytree=0.8, random_state=SEED)
    params.update(kwargs)
    return XGBRegressor(**params)


df = pd.read_csv(DATA_PATH, index_col="datetime", parse_dates=True)
data = build_features(df)
X, y = data.drop(columns=TARGET), data[TARGET]

split = int(len(data) * 0.8)
X_train, y_train = X.iloc[: split - HORIZON], y.iloc[: split - HORIZON]
X_test, y_test = X.iloc[split:], y.iloc[split:]
tscv = TimeSeriesSplit(n_splits=5, gap=HORIZON)

variants = {
    "1. XGBoost de base (erreur quadratique)": xgb(),
    "2. Objectif MAE": xgb(objective="reg:absoluteerror"),
    "3. Cible en logarithme": TransformedTargetRegressor(
        regressor=xgb(), func=np.log1p, inverse_func=np.expm1),
    "4. Écart à la persistance": DeltaRegressor(xgb()),
    "5. Écart + objectif MAE": DeltaRegressor(xgb(objective="reg:absoluteerror")),
    "6. Plus régularisé (profondeur 3)": xgb(max_depth=3, min_child_weight=10),
}

rows = []
base_cv = [mean_absolute_error(y_train.iloc[te], X_train["pm2_5"].iloc[te])
           for _, te in tscv.split(X_train)]
rows.append({"Variante": "Baseline", "CV_MAE": np.mean(base_cv), "CV_std": np.std(base_cv),
             **scores(y_test, X_test["pm2_5"])})

for name, model in variants.items():
    cv = -cross_val_score(model, X_train, y_train, cv=tscv, scoring="neg_mean_absolute_error")
    model.fit(X_train, y_train)
    rows.append({"Variante": name, "CV_MAE": cv.mean(), "CV_std": cv.std(),
                 **scores(y_test, model.predict(X_test))})
    print("OK :", name)

print("\n", pd.DataFrame(rows).round(3).to_string(index=False))