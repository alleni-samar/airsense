"""
experiments.py : quelles variables servent vraiment ? (phase 5)

Usage :
    python src/experiments.py
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from features import HORIZON, TARGET, build_features
from train import DATA_PATH, SEED, scores

df = pd.read_csv(DATA_PATH, index_col="datetime", parse_dates=True)
data = build_features(df)
X, y = data.drop(columns=TARGET), data[TARGET]

# Découpage avec une marge de 24 h : aucune cible d'entraînement ne tombe dans le test
split = int(len(data) * 0.8)
X_train, y_train = X.iloc[: split - HORIZON], y.iloc[: split - HORIZON]
X_test, y_test = X.iloc[split:], y.iloc[split:]
tscv = TimeSeriesSplit(n_splits=5, gap=HORIZON)

# Groupes de variables
LAGS = [c for c in X.columns if c.startswith("pm2_5_")]
POLLUTION = ["pm2_5", "pm10", "hour_sin", "hour_cos"] + LAGS
METEO = ["temperature", "humidity", "wind_speed", "pressure",
         "precipitation", "wind_dir_sin", "wind_dir_cos"]
CALENDRIER = ["month", "dayofweek", "is_weekend"]
SETS = {
    "pm2_5 seul": ["pm2_5"],
    "Pollution": POLLUTION,
    "Pollution + météo": POLLUTION + METEO,
    "Tout (avec calendrier)": POLLUTION + METEO + CALENDRIER,
}


def make_models():
    return {
        "Linéaire": make_pipeline(StandardScaler(), LinearRegression()),
        "XGBoost": XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4,
                                subsample=0.8, colsample_bytree=0.8, random_state=SEED),
    }


rows = []

# Baseline sur le même protocole
cv_base = [mean_absolute_error(y_train.iloc[te], X_train["pm2_5"].iloc[te])
           for _, te in tscv.split(X_train)]
rows.append({"Variables": "-", "Modèle": "Baseline", "CV_MAE": np.mean(cv_base),
             "CV_std": np.std(cv_base), **scores(y_test, X_test["pm2_5"])})

for set_name, cols in SETS.items():
    for model_name, model in make_models().items():
        cv = -cross_val_score(model, X_train[cols], y_train, cv=tscv,
                              scoring="neg_mean_absolute_error")
        model.fit(X_train[cols], y_train)
        rows.append({"Variables": set_name, "Modèle": model_name,
                     "CV_MAE": cv.mean(), "CV_std": cv.std(),
                     **scores(y_test, model.predict(X_test[cols]))})
        print(f"OK : {set_name} / {model_name}")

print("\n", pd.DataFrame(rows).round(3).to_string(index=False))
print("\nMAE de la baseline par pli :", np.round(cv_base, 2))