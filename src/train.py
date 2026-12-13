"""
train.py : entraînement, comparaison et sauvegarde du modèle final (phase 5).

Usage :
    python src/train.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from estimators import DeltaRegressor
from features import HORIZON, TARGET, build_features

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "tunis_clean.csv"
MODELS_DIR = ROOT / "models"
FINAL_NAME = "XGBoost final (écart + MAE)"


def scores(y_true, y_pred) -> dict:
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }


def make_xgb(**kwargs) -> XGBRegressor:
    params = dict(n_estimators=300, learning_rate=0.05, max_depth=4,
                  subsample=0.8, colsample_bytree=0.8, random_state=SEED)
    params.update(kwargs)
    return XGBRegressor(**params)


def main() -> None:
    df = pd.read_csv(DATA_PATH, index_col="datetime", parse_dates=True)
    data = build_features(df)
    X, y = data.drop(columns=TARGET), data[TARGET]

    # Découpage chronologique 80/20 avec une marge de 24 h (aucune cible
    # d'entraînement ne tombe dans la période de test)
    split = int(len(data) * 0.8)
    X_train, y_train = X.iloc[: split - HORIZON], y.iloc[: split - HORIZON]
    X_test, y_test = X.iloc[split:], y.iloc[split:]
    print(f"Entraînement : {X_train.index.min():%Y-%m-%d} -> {X_train.index.max():%Y-%m-%d} ({len(X_train)} lignes)")
    print(f"Test         : {X_test.index.min():%Y-%m-%d} -> {X_test.index.max():%Y-%m-%d} ({len(X_test)} lignes)\n")

    tscv = TimeSeriesSplit(n_splits=5, gap=HORIZON)
    rows = []

    # Baseline : PM2.5(t+24h) prédit par PM2.5(t)
    base_cv = np.mean([mean_absolute_error(y_train.iloc[te], X_train["pm2_5"].iloc[te])
                       for _, te in tscv.split(X_train)])
    rows.append({"Modèle": "Baseline (persistance)", "CV_MAE": base_cv,
                 **scores(y_test, X_test["pm2_5"])})

    models = {
        "Régression linéaire": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
        "XGBoost (base)": make_xgb(),
        FINAL_NAME: DeltaRegressor(make_xgb(objective="reg:absoluteerror")),
    }

    fitted = {}
    for name, model in models.items():
        print(f"Entraînement : {name} ...")
        cv_mae = -cross_val_score(model, X_train, y_train, cv=tscv,
                                  scoring="neg_mean_absolute_error").mean()
        model.fit(X_train, y_train)
        rows.append({"Modèle": name, "CV_MAE": cv_mae,
                     **scores(y_test, model.predict(X_test))})
        fitted[name] = model

    results = pd.DataFrame(rows).round(3)
    print("\n=== Résultats (jeu de test) ===")
    print(results.to_string(index=False))

    imp = pd.Series(fitted[FINAL_NAME].feature_importances_, index=X.columns)
    print(f"\nTop 8 variables ({FINAL_NAME}) :")
    print(imp.sort_values(ascending=False).head(8).round(3).to_string())

    # Modèle livré au dashboard : même recette, ré-entraîné sur TOUTES les données
    # (les métriques ci-dessus viennent du modèle entraîné sur le passé seulement)
    final_model = clone(models[FINAL_NAME]).fit(X, y)

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": final_model, "features": list(X.columns), "name": FINAL_NAME},
                MODELS_DIR / "best_model.joblib")
    results.to_csv(MODELS_DIR / "metrics.csv", index=False)
    print(f"\nSauvegardé : {MODELS_DIR / 'best_model.joblib'} et metrics.csv")


if __name__ == "__main__":
    main()