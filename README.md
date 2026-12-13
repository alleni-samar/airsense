# 🌫️ AirSense : prédiction de la qualité de l'air à Tunis

Projet de la matière **Développement avancé** (domaine Data Science), cycle d'ingénieur en informatique, iTeam University, 2026-2027.
Auteurs : **Samar Alleni** et **Omar Mouelhi**.

AirSense collecte des données réelles de pollution et de météo pour **Tunis**, les nettoie, entraîne des modèles de Machine Learning pour prévoir
la concentration de **PM2.5 à +24 heures**, puis présente le résultat dans un **tableau de bord Streamlit** avec un niveau d'alerte (Bon / Moyen / Mauvais).

## Résultats principaux

Évaluation sur le jeu de test chronologique (07/08/2025 → 30/12/2025), avec une marge de 24 h entre apprentissage et test.

| Modèle | CV_MAE | MAE | RMSE | R² |
|---|---|---|---|---|
| Baseline (persistance : demain = aujourd'hui) | 5,270 | 4,174 | 6,089 | 0,128 |
| Régression linéaire | 5,827 | 4,007 | 5,464 | 0,298 |
| Random Forest | 5,613 | 4,100 | 5,542 | 0,277 |
| XGBoost (base) | 5,682 | 4,004 | 5,471 | 0,296 |
| **XGBoost final (écart à la persistance + objectif MAE)** | **5,207** | **3,724** | **5,268** | **0,347** |

Le modèle final réduit la MAE de ~11 % et le RMSE de ~13 % par rapport à la baseline. Le gain est net sur le test mais **non démontré en validation croisée**
(voir les limites plus bas). MAE et RMSE sont en µg/m³.

## Fonctionnalités

- Collecte automatique des données (API Open-Meteo), avec délais d'attente et nouvelles tentatives.
- Nettoyage documenté : doublons, grille horaire complète, seuils physiques, valeurs extrêmes signalées, interpolation limitée.
- Analyse exploratoire : 6 graphiques commentés (notebook).
- Variables sans fuite de données (décalages, moyennes glissantes, météo, heure, calendrier) et contrôles automatiques.
- Comparaison de 4 modèles à une baseline, avec validation croisée temporelle.
- Tableau de bord Streamlit en 5 onglets : **Prévision**, **Simulateur**, **Historique**, **Analyse**, **Modèles**.
- Mode secours hors ligne si l'API est indisponible.

## Structure du projet

```
airsense/
├── app.py                    tableau de bord Streamlit
├── requirements.txt          dépendances
├── README.md
├── .gitignore
├── data/
│   ├── raw/                  données brutes (générées, non versionnées)
│   └── processed/            données nettoyées (générées, non versionnées)
├── notebooks/
│   ├── 02_eda.ipynb          analyse exploratoire
│   └── figures/              graphiques exportés
├── models/
│   ├── best_model.joblib     modèle final
│   └── metrics.csv           comparaison des modèles
└── src/
    ├── collect.py            collecte et fusion pollution + météo
    ├── preprocess.py         nettoyage
    ├── features.py           variables et cible (partagé par train et predict)
    ├── estimators.py         estimateur DeltaRegressor du modèle final
    ├── train.py              entraînement, comparaison, sauvegarde
    ├── predict.py            prévision à +24 h et niveau d'alerte
    ├── experiments.py        quelles variables servent vraiment ?
    ├── experiments_xgb.py    variantes d'entraînement XGBoost
    └── test_api.py           test rapide des API
```

## Installation

Prérequis : **Python 3.12**, Git.

```powershell
git clone https://github.com/<votre-pseudo>/airsense.git
cd airsense
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Sous Linux ou macOS, l'activation est `source .venv/bin/activate`.

## Utilisation

Depuis la racine du projet, avec l'environnement virtuel activé :

```powershell
# 1. Collecte (nécessite Internet) -> data/raw/tunis_raw.csv
python src\collect.py --city tunis --start 2024-01-01 --end 2025-12-31

# 2. Nettoyage -> data/processed/tunis_clean.csv
python src\preprocess.py --city tunis

# 3. Contrôle des variables (optionnel)
python src\features.py

# 4. Entraînement et comparaison -> models/best_model.joblib, models/metrics.csv
python src\train.py

# 5. Prévision en ligne de commande
python src\predict.py --source local     # données locales (hors ligne)
python src\predict.py --source api       # dernières données Open-Meteo

# 6. Tableau de bord
streamlit run app.py
```

Le tableau de bord s'ouvre sur <http://localhost:8501>. Sa barre latérale permet de choisir la source de données
(automatique, API, locale) et de régler les seuils d'alerte.

> Les dossiers `data/raw` et `data/processed` ne sont pas versionnés : les étapes 1 et 2 les régénèrent.
> Le tableau de bord a besoin de `models/best_model.joblib` (étape 4) et du fichier nettoyé pour les onglets Historique et Analyse.

## Données et méthode

- **Sources** : Open-Meteo, *Air Quality API* (PM2.5, PM10) et *Historical Weather API* (température, humidité, vent, pression, précipitations),
  pas horaire, fuseau `Africa/Tunis`, période 2024-2025 (17 544 lignes). Données utilisées dans le respect des conditions d'Open-Meteo (usage non commercial, attribution).
- **Cible** : PM2.5 dans 24 heures.
- **Évaluation** : découpage chronologique 80 % / 20 % avec marge de 24 h, validation croisée `TimeSeriesSplit` (5 plis), comparaison systématique à la baseline de persistance.
- **Modèle final** : XGBoost qui apprend la *correction* à la valeur actuelle de PM2.5, avec un objectif MAE (`reg:absoluteerror`).
  Pour le tableau de bord, il est ré-entraîné sur l'ensemble des données avec la même recette.

### Niveaux d'alerte

| Niveau | Seuil de PM2.5 prévue |
|---|---|
| Bon | ≤ 15 µg/m³ (valeur guide OMS 2021 pour la moyenne sur 24 h) |
| Moyen | de 15 à 35 µg/m³ |
| Mauvais | > 35 µg/m³ |

Le seuil de 35 µg/m³ est une valeur de travail de l'équipe. Les deux seuils sont réglables dans le tableau de bord.

## Limites

- Les PM2.5 d'Open-Meteo sont des **sorties de modèle atmosphérique (CAMS)** et non des mesures de stations.
- Deux années de données seulement ; le test (août à décembre 2025) porte sur une période calme.
- La **météo de demain est inconnue** du modèle : seule la météo actuelle est utilisée.
- Le gain sur la baseline est net sur le test, mais l'écart en validation croisée reste inférieur à sa variabilité.
- Une seule ville (Tunis).
- Pas de tests unitaires automatisés à ce stade.

## Perspectives

Météo prévue comme variable, plus d'années et de stations de mesure, réglage d'hyperparamètres, intervalles de prévision,
plusieurs villes, alertes par e-mail, tests unitaires et déploiement sur Streamlit Community Cloud.

## Licence et attribution

Données : [Open-Meteo](https://open-meteo.com).