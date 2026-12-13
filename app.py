"""
app.py : tableau de bord AirSense (version interactive).

Lancer :  streamlit run app.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))   # pour importer predict, features, estimators...

from predict import MODEL_PATH, predict_next_24h  # noqa: E402

st.set_page_config(page_title="AirSense", page_icon="🌫️", layout="wide")

# ------------------------------- Constantes -----------------------------------
SOURCES = {
    "Automatique (API, sinon local)": "auto",
    "API en direct": "api",
    "Données locales (secours)": "local",
}
LEVELS = [("Bon", "#2e9e5b"), ("Moyen", "#f0a030"), ("Mauvais", "#d64545")]
ADVICE = {
    "Bon": "Air de bonne qualité : activités extérieures sans restriction particulière.",
    "Moyen": "Qualité acceptable. Les personnes sensibles (asthme, enfants, personnes âgées) "
             "peuvent limiter les efforts intenses en extérieur.",
    "Mauvais": "Qualité dégradée : limitez les efforts prolongés en extérieur, surtout si vous "
               "êtes sensible. Dans nos données, l'après-midi est en moyenne la période la "
               "moins polluée.",
}
VARIABLES = {
    "pm2_5": "PM2.5 (µg/m³)", "pm10": "PM10 (µg/m³)", "temperature": "Température (°C)",
    "humidity": "Humidité (%)", "wind_speed": "Vent (m/s)", "pressure": "Pression (hPa)",
    "precipitation": "Précipitations (mm)",
}
FREQ = {"Heure": "h", "Jour": "D", "Semaine": "W", "Mois": "MS"}


# ------------------------------- Chargements ----------------------------------
@st.cache_data(ttl=600, show_spinner="Calcul de la prévision...")
def get_forecast(city: str, source: str) -> dict:
    """Mise en cache 10 min : on n'appelle pas l'API à chaque clic."""
    result = predict_next_24h(city, source)
    result["computed_at"] = pd.Timestamp.now()
    return result


@st.cache_resource
def get_model() -> dict:
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_metrics() -> pd.DataFrame:
    return pd.read_csv(ROOT / "models" / "metrics.csv")


@st.cache_data
def get_history():
    path = ROOT / "data" / "processed" / "tunis_clean.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, index_col="datetime", parse_dates=True)


def typical_error(model_name: str) -> float:
    """MAE du modèle sur le jeu de test (lue dans metrics.csv)."""
    try:
        m = get_metrics()
        row = m[m["Modèle"] == model_name]
        return float(row["MAE"].iloc[0]) if len(row) else 3.7
    except Exception:
        return 3.7


# ----------------------------- Barre latérale ---------------------------------
with st.sidebar:
    st.header("Paramètres")
    city = st.selectbox("Ville", ["tunis"], format_func=str.capitalize)
    source_label = st.radio("Source des données", list(SOURCES))
    if st.button("🔄 Actualiser"):
        st.cache_data.clear()

    st.subheader("Seuils d'alerte (µg/m³)")
    t_good = st.slider("Bon jusqu'à", 5, 50, 15)
    t_mid = st.slider("Moyen jusqu'à", 10, 100, 35)
    if t_mid <= t_good:
        t_mid = t_good + 1
        st.caption(f"Seuil « Moyen » relevé à {t_mid} (doit dépasser « Bon »).")
    st.caption("Seuils de départ : 15 (valeur guide OMS sur 24 h) et 35. "
               "À vérifier sur les sources officielles.")
    st.divider()
    st.caption("Données : Open-Meteo (modèle CAMS pour la pollution, "
               "pas des mesures de station).")


def level_for(value: float) -> tuple[str, str]:
    """Niveau d'alerte et couleur, selon les seuils choisis dans la barre latérale."""
    if value <= t_good:
        return LEVELS[0]
    if value <= t_mid:
        return LEVELS[1]
    return LEVELS[2]


# ------------------------------- En-tête --------------------------------------
st.title("🌫️ AirSense : qualité de l'air à Tunis")
st.caption("Prévision des PM2.5 à +24 heures")

try:
    result = get_forecast(city, SOURCES[source_label])
except Exception as exc:   # le dashboard ne doit jamais planter
    result = None
    st.error(f"Impossible de calculer la prévision : {exc}")

tab_fc, tab_sim, tab_hist, tab_ana, tab_mod = st.tabs(
    ["Prévision", "Simulateur", "Historique", "Analyse", "Modèles"])

# =============================== PRÉVISION ====================================
with tab_fc:
    if result:
        fc, cur = result["forecast_pm25"], result["current_pm25"]
        level, color = level_for(fc)
        cur_level, _ = level_for(cur)
        typ_err = typical_error(result["model"])

        if result["source"] == "local":
            st.warning("Mode secours : ces données locales s'arrêtent fin 2025. "
                       "La prévision porte donc sur le 1er janvier 2026, pas sur demain.")

        c1, c2, c3 = st.columns(3)
        c1.metric("PM2.5 actuelle", f"{cur:.1f} µg/m³",
                  help=f"Dernière heure connue : {result['current_time']:%d/%m/%Y %H:%M}")
        c1.caption(f"Niveau actuel : {cur_level}")
        c2.metric("Prévision à +24 h", f"{fc:.1f} µg/m³",
                  delta=f"{fc - cur:+.1f} µg/m³", delta_color="inverse",
                  help=f"Pour le {result['forecast_time']:%d/%m/%Y %H:%M}")
        c2.caption(f"Erreur typique du modèle : ±{typ_err:.1f} µg/m³")
        c3.markdown(
            f"<div style='background:{color};color:white;padding:18px;border-radius:10px;"
            f"text-align:center;font-size:1.6rem;font-weight:700'>Niveau : {level}</div>",
            unsafe_allow_html=True)

        left, right = st.columns([2, 1])
        with left:
            o1, o2 = st.columns(2)
            days = o1.slider("Jours d'historique affichés", 1, 4, 4)
            show_err = o2.toggle("Afficher l'erreur typique", value=True)

            hist = result["history"].tail(24 * days)
            top = max(float(hist.max()), fc + typ_err, t_mid) * 1.15
            fig = go.Figure()
            fig.add_hrect(y0=0, y1=t_good, fillcolor=LEVELS[0][1], opacity=0.08, line_width=0)
            fig.add_hrect(y0=t_good, y1=t_mid, fillcolor=LEVELS[1][1], opacity=0.08, line_width=0)
            fig.add_hrect(y0=t_mid, y1=top, fillcolor=LEVELS[2][1], opacity=0.08, line_width=0)
            fig.add_trace(go.Scatter(x=hist.index, y=hist.values, mode="lines",
                                     name="PM2.5 observée"))
            fig.add_trace(go.Scatter(
                x=[hist.index[-1], result["forecast_time"]], y=[hist.values[-1], fc],
                mode="lines", name="Tendance", line=dict(dash="dash", color=color)))
            fig.add_trace(go.Scatter(
                x=[result["forecast_time"]], y=[fc], mode="markers",
                name="Prévision +24 h", marker=dict(color=color, size=12),
                error_y=dict(type="constant", value=typ_err, visible=show_err)))
            fig.update_layout(title="PM2.5 : historique récent et prévision",
                              yaxis_title="PM2.5 (µg/m³)", xaxis_title="",
                              hovermode="x unified", height=430)
            fig.update_yaxes(range=[0, top])
            st.plotly_chart(fig)

        with right:
            gmax = max(60, t_mid * 1.5, fc * 1.3)
            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=fc, number={"suffix": " µg/m³"},
                title={"text": "Prévision +24 h"},
                gauge={"axis": {"range": [0, gmax]}, "bar": {"color": color},
                       "steps": [{"range": [0, t_good], "color": "#d6f0e0"},
                                 {"range": [t_good, t_mid], "color": "#fde8c8"},
                                 {"range": [t_mid, gmax], "color": "#f6d3d3"}]}))
            gauge.update_layout(height=260, margin=dict(l=20, r=20, t=60, b=10))
            st.plotly_chart(gauge)
            st.info(ADVICE[level] + "\n\n*Indications générales, pas un avis médical.*")

            summary = pd.DataFrame([{
                "ville": city, "modele": result["model"], "source": result["source"],
                "derniere_heure_connue": result["current_time"],
                "pm25_actuelle": round(cur, 2),
                "heure_prevue": result["forecast_time"],
                "pm25_prevue": round(fc, 2), "niveau": level,
            }])
            st.download_button("⬇️ Télécharger la prévision (CSV)",
                               summary.to_csv(index=False).encode("utf-8"),
                               "prevision_airsense.csv", "text/csv")

        st.caption(f"Modèle : {result['model']} | Source : {result['source']} | "
                   f"Calculé à {result['computed_at']:%H:%M} | "
                   "La météo de demain n'est pas connue du modèle.")

# =============================== SIMULATEUR ===================================
with tab_sim:
    st.subheader("Simulateur : et si la météo actuelle était différente ?")
    if not result or "last_features" not in result:
        st.info("Calculez d'abord une prévision (et vérifiez que predict.py renvoie "
                "« last_features »).")
    else:
        bundle = get_model()
        base_row = result["last_features"]
        SLIDERS = {
            "wind_speed": ("Vent (m/s)", 0.0, 20.0, 0.1),
            "humidity": ("Humidité (%)", 0.0, 100.0, 1.0),
            "temperature": ("Température (°C)", -5.0, 45.0, 0.5),
            "pressure": ("Pression (hPa)", 980.0, 1040.0, 0.5),
        }

        def reset_sim():
            for k in SLIDERS:
                st.session_state.pop(f"sim_{k}", None)

        scenario = base_row.copy()
        for col, (name, (label, lo, hi, step)) in zip(st.columns(4), SLIDERS.items()):
            default = float(min(max(base_row[name].iloc[0], lo), hi))
            scenario[name] = col.slider(label, lo, hi, default, step, key=f"sim_{name}")
        st.button("Réinitialiser", on_click=reset_sim)

        def predict_row(rows: pd.DataFrame):
            return np.clip(bundle["model"].predict(rows[bundle["features"]]), 0, None)

        base_pred = float(predict_row(base_row)[0])
        sim_pred = float(predict_row(scenario)[0])
        sim_level, sim_color = level_for(sim_pred)

        m1, m2, m3 = st.columns(3)
        m1.metric("Prévision réelle", f"{base_pred:.1f} µg/m³")
        m2.metric("Prévision du scénario", f"{sim_pred:.1f} µg/m³",
                  delta=f"{sim_pred - base_pred:+.2f} µg/m³", delta_color="inverse")
        m3.markdown(
            f"<div style='background:{sim_color};color:white;padding:14px;border-radius:10px;"
            f"text-align:center;font-weight:700'>Scénario : {sim_level}</div>",
            unsafe_allow_html=True)

        # Sensibilité de la prévision au vent (les autres variables restent fixes)
        winds = np.linspace(0, 15, 31)
        sweep = pd.concat([scenario] * len(winds), ignore_index=True)
        sweep["wind_speed"] = winds
        fig_s = go.Figure(go.Scatter(x=winds, y=predict_row(sweep), mode="lines",
                                     name="Prévision"))
        fig_s.add_vline(x=float(scenario["wind_speed"].iloc[0]), line_dash="dot",
                        annotation_text="Scénario")
        fig_s.update_layout(title="Sensibilité de la prévision à la vitesse du vent",
                            xaxis_title="Vent (m/s)", yaxis_title="PM2.5 prévue (µg/m³)",
                            height=340)
        st.plotly_chart(fig_s)
        st.caption("Ce simulateur montre comment le **modèle** réagit quand on modifie la météo "
                   "actuelle ; les autres variables (historique de pollution, heure) restent "
                   "fixes. Ce n'est pas une preuve de cause à effet : l'effet peut être faible, "
                   "car le modèle s'appuie surtout sur la tendance récente des PM2.5.")

# =============================== HISTORIQUE ===================================
hist_df = get_history()

with tab_hist:
    st.subheader("Explorer l'historique 2024-2025")
    if hist_df is None:
        st.info("Données locales introuvables. Lancez collect.py puis preprocess.py.")
    else:
        h1, h2, h3 = st.columns(3)
        var = h1.selectbox("Variable", list(VARIABLES), format_func=VARIABLES.get)
        freq_label = h2.selectbox("Agrégation", list(FREQ), index=1)
        dmin, dmax = hist_df.index.min().date(), hist_df.index.max().date()
        rng = h3.date_input("Période", value=(dmin, dmax), min_value=dmin, max_value=dmax)

        if len(rng) != 2:
            st.info("Choisissez une date de début et une date de fin.")
        else:
            sub = hist_df.loc[str(rng[0]):str(rng[1]), var]
            agg = sub.resample(FREQ[freq_label]).mean()

            k1, k2, k3 = st.columns(3)
            k1.metric("Moyenne", f"{sub.mean():.1f}")
            k2.metric("Maximum", f"{sub.max():.1f}", help=f"Atteint le {sub.idxmax():%d/%m/%Y %H:%M}")
            if var == "pm2_5":
                daily = sub.resample("D").mean()
                k3.metric(f"Jours au-dessus du seuil « Bon » ({t_good})",
                          f"{(daily > t_good).mean():.0%}")

            fig_h = px.line(x=agg.index, y=agg.values,
                            labels={"x": "", "y": VARIABLES[var]},
                            title=f"{VARIABLES[var]} : moyenne par {freq_label.lower()}")
            if var == "pm2_5":
                fig_h.add_hline(y=t_good, line_dash="dot", annotation_text=f"Bon ({t_good})")
                fig_h.add_hline(y=t_mid, line_dash="dot", annotation_text=f"Moyen ({t_mid})")
            fig_h.update_xaxes(rangeslider_visible=True)
            fig_h.update_layout(height=450)
            st.plotly_chart(fig_h)

            st.download_button("⬇️ Télécharger cette série (CSV)",
                               agg.rename(var).to_csv().encode("utf-8"),
                               f"{var}_{freq_label.lower()}.csv", "text/csv")

# ================================= ANALYSE ====================================
with tab_ana:
    st.subheader("Analyse exploratoire interactive")
    if hist_df is None:
        st.info("Données locales introuvables. Lancez collect.py puis preprocess.py.")
    else:
        tmp = hist_df.copy()
        tmp["Année"] = tmp.index.year.astype(str)
        tmp["Mois"] = tmp.index.month
        tmp["Heure"] = tmp.index.hour

        choice = st.radio("Graphique", ["Profil horaire", "Saisonnalité", "Heure × mois",
                                        "Corrélations", "Répartition des niveaux",
                                        "Distribution"], horizontal=True)

        if choice == "Profil horaire":
            prof = tmp.groupby(["Heure", "Année"])["pm2_5"].mean().reset_index()
            fig_a = px.line(prof, x="Heure", y="pm2_5", color="Année",
                            labels={"pm2_5": "PM2.5 moyenne (µg/m³)"},
                            title="PM2.5 moyenne selon l'heure de la journée")
        elif choice == "Saisonnalité":
            fig_a = px.box(tmp, x="Mois", y="pm2_5", points=False,
                           labels={"pm2_5": "PM2.5 (µg/m³)"}, title="PM2.5 par mois")
        elif choice == "Heure × mois":
            pivot = tmp.pivot_table(index="Mois", columns="Heure", values="pm2_5", aggfunc="mean")
            fig_a = px.imshow(pivot, aspect="auto", color_continuous_scale="YlOrRd",
                              labels=dict(x="Heure", y="Mois", color="PM2.5"),
                              title="PM2.5 moyenne : mois × heure")
        elif choice == "Corrélations":
            corr = hist_df.corr()
            fig_a = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                              zmin=-1, zmax=1, title="Matrice de corrélation")
        elif choice == "Répartition des niveaux":
            daily = hist_df["pm2_5"].resample("D").mean()
            names = [n for n, _ in LEVELS]
            cats = pd.cut(daily, [-np.inf, t_good, t_mid, np.inf], labels=names)
            counts = cats.value_counts().reindex(names)
            fig_a = px.pie(names=counts.index, values=counts.values, hole=0.45,
                           color=counts.index, color_discrete_map=dict(LEVELS),
                           title=f"Jours par niveau (Bon ≤ {t_good}, Moyen ≤ {t_mid})")
            st.caption("Si presque tous les jours tombent dans une seule catégorie, "
                       "les seuils ne sont pas informatifs : ajustez-les dans la barre latérale.")
        else:
            fig_a = px.histogram(tmp, x="pm2_5", nbins=80, range_x=[0, 80],
                                 labels={"pm2_5": "PM2.5 (µg/m³)"},
                                 title="Distribution des PM2.5 (axe limité à 80)")
        fig_a.update_layout(height=450)
        st.plotly_chart(fig_a)

    figures = sorted((ROOT / "notebooks" / "figures").glob("*.png"))
    if figures:
        with st.expander("Graphiques du notebook (images enregistrées)"):
            for p in figures:
                st.image(str(p), caption=p.stem.replace("_", " "))

# ================================= MODÈLES ====================================
with tab_mod:
    st.subheader("Comparaison des modèles (jeu de test : août à décembre 2025)")
    try:
        metrics = get_metrics()
        styled = (metrics.style
                  .format({c: "{:.3f}" for c in ["CV_MAE", "MAE", "RMSE", "R2"]})
                  .highlight_min(subset=["CV_MAE", "MAE", "RMSE"], color="#cde8d4")
                  .highlight_max(subset=["R2"], color="#cde8d4"))
        st.dataframe(styled, hide_index=True)

        metric_choice = st.selectbox("Métrique à comparer", ["MAE", "RMSE", "R2", "CV_MAE"])
        fig_m = px.bar(metrics, x="Modèle", y=metric_choice, text_auto=".3f",
                       title=f"{metric_choice} par modèle")
        fig_m.update_layout(height=380)
        st.plotly_chart(fig_m)
    except FileNotFoundError:
        st.info("Lancez d'abord : python src/train.py")

    try:
        bundle = get_model()
        imp = pd.Series(bundle["model"].feature_importances_,
                        index=bundle["features"]).sort_values()
        n_top = st.slider("Nombre de variables affichées", 5, len(imp), 10)
        top_imp = imp.tail(n_top)
        fig_i = px.bar(x=top_imp.values, y=top_imp.index, orientation="h",
                       labels={"x": "Importance", "y": ""},
                       title="Variables qui modifient le plus la prévision")
        fig_i.update_layout(height=400)
        st.plotly_chart(fig_i)
    except (FileNotFoundError, AttributeError):
        st.info("Importance des variables indisponible pour ce modèle.")

    with st.expander("Comment lire ces métriques ?"):
        st.markdown(
            "- **MAE** : erreur moyenne en µg/m³ (plus bas = mieux).\n"
            "- **RMSE** : comme la MAE mais punit davantage les grosses erreurs (pics).\n"
            "- **R²** : part de la variation expliquée (0 = pas mieux que la moyenne, 1 = parfait).\n"
            "- **CV_MAE** : MAE moyenne sur 5 périodes d'entraînement (validation croisée temporelle).\n"
            "- **Baseline** : « demain = aujourd'hui » ; un modèle n'a de valeur que s'il la bat.")
    st.markdown(
        "**Limites.** Deux ans de données seulement, test sur une période calme, météo de demain "
        "inconnue, pollution issue d'un modèle (CAMS) et non de mesures. Le gain du modèle sur la "
        "baseline est net sur le test mais reste modeste en validation croisée.")