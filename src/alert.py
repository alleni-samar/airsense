"""
alert.py : envoie par e-mail la prévision de PM2.5 à +24 h (Bon, Moyen ou Mauvais).

Usage :
    python src/alert.py --dry-run     # affiche le message, n'envoie rien
    python src/alert.py --test        # envoie un e-mail de test
    python src/alert.py               # envoie la prévision du jour (une fois par jour)
    python src/alert.py --force       # renvoie même si déjà envoyé aujourd'hui
    python src/alert.py --only-above 35   # option : n'envoie que si la prévision dépasse 35

Variables d'environnement (jamais dans le code) :
    SMTP_USER      adresse expéditrice (ex. Gmail)
    SMTP_PASSWORD  mot de passe d'application (16 caractères, sans espaces)
    ALERT_TO       destinataire(s), séparés par des virgules (défaut : SMTP_USER)
    SMTP_HOST      facultatif (défaut smtp.gmail.com)
    SMTP_PORT      facultatif : si absent, essaie 465 puis 587
"""
import argparse
import json
import os
import smtplib
import sys
from email.message import EmailMessage
from pathlib import Path

from predict import predict_next_24h

ROOT = Path(__file__).resolve().parent.parent
STATE_FILE = ROOT / "data" / "last_alert.json"   # évite un doublon le même jour
TYPICAL_ERROR = 3.7                               # MAE du modèle final (µg/m³)

ADVICE = {
    "Bon": "Qualité de l'air satisfaisante : activités extérieures sans restriction particulière.",
    "Moyen": "Qualité acceptable. Les personnes sensibles (asthme, enfants, personnes âgées) "
             "peuvent limiter les efforts intenses en extérieur.",
    "Mauvais": "Qualité dégradée : limitez les efforts prolongés en extérieur, surtout si vous êtes sensible.",
}


def fr1(x: float) -> str:
    """Un chiffre après la virgule, avec une virgule décimale (22,2)."""
    return f"{x:.1f}".replace(".", ",")


def build_message(r: dict) -> tuple[str, str, str]:
    """Retourne (objet, texte brut, version HTML)."""
    when = f"{r['forecast_time']:%d/%m/%Y à %Hh}"
    level, pred = r["level"], r["forecast_pm25"]
    subject = f"AirSense : qualité de l'air {level} prévue le {when} ({fr1(pred)} µg/m³)"

    text = (
        f"AirSense : prévision de la qualité de l'air ({r['city'].capitalize()})\n\n"
        f"Niveau prévu : {level}\n"
        f"PM2.5 prévue le {when} : {fr1(pred)} µg/m³\n"
        f"PM2.5 actuelle : {fr1(r['current_pm25'])} µg/m³\n\n"
        f"{ADVICE[level]}\n\n"
        f"Erreur typique du modèle : environ ±{fr1(TYPICAL_ERROR)} µg/m³ ; "
        "la météo de demain n'est pas connue du modèle.\n"
        f"Source des données : {r['source']} | Modèle : {r['model']}\n\n"
        "Indication générale, pas un avis médical.\n"
    )
    html = f"""\
<div style="font-family:Arial,sans-serif;max-width:520px">
  <h2 style="margin-bottom:4px">AirSense : {r['city'].capitalize()}</h2>
  <p style="color:#555;margin-top:0">Prévision de PM2.5 pour le {when}</p>
  <div style="background:{r['color']};color:#fff;padding:16px;border-radius:10px;
              text-align:center;font-size:22px;font-weight:bold">
    Niveau : {level} ({fr1(pred)} µg/m³)
  </div>
  <p>PM2.5 actuelle : <b>{fr1(r['current_pm25'])} µg/m³</b></p>
  <p>{ADVICE[level]}</p>
  <p style="color:#777;font-size:12px">Erreur typique du modèle : ±{fr1(TYPICAL_ERROR)} µg/m³ ;
  la météo de demain n'est pas connue du modèle.<br>
  Source : {r['source']} | Modèle : {r['model']}<br>
  Indication générale, pas un avis médical.</p>
</div>"""
    return subject, text, html


def already_sent(day: str) -> bool:
    try:
        return json.loads(STATE_FILE.read_text())["forecast_day"] == day
    except (FileNotFoundError, KeyError, ValueError):
        return False


def remember(day: str) -> None:
    STATE_FILE.parent.mkdir(exist_ok=True)
    STATE_FILE.write_text(json.dumps({"forecast_day": day}))


def _connect(host: str, port: int):
    """Port 465 : connexion SSL directe. Autre port (587) : connexion puis STARTTLS."""
    if port == 465:
        return smtplib.SMTP_SSL(host, port, timeout=30)
    server = smtplib.SMTP(host, port, timeout=30)
    server.starttls()
    return server


def send_email(subject: str, text: str, html: str | None = None) -> None:
    user = os.environ.get("SMTP_USER")
    password = os.environ.get("SMTP_PASSWORD")
    if not user or not password:
        sys.exit("Variables SMTP_USER et SMTP_PASSWORD manquantes (voir l'en-tête du fichier).")

    msg = EmailMessage()
    msg["Subject"], msg["From"] = subject, user
    msg["To"] = os.environ.get("ALERT_TO", user)
    msg.set_content(text)
    if html:
        msg.add_alternative(html, subtype="html")

    host = os.environ.get("SMTP_HOST", "smtp.gmail.com")
    ports = [int(os.environ["SMTP_PORT"])] if os.environ.get("SMTP_PORT") else [465, 587]

    last_error = None
    for port in ports:
        try:
            with _connect(host, port) as server:
                server.login(user, password)
                server.send_message(msg)
            return
        except smtplib.SMTPAuthenticationError:
            sys.exit("Connexion refusée par Gmail : vérifiez l'adresse et le mot de passe "
                     "d'application (16 caractères, sans espaces).")
        except (smtplib.SMTPException, OSError) as err:
            last_error = err
            print(f"Port {port} : échec ({type(err).__name__}).")

    sys.exit(f"Envoi impossible ({type(last_error).__name__}). Réseau, antivirus ou pare-feu ? "
             "Essayez un autre réseau (partage de connexion du téléphone).")


def main() -> None:
    parser = argparse.ArgumentParser(description="E-mail de prévision AirSense")
    parser.add_argument("--city", default="tunis")
    parser.add_argument("--only-above", type=float, default=None,
                        help="n'envoie que si la prévision dépasse ce seuil (µg/m³)")
    parser.add_argument("--dry-run", action="store_true", help="affiche sans envoyer")
    parser.add_argument("--test", action="store_true", help="envoie un e-mail de test")
    parser.add_argument("--force", action="store_true", help="ignore la limite d'un e-mail par jour")
    args = parser.parse_args()

    if args.test:
        send_email("AirSense : e-mail de test", "Si vous lisez ce message, l'envoi fonctionne.")
        print("E-mail de test envoyé.")
        return

    r = predict_next_24h(args.city, "api")       # données réelles uniquement
    print(f"Prévision : {fr1(r['forecast_pm25'])} µg/m³ ({r['level']}) pour {r['forecast_time']}")

    if args.only_above is not None and r["forecast_pm25"] <= args.only_above:
        print(f"Pas d'envoi : prévision sous le seuil de {args.only_above} µg/m³.")
        return

    subject, text, html = build_message(r)
    if args.dry_run:
        print("\n--- Message (non envoyé) ---\nObjet :", subject, "\n\n" + text)
        return

    day = f"{r['forecast_time']:%Y-%m-%d}"
    if already_sent(day) and not args.force:
        print("E-mail déjà envoyé pour cette date (utilisez --force pour renvoyer).")
        return
    send_email(subject, text, html)
    remember(day)
    print("E-mail envoyé.")


if __name__ == "__main__":
    main()