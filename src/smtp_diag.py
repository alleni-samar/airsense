"""Diagnostic de la connexion SMTP : indique à quelle étape la connexion échoue."""
import os
import smtplib

user = os.environ.get("SMTP_USER")
pwd = os.environ.get("SMTP_PASSWORD")
print("Adresse :", user)
print("Longueur du mot de passe :", len(pwd or ""))


def step(label, fn):
    try:
        result = fn()
        print(f"OK     {label}")
        return result if result is not None else True
    except Exception as err:
        print(f"ÉCHEC  {label} -> {type(err).__name__}: {err}")
        return None


for port in (465, 587):
    print(f"\n=== Port {port} ===")
    if port == 465:
        s = step("connexion SSL", lambda: smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=20))
    else:
        s = step("connexion", lambda: smtplib.SMTP("smtp.gmail.com", 587, timeout=20))
    if not s:
        continue
    if not step("EHLO", s.ehlo):
        continue
    if port == 587:
        if not step("STARTTLS", s.starttls):
            continue
        if not step("EHLO après STARTTLS", s.ehlo):
            continue
    step("authentification", lambda: s.login(user, pwd))
    try:
        s.quit()
    except Exception:
        pass