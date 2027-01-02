"""Teste l'API deja lancee : python test_api.py feuille.jpg [http://localhost:8000]"""
import json, sys, urllib.error, urllib.request

if len(sys.argv) < 2:
    sys.exit("Utilisation : python test_api.py feuille.jpg")
URL = (sys.argv[2] if len(sys.argv) > 2 else "http://localhost:8000").rstrip("/")

def envoyer(contenu, nom):
    sep = "----agrivision"
    corps = (f'--{sep}\r\nContent-Disposition: form-data; name="file"; filename="{nom}"\r\n'
             "Content-Type: application/octet-stream\r\n\r\n").encode() + contenu + f"\r\n--{sep}--\r\n".encode()
    req = urllib.request.Request(URL + "/predict", corps, {"Content-Type": f"multipart/form-data; boundary={sep}"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, None

try:
    sante = json.load(urllib.request.urlopen(URL + "/health", timeout=10))
except OSError:
    sys.exit("L'API ne repond pas : est-elle lancee ?")
print("Sante :", sante)
assert sante["status"] == "ok" and sante["classes"] == 15
assert sante["trained_model"], "model_B.pt n'est pas charge"

with open(sys.argv[1], "rb") as f:
    code, rep = envoyer(f.read(), "feuille.jpg")
print("Prediction :", json.dumps(rep, ensure_ascii=False, indent=2))
assert code == 200 and len(rep["top3"]) == 3
sure = rep["probabilite"] >= sante["threshold"]
assert rep["prediction"] == (rep["top3"][0]["classe"] if sure else "incertain")

code, _ = envoyer(b"ceci n'est pas une image", "texte.jpg")
assert code == 400, "un faux fichier image devrait etre refuse"
print("TEST REUSSI")
