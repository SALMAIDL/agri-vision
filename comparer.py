"""Personne 3 : comparer des architectures et des graines, avec la recette de train.py."""
import copy, json, os, random, time
import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
from data import LeafDataset

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

def creer(arch, n, pretrained=True):
    """Renvoie (modele, liste des blocs, nombre de blocs geles pendant l'affinage)."""
    w = "DEFAULT" if pretrained else None
    if arch == "resnet50":
        m = models.resnet50(weights=w)
        m.fc = nn.Linear(m.fc.in_features, n)
        blocs, geles = [m.conv1, m.bn1, m.layer1, m.layer2, m.layer3, m.layer4], 4
    elif arch in ("efficientnet_b0", "mobilenet_v3_large"):
        m = getattr(models, arch)(weights=w)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n)
        blocs = list(m.features)
        geles = 5 if arch == "efficientnet_b0" else 10
    else:
        raise ValueError(arch)
    return m.to(DEVICE), blocs, geles

def passage(model, loader, opt=None, blocs_geles=()):
    model.train(opt is not None)
    for b in blocs_geles:                 # BatchNorm des blocs geles en mode eval
        b.eval()
    y, p, conf = [], [], []
    for x, t in loader:
        x, t = x.to(DEVICE), t.to(DEVICE)
        with torch.set_grad_enabled(opt is not None):
            out = model(x)
            perte = nn.functional.cross_entropy(out, t)
        if opt is not None:
            opt.zero_grad(); perte.backward(); opt.step()
        c, q = out.softmax(1).max(1)
        y += t.tolist(); p += q.tolist(); conf += c.tolist()
    return f1_score(y, p, average="macro", zero_division=0), y, p, conf

def predire(model, df, root, classes, sortie):
    dl = DataLoader(LeafDataset(df, root, classes), batch_size=32, num_workers=2)
    f1, y, p, conf = passage(model, dl)
    pd.DataFrame({"path": df.path.values, "y_true": [classes[i] for i in y],
                  "y_pred": [classes[i] for i in p], "confidence": conf}).to_csv(sortie, index=False)
    return f1

def lancer(arch, graine, lab, reel, dossier, epoques_tete=3, epoques_affinage=10, patience=3, lot=32):
    """Entraine, choisit sur la validation de laboratoire, puis teste. Renvoie les mesures."""
    nom = f"{arch}_s{graine}"
    base = os.path.join(dossier, nom)
    if os.path.exists(base + ".json"):
        print(nom, ": deja fait")
        return json.load(open(base + ".json"))
    os.makedirs(dossier, exist_ok=True)
    print("---", nom)
    seed_all(graine)
    classes = sorted(lab.label.unique())
    dl = {s: DataLoader(LeafDataset(lab[lab.split == s], "PlantVillage-Dataset", classes, train=(s == "train")),
                        batch_size=lot, shuffle=(s == "train"), num_workers=2) for s in ("train", "val")}
    model, blocs, geles = creer(arch, len(classes))
    best, etat, debut = -1.0, None, time.time()
    for phase, k, lr, epoques in [("tete", len(blocs), 1e-3, epoques_tete), ("affinage", geles, 1e-4, epoques_affinage)]:
        if etat is not None:
            model.load_state_dict(etat)
        for i, b in enumerate(blocs):
            b.requires_grad_(i >= k)
        opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=lr, weight_decay=1e-2)
        attente = 0
        for e in range(epoques):
            passage(model, dl["train"], opt, blocs[:k])
            f1 = passage(model, dl["val"])[0]
            print(f"{phase} {e+1}/{epoques} : F1 validation = {f1:.4f}  ({(time.time() - debut) / 60:.1f} min)", flush=True)
            if f1 > best:
                best, etat, attente = f1, copy.deepcopy(model.state_dict()), 0
            else:
                attente += 1
                if attente >= patience:
                    break
    minutes = (time.time() - debut) / 60
    model.load_state_dict(etat)
    torch.save({"state_dict": model.state_dict(), "classes": classes, "arch": arch}, base + ".pt")
    r = {"arch": arch, "graine": graine, "minutes": minutes, "f1_val": best,
         "f1_labo": predire(model, lab[lab.split == "test"], "PlantVillage-Dataset", classes, base + "_labo.csv"),
         "f1_reel": predire(model, reel, ".", classes, base + "_reel.csv"),
         "taille_mo": os.path.getsize(base + ".pt") / 1e6,
         "parametres_m": sum(q.numel() for q in model.parameters()) / 1e6}
    m, x = copy.deepcopy(model).cpu().eval(), torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        for _ in range(5):
            m(x)
        t = time.time()
        for _ in range(30):
            m(x)
    r["ms_par_image_cpu"] = (time.time() - t) / 30 * 1000
    json.dump(r, open(base + ".json", "w"))
    mlflow.set_experiment("agri-vision")
    with mlflow.start_run(run_name=nom):
        mlflow.log_params({"arch": arch, "seed": graine, "batch": lot})
        mlflow.log_metrics({k: v for k, v in r.items() if k not in ("arch", "graine")})
    print(nom, "termine")
    return r
