"""Semaine 3 : augmentation forte et affinage avec de vraies photos."""
import copy
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from data import LeafDataset, MEAN, STD
from train import run_epoch, seed_all, DEVICE

FORTE = T.Compose([
    T.RandomResizedCrop(224, scale=(0.35, 1.0), ratio=(0.7, 1.4)),    # distance, cadrage
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(30),
    T.ColorJitter(0.4, 0.4, 0.4, 0.05),                               # lumiere, contraste, couleurs
    T.RandomApply([T.GaussianBlur(5, (0.1, 2.0))], p=0.3),            # flou
    T.ToTensor(), T.Normalize(MEAN, STD)])

def chargeur(df, root, classes, entrainement=False):
    ds = LeafDataset(df, root, classes)          # sans augmentation par defaut
    if entrainement:
        ds.tf = FORTE
    return DataLoader(ds, batch_size=32, shuffle=entrainement, num_workers=2)

def modele_imagenet(n):
    m = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, n)
    return m.to(DEVICE)

def modele_fichier(nom):
    ck = torch.load(nom, map_location="cpu")
    m = efficientnet_b0(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, len(ck["classes"]))
    m.load_state_dict(ck["state_dict"])
    return m.to(DEVICE), ck["classes"]

def entrainer(model, train, val, phases, patience, sortie, classes):
    """phases : (nom, blocs geles, taux d'apprentissage, epoques max). Choix sur la validation."""
    seed_all(42)
    best = run_epoch(model, val)[1]
    etat = copy.deepcopy(model.state_dict())
    print(f"depart : F1 validation = {best:.3f}")
    for nom, geles, lr, epoques in phases:
        model.load_state_dict(etat)
        for i, bloc in enumerate(model.features):
            bloc.requires_grad_(i >= geles)
        opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=lr, weight_decay=1e-2)
        attente = 0
        for e in range(epoques):
            perte = run_epoch(model, train, opt, geles)[0]
            f1 = run_epoch(model, val)[1]
            print(f"{nom} {e+1}/{epoques} : perte = {perte:.3f} | F1 validation = {f1:.3f}", flush=True)
            if f1 > best:
                best, etat, attente = f1, copy.deepcopy(model.state_dict()), 0
            else:
                attente += 1
                if attente >= patience:
                    break
    torch.save({"state_dict": etat, "classes": classes}, sortie)
    print(sortie, "enregistre, meilleur F1 validation =", round(best, 4))

def predire(model, df, root, classes):
    _, _, y, p, conf = run_epoch(model, chargeur(df, root, classes))
    return pd.DataFrame({"path": df.path.values, "y_true": [classes[i] for i in y],
                         "y_pred": [classes[i] for i in p], "confidence": conf})
