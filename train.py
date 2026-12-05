import argparse, copy, random
import mlflow
import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from data import get_loaders, LeafDataset

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

def run_epoch(model, loader, opt=None, frozen=0):
    train = opt is not None
    model.train(train)
    if train:                       # blocs geles : BatchNorm en mode eval
        model.features[:frozen].eval()
    loss_sum, y, p, conf = 0.0, [], [], []
    for x, t in loader:
        x, t = x.to(DEVICE), t.to(DEVICE)
        with torch.set_grad_enabled(train):
            out = model(x)
            loss = nn.functional.cross_entropy(out, t)
        if train:
            opt.zero_grad(); loss.backward(); opt.step()
        c, pred = out.softmax(1).max(1)
        loss_sum += loss.item() * len(t)
        y += t.tolist(); p += pred.tolist(); conf += c.tolist()
    f1 = f1_score(y, p, average="macro", zero_division=0)
    return loss_sum / len(y), f1, y, p, conf

def save_preds(df, classes, y, p, conf, name):
    pd.DataFrame({"path": df[df.split == "test"]["path"].values,
                  "y_true": [classes[i] for i in y],
                  "y_pred": [classes[i] for i in p],
                  "confidence": conf}).to_csv(name, index=False)
    mlflow.log_artifact(name)

def baseline(loaders, classes, df, root):
    net = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
    net.classifier = nn.Identity()
    net.to(DEVICE).eval()
    def features(split):
        ds = LeafDataset(df[df.split == split], root, classes)   # sans augmentation
        X, y = [], []
        with torch.no_grad():
            for x, t in torch.utils.data.DataLoader(ds, batch_size=64):
                X.append(net(x.to(DEVICE)).cpu().numpy()); y += t.tolist()
        return np.concatenate(X), y
    Xtr, ytr = features("train")
    Xte, yte = features("test")
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    clf.fit(Xtr, ytr)
    proba = clf.predict_proba(Xte)
    pred = clf.classes_[proba.argmax(1)]
    mlflow.log_metrics({"test_acc": accuracy_score(yte, pred),
                        "test_f1": f1_score(yte, pred, average="macro")})
    save_preds(df, classes, yte, pred, proba.max(1), "preds_baseline.csv")

def finetune(loaders, classes, df, a):
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
    model.to(DEVICE)
    best, best_state = -1.0, None
    step = 0
    # (nom, nombre de blocs geles, taux d'apprentissage, epoques max)
    n = len(model.features)
    for name, frozen, lr, epochs in [("tete", n, 1e-3, a.head_epochs),
                                     ("affinage", 5, 1e-4, a.ft_epochs)]:
        if best_state is not None:
            model.load_state_dict(best_state)
        for i, block in enumerate(model.features):
            block.requires_grad_(i >= frozen)
        opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad],
                                lr=lr, weight_decay=1e-2)
        wait = 0
        for e in range(epochs):
            tr_loss, tr_f1, *_ = run_epoch(model, loaders["train"], opt, frozen)
            va_loss, va_f1, *_ = run_epoch(model, loaders["val"])
            mlflow.log_metrics({"train_loss": tr_loss, "val_loss": va_loss,
                                "train_f1": tr_f1, "val_f1": va_f1}, step=step)
            step += 1
            print(f"{name} {e+1}: val_loss={va_loss:.3f} val_f1={va_f1:.3f}")
            if va_f1 > best:
                best, best_state, wait = va_f1, copy.deepcopy(model.state_dict()), 0
            else:
                wait += 1
                if wait >= a.patience:
                    break
    model.load_state_dict(best_state)
    _, f1, y, p, conf = run_epoch(model, loaders["test"])
    mlflow.log_metrics({"test_acc": accuracy_score(y, p), "test_f1": f1})
    _, _, y_val, p_val, conf_val = run_epoch(model, loaders["val"])

    pd.DataFrame({
    "y_true": [classes[i] for i in y_val],
    "y_pred": [classes[i] for i in p_val],
    "confidence": conf_val
    }).to_csv("preds_val.csv", index=False)
    torch.save({"state_dict": model.state_dict(), "classes": classes}, "model.pt")
    mlflow.log_artifact("model.pt")
    save_preds(df, classes, y, p, conf, "preds.csv")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="splits.csv")
    ap.add_argument("--root", default="PlantVillage-Dataset")
    ap.add_argument("--mode", choices=["baseline", "finetune"], default="finetune")
    ap.add_argument("--head-epochs", type=int, default=3)
    ap.add_argument("--ft-epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    seed_all(a.seed)
    loaders, classes, df = get_loaders(a.csv, a.root, a.batch)
    mlflow.set_experiment("agri-vision")
    with mlflow.start_run(run_name=a.mode):
        mlflow.log_params(vars(a))
        if a.mode == "baseline":
            baseline(loaders, classes, df, a.root)
        else:
            finetune(loaders, classes, df, a)
