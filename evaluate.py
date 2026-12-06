import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             ConfusionMatrixDisplay)

ap = argparse.ArgumentParser()
ap.add_argument("--preds", default="preds.csv")
ap.add_argument("--out", default="reports")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(a.preds)
labels = sorted(set(df.y_true) | set(df.y_pred))
acc = accuracy_score(df.y_true, df.y_pred)
f1 = f1_score(df.y_true, df.y_pred, average="macro", zero_division=0)
print(f"Exactitude : {acc:.4f}\nF1 macro   : {f1:.4f}")
(out / "scores.txt").write_text(f"accuracy={acc:.4f}\nf1_macro={f1:.4f}\n")

rep = classification_report(df.y_true, df.y_pred, labels=labels,
                            output_dict=True, zero_division=0)
par_classe = pd.DataFrame(rep).T
par_classe.to_csv(out / "par_classe.csv")

for norm, name in [(None, "confusion.png"), ("true", "confusion_norm.png")]:
    fig, ax = plt.subplots(figsize=(12, 11))
    ConfusionMatrixDisplay.from_predictions(
        df.y_true, df.y_pred, labels=labels, normalize=norm, ax=ax,
        xticks_rotation=90, cmap="Greens",
        values_format=".2f" if norm else "d")
    ax.set_xlabel("Classe prédite"); ax.set_ylabel("Classe réelle")
    fig.tight_layout(); fig.savefig(out / name, dpi=150); plt.close(fig)

err = df[df.y_true != df.y_pred]
err.sort_values("confidence", ascending=False).to_csv(
    out / "erreurs.csv", index=False)

# Aide à l'analyse (étape 5 du guide)
pairs = (err.groupby(["y_true", "y_pred"]).size().rename("n")
         .reset_index().sort_values("n", ascending=False))
pairs.to_csv(out / "confusions.csv", index=False)
faibles = par_classe.loc[labels, ["precision", "recall", "f1-score", "support"]
                         ].sort_values("f1-score").head(5)
print("\nClasses au F1 le plus faible :\n", faibles.round(3).to_string())
print("\nPaires les plus confondues (réel -> prédit) :\n",
      pairs.head(5).to_string(index=False))
print("\nResultats dans", out)
