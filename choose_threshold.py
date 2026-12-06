# Choix du seuil de confiance sur preds_val.csv (jamais sur le test)
import argparse
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--preds", default="preds_val.csv")
ap.add_argument("--target", type=float, default=0.99,
                help="exactitude minimale visee sur les images acceptees")
a = ap.parse_args()

df = pd.read_csv(a.preds)
ok = df.y_true == df.y_pred
rows = []
for t in [x / 100 for x in range(50, 100, 5)] + [0.97, 0.99]:
    kept = df.confidence >= t
    rows.append((t, kept.mean(), ok[kept].mean() if kept.any() else float("nan")))
tab = pd.DataFrame(rows, columns=["seuil", "part_acceptee", "exactitude_acceptees"])
print(tab.round(4).to_string(index=False))
good = tab[tab.exactitude_acceptees >= a.target]
if len(good):
    print(f"\nPlus petit seuil atteignant {a.target:.0%} : {good.seuil.iloc[0]}")
else:
    print(f"\nAucun seuil n'atteint {a.target:.0%}")
