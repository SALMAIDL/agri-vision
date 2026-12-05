# Cree un petit splits.csv provisoire (7 images par classe)
from pathlib import Path
import pandas as pd

root = Path("PlantVillage-Dataset")
rows = []
for d in sorted((root / "raw/color").iterdir()):
    if d.name.split("___")[0] not in ("Tomato", "Potato", "Corn_(maize)", "Grape"):
        continue
    for i, p in enumerate(sorted(d.iterdir())[:7]):
        split = "train" if i < 5 else ("val" if i == 5 else "test")
        rows.append((p.relative_to(root).as_posix(), d.name, len(rows), split))
df = pd.DataFrame(rows, columns=["path", "label", "group", "split"])
df.to_csv("sample.csv", index=False)
print(len(df), "images,", df.label.nunique(), "classes")
