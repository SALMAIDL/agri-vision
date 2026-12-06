# Predictions INVENTEES pour tester evaluate.py (jamais dans le rapport)
import random
import pandas as pd

random.seed(42)
classes = ["Tomato___healthy", "Tomato___Early_blight", "Potato___Late_blight"]
rows = []
for i in range(150):
    y = random.choice(classes)
    p = y if random.random() < 0.8 else random.choice(classes)
    rows.append((f"fake_{i}.jpg", y, p, round(random.uniform(0.4, 1.0), 3)))
pd.DataFrame(rows, columns=["path", "y_true", "y_pred", "confidence"]
             ).to_csv("preds_fake.csv", index=False)
