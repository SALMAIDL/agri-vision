import io, os
from pathlib import Path
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from torch import nn
from torchvision import transforms as T
from torchvision.models import efficientnet_b0

MODEL_PATH = os.getenv("MODEL_PATH", "model_B.pt")
THRESHOLD = float(os.getenv("THRESHOLD", "0.80"))   # choisi sur la validation reelle (256 photos PlantDoc)

def load_model():
    if os.path.exists(MODEL_PATH):
        ck = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        classes, state = ck["classes"], ck["state_dict"]
    else:                       # modele non entraine, pour developper l'API
        classes, state = [f"classe_{i}" for i in range(15)], None
    model = efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
    if state:
        model.load_state_dict(state)
    return model.eval(), classes, state is not None

model, classes, trained = load_model()
tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
app = FastAPI(title="Agri-vision")

@app.get("/", include_in_schema=False)
def demo():
    return FileResponse(Path(__file__).with_name("demo.html"))

@app.get("/health")
def health():
    return {"status": "ok", "trained_model": trained,
            "model": MODEL_PATH, "threshold": THRESHOLD, "classes": len(classes)}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "Fichier image invalide")
    with torch.no_grad():
        proba = model(tf(img).unsqueeze(0)).softmax(1)[0]
    p, i = proba.topk(min(3, len(classes)))
    top = [{"classe": classes[k], "probabilite": round(v, 4)}
           for v, k in zip(p.tolist(), i.tolist())]
    sure = trained and top[0]["probabilite"] >= THRESHOLD
    return {"prediction": top[0]["classe"] if sure else "incertain",
            "probabilite": top[0]["probabilite"], "top3": top,
            "message": None if sure else
            "Incertain, vérification humaine recommandée"}
