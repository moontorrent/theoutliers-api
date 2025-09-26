
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import joblib, json, os

app = FastAPI(title="Getiri Tahmin API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

bundle = joblib.load("model.pkl")
pipe = bundle["pipeline"] if isinstance(bundle, dict) and "pipeline" in bundle else bundle
features = json.load(open("features.json", "r", encoding="utf-8"))

# Load uniques
if os.path.exists("uniques.json"):
    uniques_data = json.load(open("uniques.json", "r", encoding="utf-8"))
else:
    uniques_data = {f: [] for f in features}

class PredictRequest(BaseModel):
    season: str | None = None
    subcategory: str | None = None
    musteri_segmenti: str | None = None
    color: str | None = None
    country_region: str | None = None

@app.get("/health")
def health():
    return {"ok": True}

@app.get("/uniques")
def uniques():
    mapping = {
        "Season": "season",
        "SubCategory": "subcategory",
        "Müşteri_Segmenti": "musteri_segmenti",
        "Color": "color",
        "Country_Region": "country_region"
    }
    return {mapping[k]: uniques_data.get(k, []) for k in features}

@app.post("/predict")
def predict(req: PredictRequest):
    row = {
        "Season": req.season,
        "SubCategory": req.subcategory,
        "Müşteri_Segmenti": req.musteri_segmenti,
        "Color": req.color,
        "Country_Region": req.country_region,
    }
    row = {k: v for k, v in row.items() if k in features}
    X_new = pd.DataFrame([row])
    proba = pipe.predict_proba(X_new)[0]
    p0, p1 = float(proba[0]), float(proba[1])
    label = "Pozitif Getiri" if p1 >= p0 else "Negatif Getiri"
    confidence = max(p0, p1)
    return {"label": label, "prob_positive": p1, "prob_negative": p0, "confidence": confidence}
