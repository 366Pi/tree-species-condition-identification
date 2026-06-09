"""
main.py — FastAPI backend
Place in: app/main.py
Run with: uvicorn app.main:app --reload
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path

from app.predictor import TreePredictor

BASE_DIR     = Path(__file__).parent
STATIC_DIR   = BASE_DIR / "static"
MODEL_PATH   = Path("outputs/checkpoints/best_model.pth")
MAPPING_PATH = Path("outputs/checkpoints/species_mapping.json")

app = FastAPI(title="Tree Species Detector", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

predictor = None

@app.on_event("startup")
async def load_model():
    global predictor
    if MODEL_PATH.exists() and MAPPING_PATH.exists():
        try:
            predictor = TreePredictor(str(MODEL_PATH), str(MAPPING_PATH))
            print("[API] ✓ Model ready")
        except Exception as e:
            print(f"[API] ✗ Model load failed: {e}")
    else:
        missing = []
        if not MODEL_PATH.exists():   missing.append(str(MODEL_PATH))
        if not MAPPING_PATH.exists(): missing.append(str(MAPPING_PATH))
        print(f"[API] ✗ Missing files: {missing}")

@app.get("/")
async def root():
    return FileResponse(str(STATIC_DIR / "index.html"))

@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": predictor is not None}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "Only image files accepted.")
    contents = await file.read()
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(400, "Image too large. Max 10MB.")
    if predictor is None:
        raise HTTPException(503, "Model not loaded. Check server logs.")
    try:
        return JSONResponse(predictor.predict(contents, top_k=3))
    except Exception as e:
        raise HTTPException(500, f"Prediction failed: {str(e)}")