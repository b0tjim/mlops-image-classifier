"""FastAPI app that serves the versioned CIFAR-10 classifier."""

import io
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError

from app.metrics import PREDICTIONS, metrics_middleware
from app.metrics import router as metrics_router
from app.model_loader import load_model
from training.train import normalize

MAX_UPLOAD_BYTES = 5 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load once at startup so a missing or tampered model stops the server early.
    app.state.model = load_model()
    yield


app = FastAPI(title="mlops-image-classifier", lifespan=lifespan)
app.include_router(metrics_router)
app.middleware("http")(metrics_middleware)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/model")
def model_info(request: Request) -> dict:
    loaded = request.app.state.model
    return {"version": loaded.version, "metadata": loaded.metadata}


@app.post("/predict")
async def predict(request: Request, file: UploadFile) -> dict:
    # Read one byte past the limit so we can reject big files without loading them all.
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "file too large (max 5 MB)")
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB").resize((32, 32))
    except UnidentifiedImageError:
        raise HTTPException(415, "file is not a supported image") from None

    loaded = request.app.state.model
    batch = normalize(np.asarray(image)[np.newaxis])  # same scaling as training
    probs = loaded.model.predict(batch, verbose=0)[0]
    classes = loaded.metadata["classes"]
    top3 = np.argsort(probs)[::-1][:3]
    PREDICTIONS.labels(loaded.version, classes[top3[0]]).inc()
    return {
        "model_version": loaded.version,
        "predictions": [
            {"label": classes[i], "probability": float(probs[i])} for i in top3
        ],
    }
