"""FastAPI app that serves the versioned CIFAR-10 classifier."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from app.model_loader import load_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load once at startup so a missing or tampered model stops the server early.
    app.state.model = load_model()
    yield


app = FastAPI(title="mlops-image-classifier", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/model")
def model_info(request: Request) -> dict:
    loaded = request.app.state.model
    return {"version": loaded.version, "metadata": loaded.metadata}
