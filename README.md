# mlops-image-classifier

[![CI](https://github.com/b0tjim/mlops-image-classifier/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/b0tjim/mlops-image-classifier/actions/workflows/ci.yml)
[![Release](https://github.com/b0tjim/mlops-image-classifier/actions/workflows/release.yml/badge.svg)](https://github.com/b0tjim/mlops-image-classifier/actions/workflows/release.yml)
[![License: MIT](https://img.shields.io/github/license/b0tjim/mlops-image-classifier)](LICENSE)

Serves a CIFAR-10 image classifier behind a FastAPI API in Docker, with versioned
model artifacts and a CI job that runs a real inference test.

The model follows the CNN from my earlier project
[vehicle-animal-classifier](https://github.com/b0tjim/vehicle-animal-classifier).

## Architecture

```mermaid
flowchart LR
    subgraph Train["Train model workflow (manual, GitHub Actions)"]
        D[CIFAR-10 download] --> T[training/train.py]
    end
    T --> A["models/v0, v1, .../<br/>model.keras + metadata.json<br/>(sha256, accuracy)"]
    A --> E[scripts/evaluate.py<br/>eval.json]
    A --> I["Docker image<br/>FastAPI + MODEL_VERSION"]
    I --> P["/predict, /model, /health, /metrics"]
    subgraph CI["CI on every push"]
        L[ruff + pytest] --> S[build image, start container,<br/>POST fixture to /predict]
        PR[promotion check:<br/>new default accuracy >= old]
    end
    I --> S
    A --> PR
    I -->|"v* tag"| G[GHCR image<br/>tagged app + model version]
```

## What it demonstrates

- **Model versioning**: every model is an immutable `models/<version>/` folder with
  metadata; the API picks one with `MODEL_VERSION` and refuses to start if the file's
  sha256 doesn't match its metadata.
- **Reproducible training in CI**: a manual workflow trains on the full dataset and
  commits the new version, so training doesn't depend on my laptop.
- **Serving**: FastAPI upload endpoint with input validation (size limit, non-image
  rejection) and Prometheus metrics, including predictions per model version and label.
- **Testing at two levels**: pytest inference tests against fixture images, plus a CI
  job that runs the real Docker container and checks a prediction.
- **Promotion gate**: CI blocks switching the default model to a less accurate one.
- **Release**: version tags publish the image to GHCR.

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
ruff check .
pytest
MODEL_VERSION=v1 uvicorn app.main:app --reload   # http://localhost:8000/docs
```

## Run it with Docker

```bash
docker compose up --build                     # serves the Dockerfile default (v0)
MODEL_VERSION=v1 docker compose up --build    # serve the trained v1 model
```

## Sample request

```bash
curl -F "file=@tests/fixtures/red.png" http://localhost:8000/predict
```

Real response from `v1` for the solid-red fixture image (it isn't a CIFAR-10 object,
so the model is unsure):

```json
{
  "model_version": "v1",
  "predictions": [
    {"label": "airplane", "probability": 0.574},
    {"label": "frog", "probability": 0.206},
    {"label": "bird", "probability": 0.128}
  ]
}
```

Probabilities are rounded here; the API returns full floats. Other endpoints:
`GET /health`, `GET /model` (active version + metadata), `GET /metrics` (Prometheus).

## Models

Each trained model lives in an immutable `models/<version>/` folder with a
`metadata.json` (classes, test accuracy, sha256, trained_at, git commit).
Models are trained by the manual **Train model** GitHub Actions workflow
(`.github/workflows/train.yml`), which downloads CIFAR-10 on the runner and commits
the new folder.

| Version | Training run | Test accuracy | Notes |
|---------|--------------|---------------|-------|
| `v0` | 3 epochs, 5,000 images | 10.1% (chance level) | Placeholder artifact so the API and tests have a real model. Not useful for predictions. |
| `v1` | 15 epochs, full 50,000 images | 81.8% | Trained by the same workflow. 6.7 MB, so it stays in git. Not the default yet. |

The default version is the `MODEL_VERSION=` line in the `Dockerfile`. The CI
`promotion` job (`python -m scripts.check_promotion --base <ref>`) fails if a change
switches that default to a model with lower test accuracy than the current one.

## License

MIT
