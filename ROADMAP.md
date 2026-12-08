# Roadmap

Serve a CIFAR-10 image classifier behind FastAPI in Docker. It has versioned models and a CI job that runs an inference test.
The model follows the CNN from [b0tjim/vehicle-animal-classifier](https://github.com/b0tjim/vehicle-animal-classifier) (3 conv blocks, BatchNorm, progressive dropout, 10 classes).

Work top to bottom, one or two small steps at a time.

## Foundation
- [x] 1. Project skeleton: `pyproject.toml` (Python 3.11+, FastAPI, pytest, ruff), `.gitignore`, `.env.example`, MIT `LICENSE`, short README stub
- [x] 2. `training/model.py`: build the CNN (same architecture as the original project) as a reusable `build_model()` function, with a unit test that checks input/output shapes
- [x] 3. `training/train.py`: CLI to train and save a model (`--epochs`, `--subset` for quick runs, `--out`), with CIFAR-10 loading and normalization
- [x] 4. Model versioning layout: `models/<version>/model.keras` plus `metadata.json` (version, classes, test accuracy, sha256, trained_at, git commit) written by `train.py`
- [x] 5. Manual `Train model` GitHub Actions workflow (the dev sandbox can't download CIFAR-10) and use it to train a tiny `v0` model (few epochs, small subset), committed with its metadata so the API and tests have a real artifact (document its low accuracy honestly)

## Serving API
- [x] 6. `app/model_loader.py`: load the model chosen by the `MODEL_VERSION` env var, verify the sha256 against metadata, and fail fast if it doesn't match
- [x] 7. `app/main.py`: FastAPI app with `GET /health` and `GET /model` (active version + metadata)
- [x] 8. `POST /predict`: accept an image upload, resize to 32x32 RGB with Pillow, and return the top-3 classes with probabilities. Reject non-images and oversized files with a 4xx
- [x] 9. Inference tests: pytest with sample images in `tests/fixtures/` that checks response shape, top-3 ordering, and error cases
- [x] 10. Prometheus `/metrics`: request count/latency plus a `predictions_total{model_version,label}` counter

## Container & CI
- [x] 11. Multi-stage `Dockerfile` (CPU-only TensorFlow, non-root user, healthcheck) and `docker-compose.yml` for local runs
- [x] 12. GitHub Actions CI: ruff + pytest on every push/PR
- [x] 13. CI inference job: build the image, start the container, POST a fixture image to `/predict`, and assert a valid JSON prediction
- [x] 14. Dependabot for pip, Docker and GitHub Actions

## Model lifecycle
- [x] 15. Train a better `v1` model (more epochs, full data) and record its accuracy in metadata (small enough to keep in git: 6.7 MB)
- [x] 16. `scripts/evaluate.py`: evaluate a model version on the CIFAR-10 test set and write precision/recall/F1 + confusion matrix to `models/<version>/eval.json`
- [x] 17. Promotion rule: a small script/CI check that refuses to switch the default `MODEL_VERSION` unless the new version's accuracy is >= the current one
- [x] 18. Publish the image to GHCR on version tags (`v*`), tagged with both the app version and the model version

## Polish
- [x] 19. README: Mermaid architecture diagram (train → versioned artifact → API container → CI inference test), what it demonstrates, how to run it locally and with Docker, sample `curl` request/response
- [x] 20. Status badges and `CHANGELOG.md`; v0.1.0 tag and GHCR publish check skipped for now (tag push unavailable from the automation sandbox); push `v0.1.0` manually to trigger the release workflow
