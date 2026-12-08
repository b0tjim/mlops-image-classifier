# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-08

### Added

- CNN (`training/model.py`) matching the original vehicle-animal-classifier, trained on CIFAR-10.
- `training/train.py` writes versioned `models/<version>/` folders with `metadata.json` (sha256, test accuracy, git commit).
- Manual "Train model" GitHub Actions workflow that trains and commits a new model version.
- Model versions `v0` and `v1` (81.8% test accuracy).
- FastAPI app with `/health`, `/model`, `POST /predict` (top-3) and Prometheus `/metrics`.
- Model loader that selects `MODEL_VERSION` and refuses to serve a file whose sha256 doesn't match.
- Multi-stage Dockerfile and docker-compose for local runs.
- CI: ruff, pytest, Docker build plus a real inference smoke test against the running container.
- `scripts/evaluate.py` for per-class precision/recall/F1 and a confusion matrix.
- Promotion check that blocks switching the default model to a less accurate version.
- Release workflow that publishes the image to GHCR on `v*` tags, tagged with the app and model version.
- Dependabot for pip, Docker and GitHub Actions.

[0.1.0]: https://github.com/b0tjim/mlops-image-classifier/releases/tag/v0.1.0
