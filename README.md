# mlops-image-classifier

Serves a CIFAR-10 image classifier behind a FastAPI API in Docker, with versioned
model artifacts and a CI job that runs a real inference test.

The model follows the CNN from my earlier project
[vehicle-animal-classifier](https://github.com/b0tjim/vehicle-animal-classifier).

> Work in progress. See [ROADMAP.md](ROADMAP.md) for what's done and what's next.

## Local setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
ruff check .
pytest
uvicorn app.main:app --reload   # http://localhost:8000/health and /model
curl -F "file=@tests/fixtures/red.png" http://localhost:8000/predict   # top-3 classes
curl http://localhost:8000/metrics   # Prometheus: request count/latency, predictions_total
```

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
