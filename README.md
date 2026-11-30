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
```

## License

MIT
