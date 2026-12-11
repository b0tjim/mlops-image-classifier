# How this project was built, and why

A step-by-step walkthrough of the decisions behind `mlops-image-classifier`,
in the order the [ROADMAP](ROADMAP.md) built it. The goal is that every file in
this repo can be explained in an interview: what it does, why it exists, and
what the alternative would have been.

## The big picture

[b0tjim/vehicle-animal-classifier](https://github.com/b0tjim/vehicle-animal-classifier)
is a CNN that classifies CIFAR-10 images (airplanes, cars, birds, cats, and so on).
It lives in a notebook-style project: you train it and look at the accuracy.
This repo answers the question that comes next: *how do you put a model like
that into production and keep it trustworthy?*

That's what "MLOps" means here: the same habits as normal DevOps (tests, CI,
containers, versioned releases, metrics), applied to an artifact that is a
trained file instead of source code.

```
train (GitHub Actions) -> models/<version>/ (model + metadata + sha256)
    -> FastAPI container (loads MODEL_VERSION, verifies sha256)
    -> CI: lint, unit tests, promotion check, real inference smoke test
    -> GHCR image on version tags
```

| Choice | Why |
|---|---|
| Same CNN as the original project | Shows continuity with earlier work; the interesting part here is the ops, not a new model |
| Models committed to git | v0 and v1 are small (v1 is 6.7 MB), so git is the simplest versioned store. Large models would go to object storage or a model registry (MLflow, DVC) |
| sha256 check on load | A model is a binary nobody can review in a diff; a checksum is the cheapest way to know you're serving what you trained |
| Training runs in GitHub Actions | The dev sandbox couldn't download CIFAR-10, and a CI runner gives a repeatable, logged training run |
| FastAPI | Same framework as bakery-orders-api, async file uploads, automatic OpenAPI docs |
| Inference test in CI against the real container | "Tests pass" and "the image actually serves predictions" are different claims; CI checks both |

---

## Step 1: Project skeleton

**What:** `pyproject.toml` (Python 3.11+, FastAPI, TensorFlow, Pillow,
prometheus-client; pytest, httpx and ruff as dev extras), `.gitignore`,
`.env.example`, MIT `LICENSE`, README stub.

**Why `pyproject.toml` and not `requirements.txt`:** one file holds
dependencies, dev extras and tool config, and `pip install -e ".[dev]"` gives
the same environment locally and in CI.

**The `opentelemetry-api<1.46` pin:** added later in step 12 when CI broke. A
new FastAPI release pulled an incompatible opentelemetry version. The pin
carries a `shortcut:` comment saying when it can be removed. In an interview,
this is a good example of a real dependency problem and how it was fixed in a
small, documented way.

## Step 2: The model (`training/model.py`)

**What:** `build_model()` returns the compiled CNN: three conv blocks (32, 64,
128 filters), each with two 3x3 convolutions + BatchNorm, then max-pool and a
dropout that grows (0.2, 0.3, 0.4), then a 128-unit dense layer, dropout 0.5
and a 10-way softmax.

**Why a function:** training, evaluation and tests all need the same
architecture. A function is the one place it is defined.

**Why progressive dropout:** deeper layers have more parameters and overfit
more easily, so they get more regularization. BatchNorm makes training faster
and more stable.

**Test:** `test_build_model_shapes` builds the model and checks the input is
32x32x3 and the output is 10 classes. `test_predictions_are_probabilities`
checks each output row sums to 1. Both are fast (no training), so they run on
every push.

## Step 3: Training CLI (`training/train.py`)

**What:** `python -m training.train --version v1 --epochs 20` loads CIFAR-10,
normalizes pixels to `[0, 1]`, trains, evaluates on the test set and saves a
`.keras` file. `--subset N` trains on only N images for quick runs.

**Why `normalize()` is its own function:** the API must scale pixels *exactly*
like training did, or predictions silently go wrong (this mismatch is a classic
"training/serving skew" bug). So `app/main.py` imports the same `normalize`
instead of copying the `/ 255.0`.

**Why `--subset`:** a full training run takes a long time. A subset lets tests
and smoke runs finish in seconds.

## Step 4: Model versioning (`models/<version>/`)

**What:** each training run writes a new folder:

- `model.keras`: the weights and architecture
- `metadata.json`: version, class names, test accuracy, **sha256** of the
  model file, `trained_at`, and the **git commit** it was trained from

**Why this layout:** a version is a folder you can point at with one env var.
The metadata answers "where did this model come from, and how good is it?"
without loading it.

**Versions are immutable:** `train.py` refuses to write to a folder that
already exists. If `v1` could be overwritten, "we serve v1" would stop meaning
one specific model. To change a model you make `v2`. This is the same idea as
never re-using a Docker tag or a git tag.

**Why class names are in metadata:** the API reads labels from the model's own
metadata, so a future model with different classes can't be paired with the
wrong label list.

## Step 5: Training in GitHub Actions (`.github/workflows/train.yml`)

**What:** a manual (`workflow_dispatch`) workflow with inputs for version,
epochs and subset. It trains on a GitHub runner and commits the new
`models/<version>/` folder back to main.

**Why:** the dev sandbox couldn't reach the CIFAR-10 download, but a GitHub
runner can. It also makes training reproducible: the run log shows exactly what
was trained, with which inputs, from which commit.

**Why manual and not on every push:** training is slow and doesn't need to run
for a README change. You train on purpose, then review the result.

**The v0 model:** trained for a few epochs on a small subset. Its test accuracy
is **10.1%**, the same as random guessing over 10 classes. The README is honest
about that. v0 exists so the API, the tests and the container have a real,
small model to load. It is a plumbing model, not a good one.

**Security detail:** workflow inputs are passed through `env:` and used as
`"$VERSION"`, not pasted straight into the shell with `${{ }}`. This avoids
script injection from a crafted input.

## Step 6: Model loader (`app/model_loader.py`)

**What:** `load_model()` reads `MODEL_VERSION` (default `v0`), finds
`models/<version>/`, recomputes the sha256 of `model.keras`, and compares it
with the metadata. If they differ it raises `ModelIntegrityError`. If the
folder doesn't exist it raises `FileNotFoundError`.

**Why fail fast:** a corrupted or swapped model doesn't crash. It just gives
wrong answers. It is better for the server to refuse to start, so the problem
shows up in the deploy and not in customer results.

**Why an env var:** the same image can serve any version it contains. You pick
one at deploy time with no rebuild (a 12-factor app pattern).

**Tests:** loads the committed v0, honors the env var, fails on an unknown
version, and fails when a model file is tampered with (a temp copy with one
changed byte).

## Step 7: FastAPI app (`app/main.py`, `/health`, `/model`)

**What:** the model loads once in FastAPI's `lifespan` handler and is stored
on `app.state`. `/health` returns `{"status": "ok"}`. `/model` returns the
active version and its metadata.

**Why load in `lifespan`:** loading TensorFlow and a model takes seconds. Doing
it per request would be very slow. Doing it at import time would make tests
and tools slow to import. `lifespan` runs once when the server starts.

**Why `/model`:** when someone reports a bad prediction, the first question is
"which model answered?". Ops and clients can check it directly.

## Step 8: `POST /predict`

**What:** accepts an uploaded file, opens it with Pillow, converts it to RGB,
resizes it to 32x32, normalizes it, runs the model and returns the top 3
labels with their probabilities, plus `model_version`.

**Input validation (this is a trust boundary):**

- **Size:** reads at most 5 MB + 1 byte. If it got the extra byte, the file is
  too big and the API returns **413**, without reading the whole upload into
  memory.
- **Type:** if Pillow can't identify the image, the API returns **415**.
- **Missing file:** FastAPI returns **422** on its own.

**Why `.convert("RGB")`:** PNGs can have an alpha channel, and grayscale JPEGs
have one channel. The model needs exactly 3.

**Why top-3:** CIFAR images are tiny and ambiguous (cat vs dog). Showing the
runner-up classes is more useful than a single answer.

## Step 9: Inference tests (`tests/test_main.py`)

**What:** FastAPI's `TestClient` posts fixture images (`red.png`, `gray.jpg`)
and checks: 3 predictions, sorted by probability, every probability between 0
and 1, and the right version. Error tests cover a text file (415), an
oversized upload (413) and a missing file (422).

**Why assert the shape and not specific labels:** v0 is basically random, so
"a red square is a truck" isn't a stable fact to test. The contract
(shape, sort order, valid probabilities, errors) is what clients depend on.

## Step 10: Prometheus metrics (`app/metrics.py`)

**What:** `/metrics` exposes:

- `http_requests_total{method,path,status}`
- `http_request_duration_seconds{method,path}` (histogram)
- `predictions_total{model_version,label}`

**Why the route template as `path`:** a label value for every raw URL would
create unlimited time series (a "cardinality explosion"). Using the route
pattern, and `"unmatched"` for 404s, keeps it bounded.

**Why count predictions per label:** this is a cheap form of **drift
monitoring**. If the model suddenly says "frog" for half of all images after a
deploy, or the real-world input changes, the label distribution shows it in a
Grafana panel. The same pattern as bakery-orders-api, so it would plug straight
into the k8s-observability-lab Prometheus.

## Step 11: Docker (`Dockerfile`, `docker-compose.yml`)

**What:** a multi-stage build.

- **builder:** creates a virtualenv and installs dependencies.
- **runtime:** a fresh `python:3.12-slim` with only the venv, the source and
  `models/`. It runs as a non-root user (`uid 10001`), sets
  `MODEL_VERSION=v0` and has a `HEALTHCHECK` with a 30-second start period.

**Why multi-stage:** build tools and pip caches stay out of the final image.

**Why non-root:** if someone breaks into the app, they don't get root in the
container.

**Why the long start period:** importing TensorFlow and loading the model takes
a while. Without it, Docker would mark the container unhealthy while it is
still starting.

**CPU-only TensorFlow:** the PyPI `tensorflow` wheel on Linux is CPU-only, which
is right for a small model on a normal server. GPUs would cost a lot more for
no real gain here.

**docker-compose:** one service, `docker compose up`, with `MODEL_VERSION`
passed through from `.env` so you can switch models locally.

## Step 12: CI (`.github/workflows/ci.yml`: `lint`, `test`)

**What:** on every push and pull request: `ruff check`, `ruff format --check`,
and `pytest`.

**Why ruff:** one fast tool for linting and formatting, so style is never a
review discussion.

**`permissions: contents: read`:** the workflow token can only read the repo.
Least privilege by default, raised only where a job needs it (like the release
job).

## Step 13: CI inference smoke test (`inference` job)

**What:** CI builds the real image, runs it, waits up to two minutes for
`/health`, then `curl`s `red.png` to `/predict` and uses `jq` to check the
response: version `v0`, exactly 3 predictions, string labels, probabilities in
`[0, 1]`. If anything fails, it prints `docker logs`.

**Why on top of pytest:** pytest runs the code from the checkout. This job
checks the *image*: that `models/` was copied in, the non-root user can read
it, the dependencies install, and uvicorn starts. Many "works on my machine"
bugs only show up there.

## Step 14: Dependabot (`.github/dependabot.yml`)

**What:** weekly update PRs for pip, the Docker base image and GitHub Actions.

**Why:** TensorFlow, Pillow and FastAPI get security fixes often. Dependabot
opens a PR, CI (including the inference test) checks it, and a human merges.

## Step 15: A real model, v1

**What:** trained with the Train model workflow on the full dataset for more
epochs. **81.84% test accuracy**, 6.7 MB, committed as `models/v1/`.

**Why keep it in git:** at 6.7 MB it's fine. A much bigger model would belong
in object storage or a registry like MLflow or DVC, with only the metadata in
git.

**The workflow timeout:** the first full-data run took longer than expected
(the CIFAR-10 download alone took about 30 minutes), so the timeout was raised
to 120 minutes in its own commit.

## Step 16: Evaluation (`scripts/evaluate.py`)

**What:** `python -m scripts.evaluate --version v1` runs the model on the
CIFAR-10 test set and writes `models/<version>/eval.json` with accuracy, macro
F1, per-class precision/recall/F1/support, and the 10x10 confusion matrix.

**Why more than accuracy:** one number hides which classes are weak. In
CIFAR-10 the CNN usually mixes up cats and dogs. The confusion matrix shows
that clearly.

**Why compute it with NumPy instead of scikit-learn:** it's about 15 lines
(`np.add.at` to count, then divide), and it avoids a big dependency for one
function. A class the model never predicts gets 0 instead of a divide-by-zero
warning, and there's a test for exactly that case.

## Step 17: Promotion rule (`scripts/check_promotion.py`, `promotion` job)

**What:** the default model is the `MODEL_VERSION=` line in the Dockerfile
(that's what ships). The CI job reads that line at the base commit and in the
new code. If it changed, the new version's `test_accuracy` must be **greater
than or equal to** the old one, or the job fails.

**Why:** this is a simple quality gate. Nobody can ship a worse model by
accident, for example by mistyping `v0` over `v1`. Real teams use the same idea
in model registries ("only promote if it beats the champion").

**Why the Dockerfile is the source of truth:** the image is the thing that
gets deployed, so the default baked into it is the one that matters.

**Honest note:** the default is still `v0`. The rule allows promoting to `v1`
(0.8184 >= 0.101), but that switch hasn't been made yet. The CI inference test
also expects `"v0"`, so promoting means changing both lines in one commit. That
would be a nice first live demo of the gate.

## Step 18: Publish to GHCR (`.github/workflows/release.yml`)

**What:** pushing a tag like `v0.1.0` builds the image and pushes it to
`ghcr.io/b0tjim/mlops-image-classifier` with these tags: `0.1.0`,
`0.1.0-model-v0`, `model-v0` and `latest`.

**Why tag with the model version too:** an image is *code + model*. The tag
tells you both without pulling the image.

**Auth:** the built-in `GITHUB_TOKEN` with `packages: write` on that job only.
No personal access token is stored anywhere.

**Build cache:** `cache-from/to: type=gha` reuses the TensorFlow layer between
releases, which saves minutes per build.

## Steps 19-20: README, badges, CHANGELOG, v0.1.0

**What:** a README with a Mermaid diagram, what the project demonstrates, how
to run it locally and with Docker, and a sample `curl` request and response.
CI badges and a `CHANGELOG.md` in the Keep a Changelog format.

**The v0.1.0 tag:** the automation sandbox couldn't push tags, so the
roadmap step was reworded and the tag is left for a manual push:

```bash
git tag -a v0.1.0 -m "v0.1.0"
git push origin v0.1.0
```

That triggers the release workflow. Its run in the Actions tab is the proof
that the image was published.

---

## Things I'd do next (good interview talking points)

- **Promote v1** to the default (change the Dockerfile and the CI `jq` check
  together) and watch the promotion gate pass.
- **Move models out of git** into object storage or MLflow once they get
  bigger. Keep `metadata.json` in git as the pointer.
- **Data drift alerts:** a Prometheus alert when the `predictions_total` label
  mix moves far from its normal spread.
- **Batch or async inference** if traffic grows: right now one request runs one
  prediction.
- **Deploy it** with the k8s-observability-lab chart or the ArgoCD platform, so
  all five projects run together.
