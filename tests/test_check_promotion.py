import json

import pytest

from scripts.check_promotion import check, default_version


@pytest.fixture
def models_dir(tmp_path):
    for version, acc in {"v0": 0.30, "v1": 0.80, "v2": 0.80}.items():
        (tmp_path / version).mkdir()
        (tmp_path / version / "metadata.json").write_text(
            json.dumps({"test_accuracy": acc})
        )
    return tmp_path


def test_default_version_reads_dockerfile_env():
    assert default_version("ENV A=1 \\\n    MODEL_VERSION=v3\n") == "v3"


def test_default_version_requires_the_line():
    with pytest.raises(ValueError):
        default_version("FROM python:3.12-slim\n")


@pytest.mark.parametrize(
    ("old", "new", "allowed"),
    [
        ("v0", "v0", True),  # unchanged
        ("v0", "v1", True),  # better
        ("v1", "v2", True),  # equal
        ("v1", "v0", False),  # worse
    ],
)
def test_check(models_dir, old, new, allowed):
    ok, _ = check(old, new, models_dir)
    assert ok is allowed
