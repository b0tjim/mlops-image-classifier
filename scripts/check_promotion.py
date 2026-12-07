"""Refuse to switch the default MODEL_VERSION to a less accurate model.

The default version is the `MODEL_VERSION=` line in the Dockerfile (what ships).
CI compares it at the base commit with the working tree. If it changed, the new
version's test_accuracy (from models/<version>/metadata.json) must be >= the old.

Usage:  python -m scripts.check_promotion --base <git-ref>
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_RE = re.compile(r"MODEL_VERSION=(\S+)")


def default_version(dockerfile: str) -> str:
    match = DEFAULT_RE.search(dockerfile)
    if not match:
        raise ValueError("no MODEL_VERSION= line in Dockerfile")
    return match.group(1)


def accuracy(models_dir: Path, version: str) -> float:
    metadata = json.loads((models_dir / version / "metadata.json").read_text())
    return metadata["test_accuracy"]


def check(old: str, new: str, models_dir: Path) -> tuple[bool, str]:
    if old == new:
        return True, f"default model unchanged ({new})"
    old_acc, new_acc = accuracy(models_dir, old), accuracy(models_dir, new)
    verdict = f"{old} ({old_acc:.4f}) -> {new} ({new_acc:.4f})"
    if new_acc >= old_acc:
        return True, f"promotion allowed: {verdict}"
    return False, f"promotion refused, accuracy would drop: {verdict}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", required=True, help="git ref to compare against")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args(argv)

    base_dockerfile = subprocess.run(
        ["git", "show", f"{args.base}:Dockerfile"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    old = default_version(base_dockerfile)
    new = default_version(Path("Dockerfile").read_text())
    ok, message = check(old, new, args.models_dir)
    print(message)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
