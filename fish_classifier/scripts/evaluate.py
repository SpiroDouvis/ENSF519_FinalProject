"""Evaluate a completed, locked run on the held-out test set."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ozfish.experiments import evaluate_test_run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("OZFISH_ROOT", REPO_ROOT / "data")))
    parser.add_argument("--crops-dir", type=Path)
    parser.add_argument("--manifests-dir", type=Path, default=REPO_ROOT / "data" / "manifests")
    args = parser.parse_args()
    summary = evaluate_test_run(
        args.run_dir,
        args.manifests_dir,
        args.crops_dir or args.data_root,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
