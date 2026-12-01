"""Train one cached experiment from the command line."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ozfish.experiments import run_experiment  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--seed", type=int, default=519)
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("OZFISH_ROOT", REPO_ROOT / "data")))
    parser.add_argument("--crops-dir", type=Path)
    parser.add_argument("--manifests-dir", type=Path, default=REPO_ROOT / "data" / "manifests")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "results" / "runs")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    data_config = json.loads((REPO_ROOT / "configs" / "data.json").read_text(encoding="utf-8"))
    experiment_config = json.loads((REPO_ROOT / "configs" / "experiments.json").read_text(encoding="utf-8"))
    config = {**data_config, **experiment_config}
    crops_dir = args.crops_dir or args.data_root
    summary = run_experiment(
        args.name,
        args.seed,
        args.manifests_dir,
        crops_dir,
        args.output_root,
        REPO_ROOT,
        config,
        force=args.force,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
