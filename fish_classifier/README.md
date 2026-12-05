# ENSF 519 Final Project — OzFish Species Classification

This repository contains a reproducible comparison of a custom CNN trained from
scratch and an ImageNet-pretrained ResNet-18 for classifying cropped fish images
from the OzFish dataset.

The main deliverable is
[`notebooks/final_project_findings.ipynb`](notebooks/final_project_findings.ipynb).
It performs the data audit, creates a deployment-grouped split, trains the
models, evaluates imbalance treatments and augmentation choices, and builds the
tables and figures used in the final report.

## Important data requirement

The checked-in `data/` directory contains the complete metadata but not the full
crop collection. The separate `dataset_validation/` project at the repository
root contains a 91-image sample. Full experiments require the crop images
described by `data/crop_metadata.csv`. Extract them under `data/crops/`, use the
selected-crop archive described below, or set `OZFISH_ROOT` to the directory
containing the metadata and crops. The notebook verifies the expected 30,061
selected images before training.

## Google Colab (recommended)

### Option A: normal Drive folder

1. Copy this repository and the full OzFish crops to a folder in Google Drive,
   for example `MyDrive/ENSF519_FinalProject/fish_classifier`. Do **not** upload `.venv`, `.git`,
   `.tmp`, caches, or old results.
2. Open `notebooks/final_project_findings.ipynb` in Colab.
3. Select **Runtime > Change runtime type > T4 GPU** (or another GPU).
4. In the notebook configuration cell, set `DRIVE_PROJECT_DIR` if your Drive
   folder has a different name.
5. Run all cells. Runs are cached under `results/runs/`, so rerunning after a
   disconnect skips completed experiments.

The notebook uses paths relative to the repository and does not require editing
source files for Colab.

If the two single-seed ablations were completed on TALC, upload
`ozfish_talc_remaining_runs.tar.gz` to the root of **My Drive**. The notebook
validates and imports the two run directories into its persistent cache before
the training loop, so those experiments are skipped rather than retrained.

### Option B: one ZIP file (faster upload)

Create the clean bundle, which excludes the virtual environment and caches:

```powershell
python scripts/make_colab_bundle.py
```

The generated archive is saved as
`archives/ENSF519_FinalProject_colab.zip`. Upload that file to the root of
**My Drive**. Then upload
`notebooks/final_project_findings.ipynb` directly at
<https://colab.research.google.com/> and run it. Its first cell mounts Drive,
extracts the bundle to Colab's local disk, and keeps manifests, results, figures,
and checkpoints in `MyDrive/ENSF519_FinalProject_outputs` so they survive a
runtime disconnect.

The generated code bundle contains the metadata but no crop images. Upload
`archives/OzFish_full_crops.zip` separately to the root of **My Drive**.
The notebook automatically extracts that archive to Colab's local SSD.

The notebook-ready archive contains the 30,061 crops selected by the documented
eligibility rule, not all roughly 80,000 upstream OzFish crops. To reproduce it
from the official AIMS/Pawsey collection, run:

```powershell
python scripts/download_ozfish_project_crops.py
```

The downloader is resumable, validates every PNG, records the official dataset
DOI and license in the archive, and verifies the finished ZIP. It saves the
archive under `archives/`. Keep the filename exactly `OzFish_full_crops.zip`;
Windows may otherwise produce an incorrect double extension such as `.zip.zip`.

## Local setup

Python 3.10–3.13 is supported. With `uv`:

```powershell
uv sync
uv run python scripts/preflight.py
uv run jupyter lab
```

With an existing environment, install the dependencies from `pyproject.toml`
and add `src/` to `PYTHONPATH` or install the project in editable mode.

## Reproducing the main results

The notebook is the canonical ordered workflow. Equivalent command-line entry
points are also provided:

```powershell
uv run python scripts/prepare_data.py --data-root data
uv run python scripts/preflight.py
```

Training configurations, histories, predictions, metrics, and checkpoints are
written to uniquely named run directories. The final notebook tables are built
from those files rather than manually entered numbers.

### Downloading the completed runs

The complete report artifacts are available as
[`ENSF519_FinalProject_outputs.zip`](https://github.com/SpiroDouvis/ENSF519_FinalProject/releases/latest)
on the repository's latest GitHub Release. The archive contains the 14 run
directories reported in the notebook, including each `checkpoint.pt`, as well
as the manifests, figures, and aggregate result tables. Its SHA-256 checksum is:

```text
BE0B1FFCD90D23D69A5082AE47221DC8AEEF72625FE9A0C80634EFED82770411
```

After extraction, copy `ENSF519_FinalProject_outputs/results/runs/` to this
project's `results/runs/` directory to let the notebook reuse the cached runs.
The two single-seed ablations contain validation artifacts only; the 12
principal runs also contain their locked test evaluations.

See [`CODE_AND_NOTEBOOK_PLAN.md`](CODE_AND_NOTEBOOK_PLAN.md) for the experimental
rationale and rubric mapping.

## Attribution

The project uses the OzFish dataset, torchvision's ResNet-18 implementation and
ImageNet weights, PyTorch/scikit-learn, and general structural patterns adapted
from the ENSF 519 Assignment 4 course template. See
[`THIRD_PARTY_AND_AI_USE.md`](THIRD_PARTY_AND_AI_USE.md) for details.
