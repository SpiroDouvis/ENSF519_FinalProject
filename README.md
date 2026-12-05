# ENSF519_FinalProject

ENSF 519 Group 12: fish species classification on the OzFish dataset. We compare a custom CNN trained from scratch with an ImageNet-pretrained ResNet-18.

## Repo layout

```
dataset_validation/          # early testing: checking the dataset could support the proposal
  ozfish_dataset_validation.ipynb
  ozfish_data/               # 91-image sample + metadata CSVs
fish_classifier/             # the actual project
  scripts/extract_crops.py
  data/
    crop_metadata.csv        # uid, file_name, family, genus, species
    frame_metadata.csv       # bounding boxes in the source frames
    crops/                   # all 80,823 crops (local only, git-ignored)
```

The complete implementation, executed findings notebook, setup instructions,
and attribution record are documented in
[`fish_classifier/README.md`](fish_classifier/README.md). The primary report
artifact is
[`fish_classifier/notebooks/final_project_findings.ipynb`](fish_classifier/notebooks/final_project_findings.ipynb).

## Trained checkpoints and results

Generated experiment artifacts are distributed separately from the Git history
so the repository remains quick to clone. Download
[`ENSF519_FinalProject_outputs.zip`](https://github.com/SpiroDouvis/ENSF519_FinalProject/releases/latest)
from the latest GitHub Release. The archive contains all 14 trained checkpoints,
run configurations, histories, validation and test predictions, per-class
metrics, split manifests, and generated figures.

To reuse the cached runs locally, copy the archive's `results/runs/` directory
to `fish_classifier/results/runs/`. These generated files are intentionally
Git-ignored.

## Data setup

The full set of crops (80,823 images, about 3.2 GB) is not stored in this repo. `.gitignore` excludes every `*.zip` file and any folder named `crops/`. Each person sets it up locally:

1. Download the crops from the Pawsey Data Portal: https://storage.pawsey.org.au/public/m/FDFML/crops (linked from https://github.com/open-AIMS/ozfish). Save the zip in `fish_classifier/data/`.
2. From the repo root, extract it with the original file names:

   ```
   python fish_classifier/scripts/extract_crops.py fish_classifier/data/crops-zip.zip fish_classifier/data/crops
   ```

   The portal adds a counter (`-1-1`, `-2-1`, ...) to the end of every filename. The script removes it so the names match `crop_metadata.csv`. Don't extract the zip by hand.

## Dataset credit

Australian Institute of Marine Science (AIMS), University of Western Australia (UWA) and Curtin University. (2019). *OzFish Dataset - Machine learning dataset for Baited Remote Underwater Video Stations.* https://doi.org/10.25845/5e28f062c5097

The repo's MIT license covers our code only. The OzFish images and metadata remain under the dataset's own terms.
