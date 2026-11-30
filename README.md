# ENSF519_FinalProject

ENSF 519 Group 12: fish species classification on the OzFish dataset. We compare a custom CNN trained from scratch with an ImageNet-pretrained ResNet-18.

## Data setup

The full set of crops (80,823 images, about 3.2 GB) is not stored in this repo. `.gitignore` excludes `*.zip` and `ozfish_data/crops/`. Each person sets it up locally:

1. Download the crops from the Pawsey Data Portal: https://storage.pawsey.org.au/public/m/FDFML/crops (linked from https://github.com/open-AIMS/ozfish). Save the zip in the project root.
2. Extract it with the original file names:

   ```
   python scripts/extract_crops.py crops-zip.zip ozfish_data/crops
   ```

   The portal adds a counter (`-1-1`, `-2-1`, ...) to the end of every filename. The script removes it so the names match `ozfish_data/crop_metadata.csv`. Don't extract the zip by hand.

The resulting layout:

```
ozfish_data/
  crop_metadata.csv     # uid, file_name, family, genus, species (in repo)
  frame_metadata.csv    # bounding boxes in the source frames (in repo)
  *.png                 # 91-image sample (in repo)
  crops/                # all 80,823 crops (local only, git-ignored)
```

## Notebooks

- `ozfish_dataset_validation.ipynb` checks that the dataset supports the proposal: schema, image integrity, class counts, a split grouped by source video, preprocessing, and a model smoke test.

## Dataset credit

Australian Institute of Marine Science (AIMS), University of Western Australia (UWA) and Curtin University. (2019). *OzFish Dataset - Machine learning dataset for Baited Remote Underwater Video Stations.* https://doi.org/10.25845/5e28f062c5097

The repo's MIT license covers our code only. The OzFish images and metadata remain under the dataset's own terms.
