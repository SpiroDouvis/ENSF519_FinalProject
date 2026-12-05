"""OzFish metadata parsing, transforms, Dataset, and DataLoader helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

from .reproducibility import seed_worker


EXPECTED_SELECTED_CLASSES = 15
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

FILENAME_PATTERN = re.compile(
    r"^(?P<deployment>.+?)_(?P<camera>[LR])\."
    r"(?P<video_ext>avi|mp4|mpeg|mov|mts)\."
    r"(?P<frame>\d+)\."
    r"(?P<x0>-?\d+)\.(?P<y0>-?\d+)\."
    r"(?P<x1>-?\d+)\.(?P<y1>-?\d+)\."
    r"(?P<image_ext>png|jpe?g)$",
    re.IGNORECASE,
)

AMBIGUOUS_SPECIES = re.compile(
    r"^(?:spp?\.?\s*\d*|sp\d+|unknown|unk|undefined|nan)?$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CropFilename:
    deployment: str
    camera: str
    frame: int
    x0: int
    y0: int
    x1: int
    y1: int


def parse_crop_filename(file_name: str) -> CropFilename:
    """Parse an OzFish crop name and merge stereo views by deployment ID."""

    match = FILENAME_PATTERN.match(Path(file_name).name)
    if not match:
        raise ValueError(f"Unrecognized OzFish crop filename: {file_name}")
    values = match.groupdict()
    return CropFilename(
        deployment=values["deployment"],
        camera=values["camera"].upper(),
        frame=int(values["frame"]),
        x0=int(values["x0"]),
        y0=int(values["y0"]),
        x1=int(values["x1"]),
        y1=int(values["y1"]),
    )


def _safe_parse(file_name: str) -> CropFilename | None:
    try:
        return parse_crop_filename(file_name)
    except ValueError:
        return None


def load_metadata(csv_path: str | Path) -> pd.DataFrame:
    """Load and validate crop metadata and add labels/deployment fields."""

    csv_path = Path(csv_path)
    metadata = pd.read_csv(csv_path)
    metadata.columns = [str(column).strip().lower() for column in metadata.columns]
    required = {"file_name", "family", "genus", "species"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")

    for column in required:
        metadata[column] = metadata[column].astype("string").str.strip()

    if metadata["file_name"].duplicated().any():
        duplicate = metadata.loc[metadata["file_name"].duplicated(), "file_name"].iloc[0]
        raise ValueError(f"Duplicate crop filename in metadata: {duplicate}")

    parsed = metadata["file_name"].map(_safe_parse)
    malformed = parsed.isna()
    if malformed.any():
        examples = metadata.loc[malformed, "file_name"].head(5).tolist()
        raise ValueError(f"Could not parse {int(malformed.sum())} filenames, e.g. {examples}")

    metadata["deployment"] = parsed.map(lambda item: item.deployment)
    metadata["camera"] = parsed.map(lambda item: item.camera)
    metadata["frame"] = parsed.map(lambda item: item.frame)
    metadata["label"] = metadata["genus"] + " " + metadata["species"]
    metadata["formal_species"] = (
        metadata["genus"].notna()
        & metadata["species"].notna()
        & ~metadata["species"].fillna("").str.match(AMBIGUOUS_SPECIES)
    )
    return metadata


def species_statistics(metadata: pd.DataFrame) -> pd.DataFrame:
    """Return image and independent-deployment counts for each formal label."""

    return (
        metadata.groupby("label", observed=True)
        .agg(
            images=("file_name", "size"),
            deployments=("deployment", "nunique"),
            family=("family", "first"),
            genus=("genus", "first"),
            species=("species", "first"),
            formal_species=("formal_species", "all"),
        )
        .sort_values(["images", "deployments"], ascending=False)
    )


def select_species(
    metadata: pd.DataFrame,
    min_images: int = 1000,
    min_deployments: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the predeclared, performance-independent species rule."""

    statistics = species_statistics(metadata)
    selected_statistics = statistics[
        statistics["formal_species"]
        & (statistics["images"] >= min_images)
        & (statistics["deployments"] >= min_deployments)
    ].copy()
    selected_labels = sorted(selected_statistics.index.tolist())
    class_to_index = {label: index for index, label in enumerate(selected_labels)}
    selected = metadata[metadata["label"].isin(selected_labels)].copy()
    selected["label_idx"] = selected["label"].map(class_to_index).astype(int)
    return selected, selected_statistics.loc[selected_labels]


def discover_crop_directory(data_root: str | Path, file_names: Sequence[str]) -> Path:
    """Locate the directory holding crops without assuming one archive layout."""

    data_root = Path(data_root).expanduser().resolve()
    sample_names = list(file_names[: min(100, len(file_names))])
    candidates = [
        data_root,
        data_root / "crops",
        data_root / "images",
        data_root / "crop_images",
        data_root / "full_crops",
    ]
    scored = [
        (sum((candidate / name).is_file() for name in sample_names), candidate)
        for candidate in candidates
        if candidate.is_dir()
    ]
    if scored and max(scored, key=lambda item: item[0])[0] > 0:
        return max(scored, key=lambda item: item[0])[1]

    # Archive layouts sometimes add a single wrapper directory. Search by one
    # known filename, then use its parent as the flat crop directory.
    for name in sample_names[:10]:
        matches = list(data_root.rglob(name))
        if matches:
            return matches[0].parent
    return data_root


def attach_image_paths(
    metadata: pd.DataFrame,
    data_root: str | Path,
    crops_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Attach portable relative paths and an existence flag to metadata."""

    data_root = Path(data_root).expanduser().resolve()
    if crops_dir is None:
        crops_path = discover_crop_directory(data_root, metadata["file_name"].tolist())
    else:
        crops_path = Path(crops_dir).expanduser().resolve()

    output = metadata.copy()
    output["relative_path"] = output["file_name"]
    output["image_exists"] = output["file_name"].map(
        lambda name: (crops_path / str(name)).is_file()
    )
    return output, crops_path


class PadToSquare:
    """Pad a PIL image symmetrically so resizing does not distort its shape."""

    def __init__(self, fill: int | tuple[int, int, int] = 0):
        self.fill = fill

    def __call__(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        side = max(width, height)
        left = (side - width) // 2
        top = (side - height) // 2
        return ImageOps.expand(
            image,
            border=(left, top, side - width - left, side - height - top),
            fill=self.fill,
        )


def build_transform(
    image_size: int = 224,
    augment: bool = False,
    grayscale: bool = False,
    mild_photometric: bool = False,
) -> T.Compose:
    """Build the documented label-preserving train/evaluation transform."""

    steps: list[object] = [PadToSquare()]
    if augment:
        steps.extend(
            [
                T.RandomHorizontalFlip(p=0.5),
                T.RandomAffine(
                    degrees=10,
                    translate=(0.05, 0.05),
                    scale=(0.9, 1.1),
                    fill=0,
                ),
            ]
        )
    if mild_photometric:
        # Deliberately no hue or saturation jitter: species color patterns may
        # be label-relevant.
        steps.append(T.ColorJitter(brightness=0.15, contrast=0.15))
    if grayscale:
        steps.append(T.Grayscale(num_output_channels=3))
    steps.extend(
        [
            T.Resize((image_size, image_size), antialias=True),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return T.Compose(steps)


class OzFishDataset(Dataset):
    """Return image/label pairs from a portable manifest DataFrame."""

    def __init__(
        self,
        rows: pd.DataFrame,
        crops_dir: str | Path,
        transform: object | None = None,
    ) -> None:
        self.rows = rows.reset_index(drop=True).copy()
        self.crops_dir = Path(crops_dir)
        self.transform = transform
        required = {"relative_path", "label_idx"}
        missing = required - set(self.rows.columns)
        if missing:
            raise ValueError(f"Manifest is missing columns: {sorted(missing)}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor | Image.Image, int]:
        row = self.rows.iloc[index]
        path = self.crops_dir / str(row["relative_path"])
        with Image.open(path) as source:
            image = source.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(row["label_idx"])


def class_weights(rows: pd.DataFrame, num_classes: int) -> torch.Tensor:
    """Return inverse-frequency class weights normalized to mean one."""

    counts = np.bincount(rows["label_idx"].to_numpy(), minlength=num_classes)
    if np.any(counts == 0):
        raise ValueError("Every class must occur in the training split")
    weights = len(rows) / (num_classes * counts.astype(np.float64))
    weights /= weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def make_loader(
    rows: pd.DataFrame,
    crops_dir: str | Path,
    transform: object,
    batch_size: int,
    num_workers: int,
    seed: int,
    training: bool,
    weighted_sampling: bool = False,
    prefetch_factor: int = 2,
) -> DataLoader:
    """Construct a seeded DataLoader with optional inverse-frequency sampling."""

    dataset = OzFishDataset(rows, crops_dir, transform)
    generator = torch.Generator().manual_seed(seed)
    sampler = None
    shuffle = training
    if weighted_sampling:
        counts = rows["label_idx"].value_counts().to_dict()
        sample_weights = rows["label_idx"].map(lambda label: 1.0 / counts[label]).to_numpy()
        sampler = WeightedRandomSampler(
            torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(rows),
            replacement=True,
            generator=generator,
        )
        shuffle = False

    kwargs: dict[str, object] = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle if sampler is None else False,
        "sampler": sampler,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": seed_worker,
        "generator": generator,
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(**kwargs)


def manifest_columns() -> list[str]:
    """Return the canonical column ordering saved in train/val/test split manifests."""

    return [
        "file_name",
        "relative_path",
        "family",
        "genus",
        "species",
        "label",
        "label_idx",
        "deployment",
        "camera",
        "frame",
        "split",
    ]
