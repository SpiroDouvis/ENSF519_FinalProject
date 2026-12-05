"""Generate the canonical findings notebook from reviewable source cells."""

from __future__ import annotations

import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = REPO_ROOT / "notebooks" / "final_project_findings.ipynb"


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.strip() + "\n"}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip() + "\n",
    }


cells = [
    markdown(
        r"""
# OzFish Species Identification with Deep Learning

**ENSF 519 Final Project — Group 12**
Isabelle Gaudet, Dylan Wenaas, Spiro Douvis, and Kamand Ghorbanzadeh

This notebook is the executable record of our investigation. We compare a custom CNN trained from scratch with an ImageNet-pretrained ResNet-18, diagnose class imbalance before correcting it, test label-preserving augmentation and grayscale representations, and report leakage-safe multi-seed results.

> **Before Run all:** In Colab select **Runtime → Change runtime type → T4 GPU** (or another GPU). The complete OzFish crop archive must be inside the Drive project folder. The repository only includes a 91-image validation sample, and the notebook deliberately refuses to train on it.
"""
    ),
    markdown(
        r"""
## 0. Protocol and safeguards

The protocol was fixed before inspecting model results:

- Formally named species are included only when they have at least 1,000 crops and 20 independent deployments.
- A deployment, including both left/right cameras and all frames, belongs to exactly one split.
- The test set is not evaluated until every experiment has completed and configurations are ranked by validation macro F1.
- The uncorrected Custom CNN and ResNet-18 are measured before weighted loss or weighted sampling.
- Main experiments use three training seeds and report mean ± sample standard deviation.
- Hue/saturation jitter is excluded because species-specific color patterns may be label-relevant.
"""
    ),
    code(
        r"""
# Colab/Drive setup. Supports either an extracted Drive folder or one clean ZIP.
import os, sys, zipfile
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
DRIVE_PROJECT_DIR = Path("/content/drive/MyDrive/ENSF519_FinalProject/fish_classifier")
DRIVE_PROJECT_ZIP = Path("/content/drive/MyDrive/ENSF519_FinalProject_colab.zip")

if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    if DRIVE_PROJECT_ZIP.is_file():
        extract_root = Path("/content/ensf519_project")
        marker = extract_root / ".extracted"
        if not marker.is_file():
            extract_root.mkdir(parents=True, exist_ok=True)
            print(f"Extracting {DRIVE_PROJECT_ZIP.name} to Colab local SSD...")
            with zipfile.ZipFile(DRIVE_PROJECT_ZIP) as archive:
                archive.extractall(extract_root)
            marker.touch()
        matches = list(extract_root.rglob("pyproject.toml"))
        if len(matches) != 1:
            raise RuntimeError(f"Expected one project in ZIP; found {len(matches)}: {matches}")
        PROJECT_ROOT = matches[0].parent
        PERSISTENT_ROOT = Path("/content/drive/MyDrive/ENSF519_FinalProject_outputs")
        PERSISTENT_ROOT.mkdir(parents=True, exist_ok=True)
    elif (DRIVE_PROJECT_DIR / "pyproject.toml").is_file():
        PROJECT_ROOT = DRIVE_PROJECT_DIR
        PERSISTENT_ROOT = DRIVE_PROJECT_DIR
    else:
        raise FileNotFoundError(
            f"Neither {DRIVE_PROJECT_DIR} nor {DRIVE_PROJECT_ZIP} exists. "
            "Upload the clean Colab ZIP to the root of My Drive."
        )
else:
    PROJECT_ROOT = Path.cwd().resolve()
    if PROJECT_ROOT.name == "notebooks":
        PROJECT_ROOT = PROJECT_ROOT.parent
    PERSISTENT_ROOT = PROJECT_ROOT

if not (PROJECT_ROOT / "pyproject.toml").is_file():
    raise FileNotFoundError(
        f"Project not found at {PROJECT_ROOT}. If using Colab, edit DRIVE_PROJECT_DIR "
        "in this cell to match the folder in My Drive."
    )

os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT / "src"))
print("Project root:", PROJECT_ROOT)
print("Persistent outputs:", PERSISTENT_ROOT)
"""
    ),
    code(
        r"""
# Experiment controls. The defaults run the full, reportable study.
DATA_ROOT = Path(os.environ.get("OZFISH_ROOT", PROJECT_ROOT / "data"))
CROPS_DIR_OVERRIDE = None  # e.g. Path("/content/drive/MyDrive/OzFish/crops")
DRIVE_CROPS_ZIP = Path("/content/drive/MyDrive/OzFish_full_crops.zip")

# Recommended for tens of thousands of crops: upload one ZIP, then extract it to
# Colab's local SSD. discover_crop_directory() handles a wrapper folder in the ZIP.
if IN_COLAB and DRIVE_CROPS_ZIP.is_file():
    extracted_crops = Path("/content/ozfish_full_data")
    crops_marker = extracted_crops / ".extracted"
    if not crops_marker.is_file():
        extracted_crops.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {DRIVE_CROPS_ZIP.name} to Colab local SSD...")
        with zipfile.ZipFile(DRIVE_CROPS_ZIP) as archive:
            archive.extractall(extracted_crops)
        crops_marker.touch()
    CROPS_DIR_OVERRIDE = extracted_crops

RUN_HASH_AUDIT = True
COPY_SELECTED_CROPS_TO_COLAB = True  # avoids starving the GPU with Drive reads
RUN_TRAINING = True
RUN_TEST_EVALUATION = True  # runs only after validation ranking is locked below
FAST_DEV_RUN = False        # True = one seed/two epochs; never use for reported results

MANIFESTS_DIR = PERSISTENT_ROOT / "data" / "manifests"
RUNS_DIR = PERSISTENT_ROOT / "results" / ("runs_fast_dev" if FAST_DEV_RUN else "runs")
FIGURES_DIR = PERSISTENT_ROOT / "figures" / "generated"
for directory in (MANIFESTS_DIR, RUNS_DIR, FIGURES_DIR):
    directory.mkdir(parents=True, exist_ok=True)

print("Data root:", DATA_ROOT)
"""
    ),
    markdown("## 1. Environment and reproducibility snapshot"),
    code(
        r"""
import json, platform, shutil, time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch, torchvision
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import confusion_matrix
from tqdm.auto import tqdm

from ozfish.data import (
    OzFishDataset, attach_image_paths, build_transform, load_metadata,
    make_loader, manifest_columns, select_species,
)
from ozfish.experiments import evaluate_test_run, run_experiment
from ozfish.metrics import baseline_predictions, metrics_from_predictions
from ozfish.models import SimpleCNN, build_resnet18, parameter_counts
from ozfish.reproducibility import choose_device, environment_snapshot
from ozfish.splitting import (
    assert_split_integrity, build_hash_cache, cross_split_hash_collisions,
    search_grouped_split,
)

sns.set_theme(style="whitegrid", context="notebook")
DEVICE = choose_device()
if IN_COLAB and DEVICE.type != "cuda":
    print("No Colab GPU is enabled. Cached-result analysis can run on CPU; "
          "missing training runs will be blocked below.")

data_config = json.loads((PROJECT_ROOT / "configs" / "data.json").read_text())
experiment_config = json.loads((PROJECT_ROOT / "configs" / "experiments.json").read_text())
config = {**data_config, **experiment_config}
if FAST_DEV_RUN:
    config.update({"seeds": [519], "max_epochs": 2, "resnet_head_epochs": 1,
                   "resnet_finetune_epochs": 1, "patience": 1})

snapshot = environment_snapshot(PROJECT_ROOT)
display(pd.Series(snapshot, name="value").to_frame())
"""
    ),
    markdown(
        r"""
## 2. Dataset audit and predeclared class rule

OzFish contains consecutive video-frame crops, so raw image count overstates the amount of independent evidence. We therefore count both crops and deployments. Ambiguous labels (`sp`, `spp`, numbered placeholders, blank/unknown) are excluded. The fixed rule is **≥1,000 crops and ≥20 deployments**, not performance on a classifier.
"""
    ),
    code(
        r"""
metadata_path = DATA_ROOT / "crop_metadata.csv"
metadata = load_metadata(metadata_path)
selected, selected_stats = select_species(
    metadata,
    min_images=int(data_config["min_images_per_class"]),
    min_deployments=int(data_config["min_deployments_per_class"]),
)

assert len(metadata) == 80_823, f"Unexpected metadata row count: {len(metadata):,}"
assert len(selected_stats) == int(data_config["expected_selected_classes"])
assert len(selected) == int(data_config["expected_selected_rows"])

print(f"Full metadata: {len(metadata):,} crops, {metadata.label.nunique():,} genus-species labels, "
      f"{metadata.deployment.nunique():,} deployments")
print(f"Selected: {len(selected):,} crops in {len(selected_stats)} classes")
display(selected_stats[["family", "images", "deployments"]].sort_values("images", ascending=False))

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
all_counts = metadata.groupby("label").size().sort_values(ascending=False)
axes[0].hist(all_counts, bins=50, log=True)
axes[0].axvline(data_config["min_images_per_class"], color="crimson", linestyle="--")
axes[0].set(title="All label frequencies (log y)", xlabel="crops per label", ylabel="number of labels")
selected_stats.sort_values("images")["images"].plot.barh(ax=axes[1], color="steelblue")
axes[1].set(title="Selected classes remain imbalanced", xlabel="crop count")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "class_distribution.png", dpi=180, bbox_inches="tight")
plt.show()
"""
    ),
    markdown(
        r"""
### Why not all species?

The median label has only 33 crops, and one quarter have nine or fewer. Such labels cannot support a deployment-disjoint train/validation/test evaluation. The inclusion rule is a data-sufficiency criterion fixed before training; it does not remove species because they are difficult to learn. The resulting largest-to-smallest ratio is still about 5.6:1, so imbalance remains an experimental question.
"""
    ),
    code(
        r"""
# Locate every selected crop. This is the deliberate full-data gate.
selected, DRIVE_CROPS_DIR = attach_image_paths(selected, DATA_ROOT, CROPS_DIR_OVERRIDE)
found = int(selected.image_exists.sum())
print(f"Located {found:,}/{len(selected):,} selected crops under {DRIVE_CROPS_DIR}")
if found != len(selected):
    examples = selected.loc[~selected.image_exists, "file_name"].head(5).tolist()
    raise FileNotFoundError(
        "The full OzFish crops are not available. The repository contains only a 91-image "
        "validation sample. Extract/copy the complete crop archive into data/crops "
        "or set CROPS_DIR_OVERRIDE, then Run all again. Missing examples: " + repr(examples)
    )

ACTIVE_CROPS_DIR = DRIVE_CROPS_DIR
if IN_COLAB and COPY_SELECTED_CROPS_TO_COLAB:
    local_crops = Path("/content/ozfish_selected_crops")
    local_crops.mkdir(parents=True, exist_ok=True)
    missing_local = [name for name in selected.file_name if not (local_crops / name).is_file()]
    if missing_local:
        print(f"Copying {len(missing_local):,} selected crops to Colab local SSD once...")
        for name in tqdm(missing_local):
            shutil.copy2(DRIVE_CROPS_DIR / name, local_crops / name)
    ACTIVE_CROPS_DIR = local_crops
print("Training crop directory:", ACTIVE_CROPS_DIR)
"""
    ),
    markdown("### Image integrity, dimensions, and crop quality"),
    code(
        r"""
rng = np.random.default_rng(int(data_config["seed"]))
audit_rows = selected.sample(min(1000, len(selected)), random_state=int(data_config["seed"]))
audit = []
corrupt = []
for row in tqdm(audit_rows.itertuples(index=False), total=len(audit_rows)):
    try:
        with Image.open(ACTIVE_CROPS_DIR / row.file_name) as image:
            image.load()
            audit.append((image.width, image.height, image.mode, row.label))
    except Exception as error:
        corrupt.append((row.file_name, repr(error)))
audit_df = pd.DataFrame(audit, columns=["width", "height", "mode", "label"])
assert not corrupt, f"Corrupt sampled images: {corrupt[:5]}"
display(audit_df[["width", "height"]].describe().round(1))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].scatter(audit_df.width, audit_df.height, s=8, alpha=.35)
axes[0].set(xlabel="width", ylabel="height", title="Sampled crop dimensions")
axes[1].hist(audit_df.width / audit_df.height, bins=40)
axes[1].set(xlabel="width / height", title="Aspect-ratio distribution")
plt.tight_layout(); plt.show()
"""
    ),
    markdown(
        r"""
## 3. Leakage-safe 70/15/15 split

For a name such as `A000001_L.avi.5107...png`, the group is `A000001`. This merges left/right stereo cameras and all temporally adjacent frames. Candidate group assignments are scored only from metadata for total-size and per-class proportion error. Image content and model results never influence the split.
"""
    ),
    code(
        r"""
required_manifests = [MANIFESTS_DIR / f"{split}.csv" for split in ("train", "val", "test")]
if all(path.is_file() for path in required_manifests):
    combined = pd.concat([pd.read_csv(path) for path in required_manifests], ignore_index=True)
    split_details = {"source": "cached manifests"}
else:
    combined, split_details = search_grouped_split(
        selected,
        seed=int(data_config["seed"]),
        ratios=tuple(data_config["split_ratios"]),
        trials=int(data_config["split_search_trials"]),
    )
    selected_stats.reset_index().to_csv(MANIFESTS_DIR / "classes.csv", index=False)
    for split in ("train", "val", "test"):
        combined.loc[combined.split == split, manifest_columns()].to_csv(
            MANIFESTS_DIR / f"{split}.csv", index=False
        )

integrity = assert_split_integrity(combined)
display(pd.Series({**split_details, **integrity}, name="value").to_frame())
split_counts = pd.crosstab(combined.label, combined.split)[["train", "val", "test"]]
display(split_counts.assign(total=split_counts.sum(axis=1)))
"""
    ),
    code(
        r"""
# Exact byte hashes must never cross splits. dHash collisions are review candidates,
# not automatic duplicates, because visually similar fish of one species may collide.
if RUN_HASH_AUDIT:
    hashes = build_hash_cache(combined, ACTIVE_CROPS_DIR, MANIFESTS_DIR / "image_hashes.csv")
    exact_collisions = cross_split_hash_collisions(combined, hashes, "sha256")
    dhash_matches = cross_split_hash_collisions(combined, hashes, "dhash")
    exact_collisions.to_csv(MANIFESTS_DIR / "cross_split_exact_duplicates.csv", index=False)
    dhash_matches.to_csv(MANIFESTS_DIR / "cross_split_dhash_matches.csv", index=False)
    print("Cross-split exact duplicate rows:", len(exact_collisions))
    print("Cross-split dHash rows requiring visual review:", len(dhash_matches))
    assert exact_collisions.empty, "Exact images leak across splits; inspect the saved CSV."
"""
    ),
    markdown("## 4. Label-preserving preprocessing and augmentation"),
    code(
        r"""
train_transform = build_transform(224, augment=True)
eval_transform = build_transform(224, augment=False)
gray_transform = build_transform(224, augment=True, grayscale=True)

example_rows = selected.groupby("label", group_keys=False).sample(1, random_state=519).head(6)
fig, axes = plt.subplots(len(example_rows), 4, figsize=(10, 2.2 * len(example_rows)))
for row_index, row in enumerate(example_rows.itertuples(index=False)):
    with Image.open(ACTIVE_CROPS_DIR / row.file_name) as source:
        source = source.convert("RGB")
        images = [source, train_transform(source), train_transform(source), gray_transform(source)]
    for column, image in enumerate(images):
        axes[row_index, column].imshow(image if column == 0 else image.permute(1, 2, 0).clip(-2, 2) / 4 + .5)
        axes[row_index, column].axis("off")
    axes[row_index, 0].set_ylabel(row.label, rotation=0, ha="right", va="center", fontsize=8)
for axis, title in zip(axes[0], ["original", "safe aug 1", "safe aug 2", "grayscale ablation"]):
    axis.set_title(title)
plt.tight_layout(); plt.show()
"""
    ),
    markdown(
        r"""
Horizontal flips and small rotations/translations/scales preserve species while modeling pose and crop variation. Aspect-ratio padding avoids distorting body shape. We exclude vertical flips, aggressive cropping, hue shifts, and saturation shifts. Grayscale is evaluated as a controlled representation ablation: it tests whether shape/texture alone are sufficient rather than assuming color is unimportant.
"""
    ),
    markdown("## 5. DataLoader throughput and GPU-feeding check"),
    code(
        r"""
train_rows = pd.read_csv(MANIFESTS_DIR / "train.csv")
val_rows = pd.read_csv(MANIFESTS_DIR / "val.csv")
test_rows = pd.read_csv(MANIFESTS_DIR / "test.csv")

worker_candidates = [0, 2, 4] if IN_COLAB else [0]
benchmarks = []
for workers in worker_candidates:
    loader = make_loader(train_rows, ACTIVE_CROPS_DIR, train_transform,
                         batch_size=int(config["batch_size"]), num_workers=workers,
                         seed=519, training=True)
    start = time.perf_counter(); images_seen = 0
    for batch_index, (images, labels) in enumerate(loader):
        images_seen += len(labels)
        if batch_index >= 19:
            break
    elapsed = time.perf_counter() - start
    benchmarks.append({"num_workers": workers, "images_per_second": images_seen / elapsed})
loader_benchmark = pd.DataFrame(benchmarks)
display(loader_benchmark)
BEST_NUM_WORKERS = int(loader_benchmark.loc[loader_benchmark.images_per_second.idxmax(), "num_workers"])
config["num_workers"] = BEST_NUM_WORKERS
print("Selected num_workers:", BEST_NUM_WORKERS)
"""
    ),
    markdown("## 6. Baselines and evaluation metrics"),
    code(
        r"""
class_names = (train_rows[["label_idx", "label"]].drop_duplicates()
               .sort_values("label_idx").label.tolist())
num_classes = len(class_names)
y_train = train_rows.label_idx.to_numpy()
y_val = val_rows.label_idx.to_numpy()

baseline_rows = []
for baseline in ("majority", "random"):
    seeds = config["seeds"] if baseline == "random" else [519]
    for seed in seeds:
        y_pred, top3 = baseline_predictions(y_val, num_classes, baseline, y_train, seed)
        baseline_rows.append({"experiment": baseline, "seed": seed,
                              **metrics_from_predictions(y_val, y_pred, top3)})
validation_baselines = pd.DataFrame(baseline_rows)
display(validation_baselines.round(4))
"""
    ),
    markdown(
        r"""
Macro F1 is the primary selection metric because every species matters equally. We additionally report top-1 accuracy, top-3 accuracy, balanced accuracy, and macro precision/recall. A gap between ordinary accuracy and macro/balanced metrics is evidence that frequent classes dominate the aggregate result.
"""
    ),
    markdown("## 7. Models and controlled experiment matrix"),
    code(
        r"""
model_specs = pd.DataFrame([
    {"model": "Custom CNN (scratch)", **parameter_counts(SimpleCNN(num_classes))},
    {"model": "ResNet-18", **parameter_counts(build_resnet18(num_classes, pretrained=False))},
])
display(model_specs)

experiment_matrix = pd.DataFrame([
    ("custom_cnn_unweighted", "scratch", "ordinary CE", "safe geometry", "RGB", "3 seeds"),
    ("resnet18_unweighted", "ImageNet", "ordinary CE", "safe geometry", "RGB", "3 seeds"),
    ("resnet18_weighted_ce", "ImageNet", "class-weighted CE", "safe geometry", "RGB", "3 seeds"),
    ("resnet18_weighted_sampler", "ImageNet", "weighted sampler", "safe geometry", "RGB", "3 seeds"),
    ("resnet18_no_augmentation", "ImageNet", "ordinary CE", "none", "RGB", "1-seed ablation"),
    ("resnet18_grayscale", "ImageNet", "ordinary CE", "safe geometry", "grayscale", "1-seed ablation"),
], columns=["experiment", "initialization", "imbalance treatment", "augmentation", "representation", "repeats"])
display(experiment_matrix)
"""
    ),
    markdown(
        r"""
The weighted-loss and weighted-sampler runs are kept separate so we can attribute changes to one intervention and avoid double-correcting minority classes. ResNet-18 first trains its new head with the backbone frozen, then fine-tunes the final residual block at a lower learning rate. AMP is enabled on CUDA and the best validation-macro-F1 epoch is restored.
"""
    ),
    code(
        r"""
# Completed runs are cached on Drive and skipped after a Colab disconnect.
main_experiments = list(experiment_config["experiments"])
ablations = list(experiment_config["single_seed_ablations"])
scheduled_runs = [(name, seed) for name in main_experiments for seed in config["seeds"]]
scheduled_runs += [(name, config["seeds"][0]) for name in ablations]

# Import the two TALC ablations when their portable archive is available. In
# Colab, upload this archive to the root of My Drive; locally it may remain in
# the repository's archives directory. Existing cached runs are never replaced.
talc_run_names = {
    f"{name}_seed{int(config['seeds'][0]):04d}" for name in ablations
}
talc_archive_candidates = [
    PROJECT_ROOT / "archives" / "ozfish_talc_remaining_runs.tar.gz",
    PROJECT_ROOT / "ozfish_talc_remaining_runs.tar.gz",
]
if IN_COLAB:
    talc_archive_candidates.insert(
        0, Path("/content/drive/MyDrive/ozfish_talc_remaining_runs.tar.gz")
    )
talc_archive = next((path for path in talc_archive_candidates if path.is_file()), None)
missing_talc_runs = {name for name in talc_run_names if not (RUNS_DIR / name / "val_summary.json").is_file()}
if talc_archive is not None and missing_talc_runs:
    import tarfile
    from pathlib import PurePosixPath

    with tarfile.open(talc_archive, "r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            parts = PurePosixPath(member.name).parts
            if not parts or parts[0] not in talc_run_names or member.issym() or member.islnk():
                raise RuntimeError(f"Unsafe or unexpected TALC archive member: {member.name}")
        missing_members = [
            member for member in members
            if PurePosixPath(member.name).parts[0] in missing_talc_runs
        ]
        extract_options = {"filter": "data"} if sys.version_info >= (3, 12) else {}
        archive.extractall(RUNS_DIR, members=missing_members, **extract_options)
    print(f"Imported TALC run artifacts from {talc_archive}")

missing_scheduled_runs = [
    f"{name}_seed{int(seed):04d}" for name, seed in scheduled_runs
    if not (RUNS_DIR / f"{name}_seed{int(seed):04d}" / "val_summary.json").is_file()
]
if RUN_TRAINING and DEVICE.type != "cuda" and missing_scheduled_runs:
    raise RuntimeError(
        "A GPU is required because cached training artifacts are missing for: "
        + ", ".join(missing_scheduled_runs)
    )

if RUN_TRAINING:
    for name, seed in scheduled_runs:
        print(f"\n===== {name} | seed {seed} =====")
        # num_workers changes throughput only. Match an existing run's recorded
        # value so older extracted project code can reuse the cache as well.
        run_config = dict(config)
        cached_config_path = RUNS_DIR / f"{name}_seed{int(seed):04d}" / "config.json"
        if cached_config_path.is_file():
            cached_config = json.loads(cached_config_path.read_text(encoding="utf-8"))
            run_config["num_workers"] = cached_config.get(
                "num_workers", run_config.get("num_workers", 2)
            )
        summary = run_experiment(
            name, int(seed), MANIFESTS_DIR, ACTIVE_CROPS_DIR, RUNS_DIR,
            PROJECT_ROOT, run_config, force=False,
        )
        print({key: round(value, 4) if isinstance(value, float) else value
               for key, value in summary.items()})
else:
    print("RUN_TRAINING=False: using any already-cached run artifacts.")
"""
    ),
    markdown("## 8. Validation results, training curves, and imbalance diagnosis"),
    code(
        r"""
validation_records = []
for name, seed in scheduled_runs:
    path = RUNS_DIR / f"{name}_seed{int(seed):04d}" / "val_summary.json"
    if path.is_file():
        validation_records.append({"experiment": name, "seed": seed,
                                   **json.loads(path.read_text())})
validation_results = pd.DataFrame(validation_records)
if validation_results.empty:
    raise RuntimeError("No completed validation runs. Set RUN_TRAINING=True and run this section.")

metric_columns = ["top1_accuracy", "top3_accuracy", "balanced_accuracy",
                  "macro_precision", "macro_recall", "macro_f1"]
main_validation = validation_results[validation_results.experiment.isin(main_experiments)]
validation_table = main_validation.groupby("experiment")[metric_columns].agg(["mean", "std"])
display(validation_table.round(4))

# The two resource-intensive ablations were predeclared as single-seed,
# controlled comparisons. Compare them only with the matching seed-519 RGB
# ResNet-18; do not imply multi-seed uncertainty estimates for these rows.
ablation_metrics = ["top1_accuracy", "top3_accuracy", "balanced_accuracy", "macro_f1"]
ablation_comparison = (
    validation_results[
        (validation_results.seed == int(config["seeds"][0]))
        & validation_results.experiment.isin(["resnet18_unweighted", *ablations])
    ][["experiment", *ablation_metrics]]
    .set_index("experiment")
    .loc[["resnet18_unweighted", *ablations]]
)
ablation_deltas = ablation_comparison.subtract(
    ablation_comparison.loc["resnet18_unweighted"], axis="columns"
)
print("Controlled seed-519 ablations (validation metrics):")
display(ablation_comparison.round(4))
print("Absolute change from augmented RGB ResNet-18 at the same seed:")
display(ablation_deltas.round(4))
validation_results.to_csv(PERSISTENT_ROOT / "results" / "validation_results.csv", index=False)
"""
    ),
    code(
        r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for name in main_experiments[:2]:
    history_path = RUNS_DIR / f"{name}_seed{int(config['seeds'][0]):04d}" / "history.csv"
    if history_path.is_file():
        history = pd.read_csv(history_path)
        axes[0].plot(history.global_epoch, history.train_loss, marker="o", label=name)
        axes[1].plot(history.global_epoch, history.val_macro_f1, marker="o", label=name)
axes[0].set(title="Training loss", xlabel="epoch", ylabel="loss")
axes[1].set(title="Validation macro F1", xlabel="epoch", ylabel="macro F1")
for axis in axes: axis.legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIGURES_DIR / "training_curves.png", dpi=180); plt.show()
"""
    ),
    code(
        r"""
# Does class support predict recall before imbalance correction?
support = train_rows.label.value_counts().rename("train_support")
fig, ax = plt.subplots(figsize=(8, 5))
correlations = []
for name, marker in [("custom_cnn_unweighted", "o"), ("resnet18_unweighted", "s")]:
    path = RUNS_DIR / f"{name}_seed{int(config['seeds'][0]):04d}" / "val_per_class.csv"
    per_class = pd.read_csv(path).set_index("label").join(support)
    rho, p_value = spearmanr(per_class.train_support, per_class.recall)
    correlations.append({"experiment": name, "spearman_rho": rho, "p_value": p_value})
    ax.scatter(per_class.train_support, per_class.recall, marker=marker, alpha=.75,
               label=f"{name} (rho={rho:.2f})")
ax.set(xscale="log", xlabel="training support (log)", ylabel="validation recall",
       title="Support vs recall before imbalance correction")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()
display(pd.DataFrame(correlations).round(4))
"""
    ),
    markdown("## 9. Lock the validation-selected configuration, then evaluate test"),
    code(
        r"""
# This decision uses validation means only. No test artifact is read above this cell.
validation_means = main_validation.groupby("experiment")["macro_f1"].mean().sort_values(ascending=False)
LOCKED_FINAL_EXPERIMENT = validation_means.index[0]
print("Validation ranking:")
display(validation_means.to_frame("mean_validation_macro_f1"))
print("LOCKED FINAL EXPERIMENT:", LOCKED_FINAL_EXPERIMENT)

test_records = []
if RUN_TEST_EVALUATION:
    # All predeclared principal models are reported fairly after selection is locked.
    for name in main_experiments:
        for seed in config["seeds"]:
            run_dir = RUNS_DIR / f"{name}_seed{int(seed):04d}"
            metrics = evaluate_test_run(run_dir, MANIFESTS_DIR, ACTIVE_CROPS_DIR)
            test_records.append({"experiment": name, "seed": seed, **metrics})

    # Trivial test baselines are evaluated at the same final stage.
    y_test = test_rows.label_idx.to_numpy()
    for baseline in ("majority", "random"):
        baseline_seeds = config["seeds"] if baseline == "random" else [519]
        for seed in baseline_seeds:
            pred, top3 = baseline_predictions(y_test, num_classes, baseline, y_train, int(seed))
            test_records.append({"experiment": baseline, "seed": seed,
                                 **metrics_from_predictions(y_test, pred, top3)})
else:
    for path in RUNS_DIR.glob("*_seed*/test_summary.json"):
        run_dir = path.parent
        checkpoint = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
        test_records.append({"experiment": checkpoint["experiment"], "seed": checkpoint["seed"],
                             **json.loads(path.read_text())})

test_results = pd.DataFrame(test_records)
if not test_results.empty:
    test_results.to_csv(PERSISTENT_ROOT / "results" / "test_results.csv", index=False)
    test_table = test_results.groupby("experiment")[metric_columns].agg(["mean", "std"])
    display(test_table.round(4))
"""
    ),
    markdown("## 10. Confusion matrix and qualitative failure analysis"),
    code(
        r"""
final_seed = int(config["seeds"][0])
final_run_dir = RUNS_DIR / f"{LOCKED_FINAL_EXPERIMENT}_seed{final_seed:04d}"
final_predictions = pd.read_csv(final_run_dir / "test_predictions.csv")
matrix = confusion_matrix(final_predictions.y_true, final_predictions.y_pred,
                          labels=np.arange(num_classes), normalize="true")
plt.figure(figsize=(12, 10))
sns.heatmap(matrix, xticklabels=class_names, yticklabels=class_names,
            cmap="Blues", vmin=0, vmax=1)
plt.xlabel("predicted"); plt.ylabel("true"); plt.title("Final model normalized test confusion matrix")
plt.tight_layout(); plt.savefig(FIGURES_DIR / "final_confusion_matrix.png", dpi=180); plt.show()
"""
    ),
    code(
        r"""
mistakes = final_predictions[~final_predictions.correct].nlargest(8, "confidence")
uncertain = final_predictions.iloc[(final_predictions.confidence - .5).abs().argsort()[:4]]
examples = pd.concat([mistakes, uncertain]).drop_duplicates("file_name").head(12)
fig, axes = plt.subplots(3, 4, figsize=(13, 10))
for axis, (_, row) in zip(axes.flat, examples.iterrows()):
    with Image.open(ACTIVE_CROPS_DIR / row.file_name) as image:
        axis.imshow(image.convert("RGB"))
    axis.set_title(f"true: {row.label}\npred: {row.predicted_label}\np={row.confidence:.2f}", fontsize=8)
    axis.axis("off")
for axis in axes.flat[len(examples):]: axis.axis("off")
plt.suptitle("High-confidence errors and uncertain cases", y=1.01)
plt.tight_layout(); plt.savefig(FIGURES_DIR / "failure_cases.png", dpi=180); plt.show()
"""
    ),
    markdown(
        r"""
## 11. Interpretation, limitations, and recommendation

After execution, use the tables and examples above to answer these questions with the actual numbers:

1. Did ResNet-18 improve data efficiency or convergence relative to the scratch CNN?
2. Was the gap between top-1 accuracy and macro/balanced metrics large enough to demonstrate an imbalance problem?
3. Did weighted CE or weighted sampling improve minority recall/macro F1, and what happened to overall accuracy?
4. Did grayscale preserve useful shape/texture information, or did removing color hurt species discrimination?
5. Which visually similar species dominate the confusion matrix, and are errors connected to blur, occlusion, small crops, pose, or color?

Limitations that remain regardless of accuracy include taxonomy/annotation noise, strong correlation within deployments, exclusion of genuinely rare species, geographic and camera-domain bias, crop-quality variation, and the fact that pre-cropped classification does not solve fish detection in raw video. A deployment-disjoint external-site test and a hierarchical family/genus/species model are strong next steps.
"""
    ),
    markdown(
        r"""
## 12. Response to proposal feedback

| Feedback | Implemented response and evidence |
|---|---|
| Dataset is heavily imbalanced | Majority/random baselines; unweighted E1/E2 first; accuracy vs balanced/macro metrics; support–recall correlation; then weighted CE and weighted sampling. |
| Video frames are redundant | Deployment-level grouping keeps all frames and both stereo cameras in one split; exact hash overlap is asserted to be zero. |
| Augmentation must preserve labels | Safe geometry only in the core pipeline; no hue/saturation changes; transformed-image grid; RGB/grayscale controlled ablation. |
| Report means ± std | Four principal experiments use three fixed training seeds; validation and test tables show mean and sample std. |
| Add balanced accuracy and top-k | Balanced accuracy and top-3 appear beside top-1 and macro P/R/F1. |
| Add a random baseline | Seeded uniform-random and majority-class baselines are evaluated with the same metrics. |
| Avoid leakage | Deployment, file, exact-hash, class-coverage assertions and saved manifests provide auditable evidence. |
| Justify not using every species | Metadata-only rule (formal name, ≥1,000 crops, ≥20 deployments) is fixed before training; the long-tail distribution is shown. |
| Avoid starving the GPU | Worker benchmark, optional local-SSD copy, pinned memory, prefetching, persistent workers, non-blocking transfers. |
| Use mixed precision | CUDA runs use `torch.amp.autocast` and `GradScaler`; run artifacts record hardware/software. |
"""
    ),
    markdown(
        r"""
## 13. Reproducibility and attribution

Every run directory contains its configuration, environment, training history, validation/test predictions, per-class metrics, summary, and checkpoint. Tables are created from those artifacts rather than manually copied values. The repository README gives local and Colab instructions, and `THIRD_PARTY_AND_AI_USE.md` records OzFish, torchvision/ImageNet, course-template, software, and AI assistance. Update the team contribution statement and AI declaration before submission.
"""
    ),
]

for index, cell in enumerate(cells):
    cell["id"] = f"cell-{index:03d}"


notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print(f"Wrote {OUTPUT} with {len(cells)} cells")
