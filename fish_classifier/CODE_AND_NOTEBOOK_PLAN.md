# ENSF 519 Final Project: Code and Findings Notebook Plan

## 1. Goal and non-negotiable requirements

The project will compare a CNN trained from scratch with an ImageNet-pretrained ResNet-18 for species classification from pre-cropped OzFish images. The investigation, not only the best accuracy, is the deliverable.

The implementation must demonstrate all of the following:

- a defensible species-inclusion rule fixed before model results are inspected;
- a train/validation/test split with no source-video leakage;
- uncorrected models first, so the effect of class imbalance can be measured;
- at least one imbalance treatment evaluated against the same uncorrected model;
- augmentations justified as label-preserving for fish species;
- majority-class and uniform-random baselines;
- top-1, top-3, balanced accuracy, macro precision, macro recall, and macro F1;
- repeated training with different seeds and mean +/- standard deviation;
- parameters, training time, learning curves, confusion matrices, and failure cases;
- a locked test set used only after model and hyperparameter selection is complete;
- reproducible setup, commands, manifests, configurations, checkpoints, and attribution.

## 2. Current data status and immediate blocker

The metadata is present under `fish_classifier/data/` and describes 80,823 crop rows, 497 species epithets, 215 genera, 75 families, and approximately 1,561 source deployments. The separate `dataset_validation/ozfish_data/` directory contains only 91 PNG crops. This is enough to validate file parsing, but not enough to train or report findings.

Before model development, download or extract the complete set of crops and verify:

1. the number of metadata rows matched to images;
2. duplicate file names and exact duplicate image hashes;
3. corrupt or unreadable images;
4. RGB modes, width, height, aspect ratio, and very small crops;
5. whether all selected classes have adequate coverage across source deployments.

Training must not begin until the complete-data audit passes. The final repository should include a documented download script or source URL rather than the dataset itself if it exceeds 200 MB.

## 3. Species selection: a rule fixed before training

Do not choose species based on model accuracy. Use the following metadata-only rule:

- keep only formally identified genus-species labels;
- exclude ambiguous labels such as `sp`, `sp10`, `spp`, `unknown`, blank, or missing;
- require at least 1,000 crop images;
- require at least 20 distinct deployments after merging the left and right stereo cameras.

On the supplied metadata, this rule produces 15 classes and 30,061 crop rows:

| Species | Crops | Deployments |
|---|---:|---:|
| *Lethrinus punctulatus* | 6,095 | 375 |
| *Pterocaesio digramma* | 3,172 | 53 |
| *Lethrinus atkinsoni* | 2,635 | 199 |
| *Lutjanus sebae* | 2,338 | 322 |
| *Thalassoma lutescens* | 2,007 | 185 |
| *Lethrinus rubrioperculatus* | 1,782 | 129 |
| *Thalassoma lunare* | 1,725 | 156 |
| *Pomacentrus coelestis* | 1,693 | 73 |
| *Lutjanus vitta* | 1,435 | 171 |
| *Melichthys niger* | 1,338 | 30 |
| *Cirrhilabrus temminckii* | 1,256 | 62 |
| *Carangoides gymnostethus* | 1,202 | 93 |
| *Carangoides fulvoguttatus* | 1,153 | 196 |
| *Siganus fuscescens* | 1,142 | 72 |
| *Acanthurus triostegus* | 1,088 | 78 |

This is preferable to simply taking the 15 most frequent labels: the rule is reproducible, excludes ambiguous taxonomy, requires independent recording coverage, and is unrelated to how well a model learns a class. The selected data still has about a 5.6:1 largest-to-smallest class ratio, so imbalance remains meaningful.

The report should also show why all labels are not modeled. The full dataset has a median of only 33 crops per species; 25% of species have nine or fewer crops. Many labels therefore cannot support leakage-safe train/validation/test evaluation at species level. This is a data-sufficiency decision, not post-hoc removal of difficult classes.

## 4. Leakage-safe split design

### Group definition

Parse each filename such as:

```text
A000001_L.avi.5107.806.371.922.448.png
```

into:

- deployment: `A000001`;
- camera: `L` or `R`;
- frame index: `5107`;
- crop coordinates: the remaining numeric fields.

Use the deployment as the group, not the individual frame and not `A000001_L.avi`. Left/right cameras from the same deployment may capture the same fish event and must remain in one partition.

### Allocation

Create one fixed 70/15/15 train/validation/test manifest. Search a deterministic set of candidate group assignments and choose the assignment minimizing:

- deviation from the requested total split proportions;
- per-class proportion deviation;
- missing classes in any split.

Do not use the test data to select the assignment based on image content or model results. Save the chosen manifest and its generation seed.

### Assertions and evidence

The split-generation script must fail if any of these checks fail:

- a deployment occurs in more than one split;
- a file occurs in more than one split;
- an exact image hash occurs in more than one split;
- any selected class is missing from a split;
- image paths in the manifest do not exist.

Also run perceptual-hash checks across partitions to identify suspicious near-duplicates. A flagged pair should be investigated and grouped or documented before training.

The notebook must display split sizes, per-class counts, number of deployments per class and split, and the explicit zero-overlap assertions.

## 5. Repository design

Keep the findings in one executed notebook, but put reusable logic in modules so results are testable and reproducible.

```text
ENSF519_FinalProject/fish_classifier/
|-- README.md
|-- pyproject.toml
|-- uv.lock
|-- configs/
|   |-- data.json
|   `-- experiments.json
|-- notebooks/
|   `-- final_project_findings.ipynb
|-- scripts/
|   |-- build_notebook.py
|   |-- download_ozfish_project_crops.py
|   |-- extract_crops.py
|   |-- integration_smoke.py
|   |-- make_colab_bundle.py
|   |-- preflight.py
|   |-- prepare_data.py
|   |-- train.py
|   |-- evaluate.py
|   `-- run_talc_remaining.sbatch
|-- src/ozfish/
|   |-- __init__.py
|   |-- data.py
|   |-- splitting.py
|   |-- experiments.py
|   |-- models.py
|   |-- training.py
|   |-- metrics.py
|   `-- reproducibility.py
|-- tests/
|   `-- test_pipeline.py
|-- data/
|   |-- crop_metadata.csv
|   |-- frame_metadata.csv
|   `-- manifests/
|       |-- train.csv
|       |-- val.csv
|       `-- test.csv
|-- results/
|   `-- runs/
|-- figures/generated/
|-- checkpoints/
`-- THIRD_PARTY_AND_AI_USE.md
```

Do not hard-code a user-specific path. Resolve the data directory from a command-line argument or `OZFISH_ROOT`, with a repository-relative default.

## 6. What to reuse from Assignment 4

The Assignment 4 project is a useful structural reference for:

- a `Dataset` that reads a CSV manifest;
- `DataLoader` construction;
- device-independent training and evaluation loops;
- a `uv`/`pyproject.toml` environment;
- saved outputs and notebook-driven analysis.

Do not make the final project import code through an absolute path into `Downloads/ENSF519_assignment4`. Copy and substantially adapt only the generic patterns needed, then acknowledge the ENSF 519 Assignment 4 course template. The final pipeline needs capabilities absent from the assignment code: grouped manifests, AMP, early stopping, rich metrics, imbalance methods, multi-seed runs, structured run records, and leakage tests.

## 7. Data pipeline and performance plan

### Deterministic evaluation transforms

- convert to RGB;
- resize while preserving aspect ratio and pad to a square, or document why direct resize is selected;
- resize to 224 x 224;
- convert to tensor;
- normalize with ImageNet statistics for ResNet-18.

Use the same image geometry for both models unless a controlled ablation says otherwise.

### Training augmentation policy

Core label-preserving candidates:

- horizontal flip;
- small rotation, for example +/- 10 degrees;
- small translation and scale changes that do not crop away the fish;
- optional mild brightness/contrast adjustment as a separate ablation.

Avoid vertical flips, large crops, hue shifts, and saturation shifts. Species may depend on color patterns, so hue/saturation changes are not safely label-preserving. Before training, show an augmentation grid for several classes and manually inspect it.

Treat grayscale as an input-representation ablation, not as an unquestioned improvement. Repeat the grayscale channel three times for ResNet compatibility and compare it with RGB using the same split and model setup. This directly tests whether shape and texture alone are competitive without claiming that color is irrelevant.

### Loader benchmark

Benchmark a short fixed number of batches with `num_workers` in `{0, 2, 4, 8}` where supported. Select the fastest stable setting on the actual training machine and record it. Use:

- `pin_memory=True` on CUDA;
- `persistent_workers=True` only when `num_workers > 0`;
- `prefetch_factor` of 1 or 2 only when `num_workers > 0`;
- non-blocking device transfer on CUDA;
- a batch size chosen by a short memory/throughput test.

### Mixed precision and reproducibility

Use `torch.amp.autocast("cuda")` and `torch.amp.GradScaler("cuda")` on CUDA. Disable AMP on CPU/MPS unless explicitly verified. Record Python, PyTorch, torchvision, CUDA, GPU, configuration, manifest hash, git commit, start/end time, and seed for every run.

Provide a `seed_everything(seed)` helper covering Python, NumPy, PyTorch, CUDA, worker seeds, and the DataLoader generator. Prefer deterministic settings for final reported runs and disclose any nondeterministic operation.

## 8. Models and training protocol

### Model A: custom CNN trained from scratch

Specify every block in the notebook and module. A reasonable starting point is four convolutional blocks with convolution, batch normalization, ReLU, and pooling, followed by adaptive average pooling, dropout, and a linear classifier. Keep capacity sufficient but substantially below ResNet-18, and report trainable parameters.

### Model B: pretrained ResNet-18

Replace the classification head with 15 outputs. Use a reproducible two-stage transfer-learning schedule:

1. train only the new head while the backbone is frozen;
2. unfreeze the last residual block, or the full network if validation supports it, using a lower backbone learning rate.

The exact unfreezing choice, learning rates, weight decay, scheduler, and patience are selected only on validation data.

### Common training controls

- cross-entropy loss for the uncorrected baseline;
- AdamW unless validation shows a documented reason to change;
- validation-based early stopping on macro F1 or balanced accuracy;
- save the epoch with the best validation primary metric;
- log epoch-level train loss, validation loss, all main metrics, learning rate, epoch time, and throughput;
- use the same split, resolution, evaluation transform, stopping rule, and metric code for both models.

## 9. Experiment sequence

The order matters. Do not introduce imbalance correction before measuring the problem.

| ID | Experiment | Purpose |
|---|---|---|
| B0 | Majority-class predictor | Required trivial baseline |
| B1 | Seeded uniform-random predictor | Requested random baseline |
| E1 | Custom CNN, ordinary shuffle, unweighted CE | From-scratch uncorrected result |
| E2 | ResNet-18, ordinary shuffle, unweighted CE | Transfer-learning uncorrected result |
| E3 | Best architecture from E1/E2 + class-weighted CE | Loss-level imbalance treatment |
| E4 | Same architecture + weighted random sampler + ordinary CE | Sampling-level imbalance treatment |
| E5 | No augmentation vs safe geometry augmentation | Augmentation ablation |
| E6 | RGB vs grayscale representation | Color-dependence ablation |
| E7 | Optional mild brightness/contrast ablation | Test safe photometric robustness if time permits |

Do not combine weighted sampling and class-weighted loss in the main comparison because this can over-correct minority classes and obscures which intervention caused the change. Focal loss is a stretch experiment only after the planned matrix is complete.

Use one seed for pipeline debugging and initial validation screening. Once configurations are locked, train the two principal models and the selected imbalance/augmentation variants with at least three seeds, for example `519`, `1529`, and `2519`. If compute permits, use five seeds.

## 10. Diagnosing and treating imbalance

First demonstrate whether imbalance is harmful using E1 and E2:

- compare accuracy with balanced accuracy and macro F1;
- plot per-class recall against training support;
- report Spearman correlation between support and recall;
- inspect the normalized confusion matrix for predictions biased toward frequent classes;
- compare minority-class and majority-class recall groups.

Then evaluate E3 and E4 with all other choices held fixed. Compute class weights from the training split only. Select the intervention by mean validation macro F1, using balanced accuracy as a supporting metric. Discuss trade-offs: an intervention may improve minority recall while reducing overall top-1 accuracy.

## 11. Evaluation and test-set protocol

### Primary and secondary metrics

Use macro F1 as the primary model-selection metric because every selected species should matter equally. Report:

- top-1 accuracy;
- top-3 accuracy;
- balanced accuracy;
- macro precision;
- macro recall;
- macro F1;
- per-class precision, recall, F1, and support.

Use explicit zero-division handling and record the class order. For the random baseline, either compute predictions with several fixed seeds or state the analytical expected top-k accuracy and still compute the other metrics with seeded predictions.

### Mean and standard deviation

Keep the data split fixed and vary training/random seeds. Report `mean +/- sample standard deviation` and the number of seeds for each metric. This measures optimization and augmentation variability while preserving a fair comparison on identical examples.

### Locked test set

Use validation results to finalize architecture, imbalance treatment, augmentation, hyperparameters, and stopping behavior. Only then evaluate the saved best checkpoint from every final seed on the test set. Do not make further choices after seeing test results. Retain test predictions so every table and figure is traceable.

## 12. Findings notebook outline

Create and execute `notebooks/final_project_findings.ipynb` with the following sections:

1. **Title, team, research question, and executive findings.** Populate the findings only after final runs.
2. **Reproducibility snapshot.** Git commit, package versions, device, seeds, manifest hash, and configuration paths.
3. **Dataset source and task definition.** Input, output, taxonomy, licensing/source, and metadata schema.
4. **Data audit.** File matching, corrupt images, image dimensions, duplicate checks, and representative samples.
5. **Class inclusion rationale.** The predeclared rule, all 15 classes, excluded-label reasons, and full-vs-selected distributions.
6. **Leakage-safe split.** Filename parsing, deployment grouping, split algorithm, zero-overlap assertions, and per-split distributions.
7. **Augmentation and representation choices.** Before/after grids and label-preservation argument; RGB/grayscale rationale.
8. **Baselines and metrics.** Majority/random definitions and why macro/balanced/top-3 metrics are needed.
9. **Model specifications.** Architecture diagrams or concise tables, pretrained vs own components, parameter counts.
10. **Training setup and throughput.** Optimizer, schedules, early stopping, AMP, batch size, worker benchmark, and hardware.
11. **Uncorrected results and imbalance diagnosis.** E1/E2 curves, metrics, support-vs-recall plot, and confusion matrices.
12. **Imbalance interventions.** Controlled E3/E4 comparison and class-level trade-offs.
13. **Augmentation and grayscale ablations.** Controlled E5/E6 results and interpretation.
14. **Final locked test results.** Mean +/- standard deviation table, training time, parameters, and top-1/top-3/balanced/macro metrics.
15. **Failure analysis.** Correct high-confidence examples, high-confidence mistakes, low-confidence cases, and plausible visual explanations.
16. **Discussion, limitations, risks, and recommendation.** Include crop quality, taxonomy noise, geographic/video bias, rare-species exclusion, and next steps.
17. **Response to every TA feedback item.** A table mapping each note to the implemented response and notebook evidence.
18. **Reproduction commands and attribution.** Exact commands, external resources, course-template reuse, and AI-use declaration.

The notebook should load structured results and saved predictions for most figures. Training may be exposed behind a clearly marked flag, but a reader should be able to reproduce the main table with one documented command. Avoid manually typed result numbers.

## 13. Result artifacts and traceability

Each run should create a unique directory such as:

```text
results/runs/resnet18_weighted_ce_seed0519/
|-- config.json
|-- environment.json
|-- history.csv
|-- summary.json
|-- val_predictions.csv
|-- test_predictions.csv
`-- checkpoint_reference.json
```

Every row in the final results table must be derivable from these files. Checkpoints should include model state, optimizer state if training will be resumed, epoch, class-to-index mapping, configuration, seed, and best validation metric. If all checkpoints push the submission over 200 MB, include the required final checkpoint(s) and a documented download link for the rest.

## 14. Tests and acceptance checks

Before long training runs, automate these checks:

- filename parsing returns the expected deployment, camera, and frame;
- all manifest paths resolve;
- labels map consistently to integer IDs;
- split groups and exact hashes are disjoint;
- all 15 classes occur in every split;
- evaluation transforms are deterministic;
- training transforms return finite `3 x 224 x 224` tensors;
- a tiny batch can be overfit by both models;
- metric functions match small hand-calculated cases;
- checkpoint save/load reproduces identical logits;
- one epoch completes on CPU and CUDA, when available;
- the README reproduction command creates the expected result files.

## 15. Five-day execution order

Given the December 4 deadline, prioritize a complete, defensible investigation over extra model variants.

### November 29

- obtain the complete crop archive;
- implement the audit, class rule, filename parser, and grouped manifest;
- run leakage tests and freeze the manifests.

### November 30

- create the environment and repository modules;
- implement loaders, safe transforms, metrics, baselines, and tests;
- benchmark loader workers/batch size and run tiny-overfit smoke tests.

### December 1

- train uncorrected Custom CNN and ResNet-18 pilots;
- inspect learning curves and diagnose imbalance on validation data;
- lock reasonable training budgets and early-stopping settings.

### December 2

- run weighted-loss and weighted-sampler experiments;
- run the safe-augmentation and RGB/grayscale ablations;
- choose final configurations using validation metrics only.

### December 3

- run at least three final seeds;
- perform the one locked test evaluation per final seed;
- generate result tables, curves, confusion matrices, and failure cases;
- execute the complete findings notebook from a clean kernel.

### December 4

- finish README, attribution, AI declaration, and checkpoint/data instructions;
- verify every feedback item has evidence;
- reproduce the main table from the documented command;
- package and inspect the final ZIP/repository well before 11:59 PM.

## 16. Definition of done for the code portion

The code portion is ready when a grader can follow the README on a clean environment, obtain the data, regenerate the same leakage-safe manifests, run or load the recorded experiments, reproduce the notebook's main results table, inspect the checkpoints, and trace every reported number to a configuration and prediction file. No result may depend on an absolute local path or an undocumented notebook state.
