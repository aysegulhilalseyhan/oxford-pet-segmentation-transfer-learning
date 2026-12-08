# Oxford-IIIT Pet Foreground Segmentation

Research project comparing random versus ImageNet initialization of a ResNet18 encoder in a U-Net-style foreground segmentation model. The target is the pet mask, not breed classification.

## Current project state

- All three configurations are complete: random initialization, ImageNet fine-tuned, and ImageNet frozen; each has three seeds (11, 23, 42) and held-out test evaluation.
- Full audit and a post-hoc integrity sensitivity analysis are complete. Fourteen source trimaps have no pet pixels; 23 cross-split near-duplicate candidates were identified and visually reviewed. These are disclosed rather than silently corrected.
- The frozen-encoder ablation is complete. Its macro-image test mIoU is 0.966663 ± 0.000309, compared with 0.972674 ± 0.000431 for ImageNet fine-tuning and 0.894130 ± 0.002006 for random initialization.
- TensorBoard scalar events have been exported from CSV histories for all nine completed runs and verified (six tags, 20 epochs per tag). This did not retrain any model.
- The final Sections 1–11 paper is available as a separate submission. This public repository provides the runnable source, experiment configurations, measured result tables, and selected visual outputs. It excludes the raw dataset and large model checkpoints.
- See [current measured status](docs/PROJECT_STATUS.md) and [research plan / instructor-rubric mapping](docs/RESEARCH_PLAN_TR.md).

## Measured test results

Mean ± standard deviation across seeds 11, 23, and 42 on one fixed official split. The primary metric is macro-image mIoU; Dice is pooled over valid test pixels. These are descriptive results, not a significance test or external-generalization claim.

| Configuration | Macro-image mIoU | Pet Dice |
|---|---:|---:|
| Random initialization | 0.8941 ± 0.0020 | 0.9286 ± 0.0014 |
| ImageNet pretrained, fine-tuned | 0.9727 ± 0.0004 | 0.9825 ± 0.0001 |
| ImageNet pretrained, frozen encoder | 0.9667 ± 0.0003 | 0.9787 ± 0.0003 |

The fine-tuned model exceeds random initialization by +0.0785 macro-image mIoU and the frozen encoder by +0.0060 on average.

## Visual results

The figures below come from the completed experiment outputs. Training curves cover all nine runs (three configurations × three seeds). The failure gallery shows low-IoU held-out examples for the ImageNet fine-tuned seed-11 model; it is a qualitative illustration and does not replace the aggregate metrics.

### Learning curves

![Training loss and validation mIoU for nine runs](docs/figures/training_curves.jpg)

### Held-out failure examples

![Held-out error gallery for ImageNet fine-tuned seed 11](docs/figures/error_gallery_imagenet_seed11.jpg)

### Single-image comparison demo

![Ground truth and random versus ImageNet fine-tuned prediction](docs/figures/inference_comparison_leonberger6.jpg)

This is one illustrative held-out example, not the aggregate test result. The figure reports trimap-aware IoU/Dice for the two seed-11 models.

### Dataset annotation audit

![Oxford-IIIT Pet image, trimap classes, and overlay](docs/figures/trimap_audit_examples.jpg)

Dataset images and annotations in these derived figures are from Oxford-IIIT Pet, © the dataset creators, licensed under CC BY-SA 4.0.

## Project pipeline and model

![Pet segmentation pipeline](docs/pipeline.svg)

![ResNet18 U-Net-style architecture](docs/model_architecture.svg)

## Downloadable measured outputs

- [Per-run official test metrics, all nine runs](docs/results/test_metrics_by_run.csv)
- [Quantitative pixel-error summary by configuration](docs/results/error_analysis_by_configuration.csv)
- [Test subgroup metrics](docs/results/test_subgroup_metrics.csv)

## Contents

- `src/petseg/`: data handling, model, loss, metrics, training, evaluation, and visualization.
- `configs/default.yaml`: original, completed primary experiment.
- `configs/checkpoint2.yaml`: same setup plus the frozen-encoder ablation.
- `scripts/audit_dataset.py`: official file, dimension, and trimap audit.
- `scripts/run_experiments.py`: resumable training from a YAML experiment configuration.
- `scripts/evaluate_test.py`: held-out evaluation; supports evaluating one additional configuration without removing prior summary rows.
- `scripts/analyze_integrity_sensitivity.py`: post-hoc analysis on already saved predictions.
- `scripts/analyze_test_subgroups.py`: label-defined species, pet-area, and trimap-boundary analysis from cached test predictions; no retraining.
- `scripts/analyze_error_types.py`: per-image FPR/FNR, trimap-adjacent, and interior error rates from cached predictions; no retraining.
- `scripts/check_near_duplicates.py`: perceptual-hash candidate generation for visual review.
- `scripts/create_integrity_checked_split.py`: writes a separately labeled alternative manifest; it does not train a model.
- `scripts/demo_predict.py`: offline one-image prediction, binary mask, overlay, and probability preview.
- `scripts/demo_compare.py`: side-by-side comparison of saved random and ImageNet checkpoints for one image; optional trimap metrics.
- `scripts/export_tensorboard_logs.py`: reconstruct TensorBoard scalar events from completed CSV histories without retraining.
- `scripts/generate_error_gallery.py`, `scripts/generate_figures.py`, `scripts/measure_latency.py`: qualitative and efficiency analysis.
- `runs/`: runtime histories, checkpoints, predictions, and figures generated locally; excluded from this public repository because of size.
- `runs_integrity_checked/`: optional alternative split manifest; excluded from this public repository and not used for training.

## Setup

From the project root in the PyCharm terminal:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

Dataset files are not included in this repository. The Oxford-IIIT Pet release is about 800 MB and is available from the [official Oxford VGG dataset page](https://www.robots.ox.ac.uk/~vgg/data/pets/) under CC BY-SA 4.0. For the instructor’s Colab run, the project owner can share the existing Drive dataset folder directly with the instructor’s Google account; there is no need to upload a second copy. The notebook currently expects `/content/drive/MyDrive/dataset` with `images/` and `annotations/trimaps/`. If the shared folder appears under a different name/path in the instructor’s Drive, change `DATA_ROOT` in the notebook setup cell. The YAML configurations use portable `./data`; set `data.root` to a local Oxford-IIIT Pet folder for local runs.

## Reproduce or inspect the completed experiments

The source repository includes the measured CSV tables and figures above. Checkpoints, per-epoch logs, prediction caches, and the raw dataset are excluded to keep the public repository manageable. Reproducing training requires the dataset and can take several hours; the README results are the already measured outputs, so training is not needed just to inspect them.

```bash
python scripts/smoke_check.py
python scripts/generate_figures.py
```

The smoke check processes two samples and does not train. When runs are executed locally, `runs/` contains per-epoch histories, checkpoints, per-run metrics, aggregate metrics, saved predictions, and figures. This directory is ignored by Git due to its size.

After running the nine experiment configurations and generating per-epoch CSV histories, recreate TensorBoard scalar logs by installing the declared dependency and exporting from CSV. This export step itself does not train or modify checkpoints:

```bash
python -m pip install tensorboard
python scripts/export_tensorboard_logs.py --config configs/checkpoint2.yaml
tensorboard --logdir runs
```

The event files generated from the completed runs were verified locally for all nine runs. Run histories and event files are not included in this public repository; recreate them after running the experiments.

## Frozen-encoder ablation

The frozen encoder has ImageNet weights, but its parameters and BatchNorm running statistics remain fixed while the decoder is trained. The three seeds and official test evaluation are complete. The experiment isolates the added value of fine-tuning compared with using pretrained features as a fixed representation.

In the PyCharm terminal, confirm the selected interpreter reports MPS:

```bash
python -c "import torch; print(torch.backends.mps.is_available())"
```

To reproduce the completed ablation, run only this configuration:

```bash
python scripts/run_experiments.py --config configs/checkpoint2.yaml --only imagenet_frozen --device mps
```

This uses the same original split and seeds 11, 23, and 42. Completed seed folders are skipped and an interrupted run resumes from its latest epoch checkpoint. It does not retrain `random` or `imagenet`.

To regenerate the frozen test rows and refresh the training-curve figure:

```bash
python scripts/evaluate_test.py --config configs/checkpoint2.yaml --only imagenet_frozen --device mps
python scripts/generate_figures.py --config configs/checkpoint2.yaml
```

These commands reproduce results already present in `runs/`; the frozen evaluation is complete. The alternative integrity-aware manifest is a separate optional robustness retraining and must not be presented as already measured.

## One-image demo

```bash
python scripts/demo_predict.py --image "/path/to/cat_or_dog.jpg" --model imagenet --seed 11
```

The script saves a four-panel preview and a binary mask under `runs/demo_output/`. This is an offline prototype rather than a deployed web/mobile application.

To compare the two saved seed-11 checkpoints on the same image and show trimap-aware IoU/Dice:

```bash
python scripts/demo_compare.py \
  --image "$PET_DATA_ROOT/images/leonberger_6.jpg" \
  --mask "$PET_DATA_ROOT/annotations/trimaps/leonberger_6.png" \
  --seed 11 \
  --output runs/figures/comparison_demo_leonberger6.png
```

The report includes this measured example and labels it as illustrative; full-test metrics remain the aggregate evidence.

To view model errors separately from known annotation and near-duplicate concerns:

```bash
python scripts/generate_error_gallery.py --model imagenet --seed 11 --count 8 --exclude-integrity-flags
```

## Data and method

Oxford-IIIT Pet trimap values are mapped as 1=pet, 2=background, 3=uncertain boundary. Boundary pixels are ignored in loss and pixel metrics. Images are resized bilinearly; masks use nearest-neighbor interpolation. Training flips and rotations use identical geometry for image and mask. The main split uses the official trainval/test lists, a breed-stratified 90/10 train/validation split with seed 2026, and the official held-out test IDs.

## Colab notebook

Team notebook: [Open the Google Colab notebook](https://colab.research.google.com/drive/1fuCh06n_fNnW108IA45UKpjSMA2nYx6J). Its sharing setting is **Anyone with the link — Viewer**. The setup cell mounts the signed-in Google Drive and expects the dataset at `/content/drive/MyDrive/dataset` (with `images/` and `annotations/trimaps/`). This is the project owner's Drive path; the instructor must have the dataset folder shared with their account and available at that path, or the notebook path must be changed. Notebook link access is verified; dataset availability in the instructor's account is not.

## Interpretation and disclosure

Report only measured results. Distinguish macro-image mIoU from pooled-pixel mIoU, disclose the annotation and near-duplicate findings, and label the separate integrity-aware retraining **Not yet evaluated**. Results are descriptive across three seeds on one fixed split, not a statistical significance test or a guarantee of real-world generalization. Cite Oxford-IIIT Pet, U-Net, ResNet, TorchVision/ImageNet weights, other sources actually used, and disclose AI assistance and team contributions in the paper.

## Project report

The final Sections 1–11 project paper is submitted separately and contains the full literature comparison, dataset audit, experimental interpretation, error analysis, limitations, and reproducibility details. It links to this repository and to the team Colab notebook. The notebook link is viewable; access to the owner’s Drive dataset must be granted separately to the instructor.

## Primary references

- Parkhi et al., “Cats and Dogs,” CVPR 2012.
- Ronneberger et al., “U-Net: Convolutional Networks for Biomedical Image Segmentation,” MICCAI 2015.
- He et al., “Deep Residual Learning for Image Recognition,” CVPR 2016.
- Oxford VGG, [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/), CC BY-SA 4.0.
- TorchVision, [ResNet18 model documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
