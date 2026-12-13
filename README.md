# Pet Image Segmentation with Pretrained Convolutional Networks

A reproducible Oxford-IIIT Pet foreground-segmentation study. A ResNet18 encoder and U-Net-style decoder are evaluated under three controlled settings: random initialization, ImageNet fine-tuning, and an ImageNet encoder frozen during decoder training. The task predicts pet versus background; it does not classify breed.

## Final notebook

[Open PetImageSegmentation_Final in Google Colab](https://colab.research.google.com/github/aysegulhilalseyhan/oxford-pet-segmentation-transfer-learning/blob/main/PetImageSegmentation_Final.ipynb)

The English notebook never trains by default. In Colab, setup mounts Google Drive and loads `AysegulHilalSeyhan_ProjectCode.zip` from `/content/drive/MyDrive/` by default. If the archive is in a Shared Drive or another folder, set `PROJECT_CODE_ZIP_PATH` to its mounted path before running setup. The loader checks that all nine `best.pt` files are present before using the ZIP. The fixed manifest is `data/split_manifest.csv`. The existing clean Colab run verified environment, dataset acquisition, split, EDA, and saved outputs, but it did not include the checkpoint ZIP. The updated Drive loader, live checkpoint inference, checkpoint-based test recomputation, and instructor-specific permissions are **not yet verified**.

## Research question and measured results

Does ImageNet initialization improve segmentation under a matched architecture, data split, augmentation, loss, optimizer, and training budget? Nine completed runs cover three configurations and seeds 11, 23, and 42. All use the same official test set; each checkpoint was selected by validation macro-image mIoU.

| Configuration | Macro-image test mIoU | Pooled pet Dice |
|---|---:|---:|
| Random initialization | 0.894130 ± 0.002006 | 0.928557 ± 0.001438 |
| ImageNet fine-tuned | 0.972674 ± 0.000431 | 0.982476 ± 0.000097 |
| ImageNet frozen encoder | 0.966663 ± 0.000309 | 0.978702 ± 0.000262 |

These are mean ± sample standard deviation across three seeds on one fixed split. The +0.0785 fine-tuned versus random mIoU difference and +0.0060 fine-tuned versus frozen difference are descriptive, not statistical significance results or external-generalization claims.

## Dataset, license, and integrity

The project uses Oxford-IIIT Pet (7,349 official image/trimap pairs, 37 breeds; 3,680 trainval IDs and 3,669 official test IDs). The dataset contains 2,371 cats and 4,978 dogs. The official source provides image and annotation downloads under CC BY-SA 4.0; original image rights remain with their respective owners. Consult the [Oxford VGG dataset page](https://www.robots.ox.ac.uk/~vgg/data/pets/) for the dataset terms.

The full audit decoded every official image/mask pair and found no corrupt items, dimension mismatch, or exact image duplicates. Fourteen source trimaps contain no pet-labelled ID-1 pixels; 23 reviewed cross-split perceptual-hash candidates are similarity candidates, not confirmed leakage. The original split and primary scores were preserved. The separately reported sensitivity analysis re-scores saved predictions after a post-hoc exclusion of 30 unique test images; it is not integrity-aware retraining.

Trimap mapping is ID 1 = pet, ID 2 = background, ID 3 = ignored uncertain boundary. Images are resized bilinearly and masks with nearest-neighbour interpolation. Training flips and rotations are synchronized between image and mask.

## Repository contents

- data/split_manifest.csv: fixed official train/validation/test assignments.
- src/petseg/: data loading, ResNet18 U-Net-style model, losses, metrics, training, evaluation, and visualization.
- configs/: experiment settings, including all three configurations and seeds.
- scripts/: dataset audit, training, held-out evaluation, sensitivity/subgroup/error analysis, TensorBoard export, and CLI inference.
- docs/results/: audit, integrity-sensitivity, per-run test, subgroup, and error-summary artifacts.
- docs/figures/: saved learning curves, audit panels, error gallery, and measured inference comparison.
- runs/: local histories, best and latest checkpoints, TensorBoard logs, test predictions, and outputs. Raw dataset is not stored here.

## Install and dataset access

The raw dataset is deliberately excluded from this repository and code ZIP. Oxford-IIIT Pet is about 800 MB. In Colab, the notebook first searches for a standard dataset folder; set DATA_ROOT_OVERRIDE to a dataset folder already shared with the instructor to avoid another download. Otherwise it uses TorchVision's OxfordIIITPet downloader, which skips acquisition when its local copy already exists. The notebook does not rely on the project owner's personal Drive path.

For a local environment:

    python -m pip install --upgrade pip
    python -m pip install -e .

Minimum package requirements are listed in requirements.txt and pyproject.toml. Local paths are configurable in the YAML file. The notebook uses the Colab runtime's installed torch/torchvision and installs the remaining project dependencies.

## Checkpoints and run instructions

The submission code ZIP contains the final notebook, nine best-validation checkpoints, per-epoch CSV histories, completion metadata, one TensorBoard event file per run, the fixed split manifest, measured tables, and figures. It excludes duplicate latest checkpoints, prediction probability caches, raw data, Python caches, and temporary files. Upload the ZIP to Drive as `My Drive/AysegulHilalSeyhan_ProjectCode.zip`, or set `PROJECT_CODE_ZIP_PATH` to its mounted Shared Drive path. For files shared by another account, add a Drive shortcut to My Drive or use the actual mounted Shared Drive path. Colab mounts Drive and verifies the nine checkpoints before switching to the packaged project.

Inspect the two-sample pipeline without training:

    python scripts/smoke_check.py

The final notebook recomputes held-out metrics from the nine existing best checkpoints after it loads the Drive ZIP. It never starts training. The equivalent local command requires the dataset and extracted checkpoints:

    python scripts/evaluate_test.py --config configs/checkpoint2.yaml --device auto

Single-image inference from the validation-selected fine-tuned seed-11 checkpoint:

    python scripts/demo_predict.py --image /path/to/image.jpg --config configs/checkpoint2.yaml --model imagenet --seed 11

Training is not required to inspect the saved results. The nine completed checkpoints use at most 20 epochs each. The six primary random/fine-tuned runs took about 3.5 hours total on the project Mac using Apple MPS. The three frozen-encoder runs ran on CPU and are separate; their comparable elapsed runtime was not retained, so no total nine-run duration is claimed.

The paper's paired illustrative demo uses run imagenet_seed11, seed 11, with a validation-selected best mIoU of 0.972872. The checkpoint is runs/imagenet_seed11/best.pt. Architecture is ResNet18 U-Net-style; preprocessing is RGB to 224 × 224 with bilinear image resize, ImageNet normalization, and probability threshold 0.5. This run was not chosen by test performance.

## TensorBoard and saved evidence

TensorBoard scalar event export is complete for all nine histories, six scalar tags and 20 epoch steps per run. It was reconstructed from CSV histories and did not retrain or alter any model. Event logs and detailed local histories are in the submission code ZIP.

The existing event dashboard and project scripts were checked locally. The fresh Colab CPU run completed the prior notebook version, using saved metric tables and a saved inference figure because the nine-checkpoint ZIP was absent. The current Drive-mount and ZIP-loading changes have not yet been run in Colab. Live checkpoint inference, recomputed held-out metrics, and instructor-specific Drive access remain unverified.

## Team contributions

- Ayşegül Hilal Seyhan: project design and coordination; collaborative dataset EDA, image/trimap inspection, audit, and preprocessing; model architecture and implementation; training and evaluation across configurations and seeds; quantitative, qualitative, and error analysis; report integration and local inference demo.
- Sara Jonuzanj: collaborative dataset EDA, visualizations, and image/trimap inspection; dataset documentation and preprocessing review; literature and reference review; review of reported results.

The paper contains the fuller member/evidence table. Contributions are not assigned percentages.

## Limitations and disclosure

Results come from one official split, one compact architecture, three seeds per configuration, 224 × 224 inputs, and a fixed 0.5 threshold. No statistical significance test, external dataset evaluation, or architecture benchmark is claimed. The post-hoc sensitivity analysis is not a retrained integrity-aware split. That optional retraining has not been evaluated.

AI assistance supported planning, coding, debugging, analysis scripting, and language editing. Project authors reviewed the source code, saved outputs, claims, and references and remain responsible for them.

## References

- Parkhi et al., “Cats and Dogs,” CVPR 2012.
- Ronneberger et al., “U-Net: Convolutional Networks for Biomedical Image Segmentation,” MICCAI 2015.
- He et al., “Deep Residual Learning for Image Recognition,” CVPR 2016.
- Oxford Visual Geometry Group, [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/).
- TorchVision, [OxfordIIITPet](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.OxfordIIITPet.html) and [ResNet18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
