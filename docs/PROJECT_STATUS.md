# Project status — Oxford-IIIT Pet foreground segmentation

**Status date:** 8 December 2026
**Research status:** All nine model runs across three configurations and all held-out test evaluations are complete. Integrity sensitivity analysis, subgroup analysis, and local paired inference demo are also complete. Integrity-aware retraining remains a separate optional extension and has not been evaluated.

## Research question

Does ImageNet pretraining of a ResNet18 encoder improve binary pet-mask segmentation over random initialization when the U-Net-style decoder, split, transforms, loss, optimizer, learning-rate schedule, epoch budget, and seeds are held fixed?

## Completed work and measured evidence

- **Dataset and split:** 7,349 official image/trimap pairs; 3,680 official trainval IDs and 3,669 official test IDs; 37 breeds. The fixed development split contains 3,312 training and 368 validation images. Forty-one files outside official lists are ignored.
- **Data audit:** all official pairs decoded; no corrupt image/mask files, dimension mismatches, or exact SHA-256 image duplicates. RGB mode for 7,346 images and RGBA for 3 (loader converts to RGB). Image widths 114–3,264 px; heights 103–2,606 px; aspect ratio 0.42–2.56 (mean 1.172). Dataset has 2,371 cats and 4,978 dogs. Fourteen source trimaps contain no pet ID-1 pixels; labels were not edited.
- **Integrity review:** 45 perceptual-hash candidate pairs were flagged; 23 cross-split candidates were manually reviewed. Candidate similarity is not proof of leakage. The original split and primary scores were retained.
- **Pipeline and model:** synchronized geometric image/mask transforms; nearest-neighbor mask resizing; trimap ID 3 ignored in loss and pixel metrics; ResNet18 encoder and U-Net-style decoder; masked BCE plus soft Dice loss; AdamW; cosine schedule; per-run histories/checkpoints; validation-based checkpoint selection.
- **Main training:** random and ImageNet fine-tuned configurations, seeds 11/23/42, maximum 20 epochs; all six runs completed on Apple MPS. The original six runs took about 3.5 hours total on the team Mac.
- **Frozen-encoder ablation:** ImageNet encoder weights and BatchNorm statistics frozen; decoder trained for up to 20 epochs, seeds 11/23/42. All three runs completed and were evaluated. Seed 42 resumed from its last completed epoch checkpoint after interruption. All histories, checkpoints, and completion metadata are saved under `runs/`.
- **Official held-out evaluation:** macro-image mIoU is 0.894130 ± 0.002006 for random, 0.972674 ± 0.000431 for ImageNet fine-tuned, and 0.966663 ± 0.000309 for ImageNet frozen. Pooled-pixel pet Dice is 0.928557 ± 0.001438, 0.982476 ± 0.000097, and 0.978702 ± 0.000262, respectively. Values are descriptive across three seeds on one split, not a formal significance test.
- **Paired configuration differences:** fine-tuned minus random macro-image mIoU is +0.078544 ± 0.001607; frozen minus random is +0.072533 ± 0.001817; fine-tuned minus frozen is +0.006011 ± 0.000430. These are paired seed differences and descriptive only.
- **Integrity sensitivity:** from saved predictions, excluding the reviewed test candidates and seven test masks without pet pixels leaves 3,639 images. The ImageNet-minus-random macro-image mIoU gap is +0.0792. This is a post-hoc sensitivity analysis, not a retrained clean-split result.
- **Test subgroup analysis:** `scripts/analyze_test_subgroups.py` summarizes 3,662 scorable official test images by cat/dog and ground-truth pet-area/trimap-boundary tertiles. The gap is positive in all strata (range +0.0685 to +0.0917). It is descriptive and post-hoc; paired seed SD is not a confidence interval.
- **Qualitative and efficiency outputs:** training curves, mask overlays, architecture diagram, test metrics, confusion matrix, integrity-filtered failure gallery, subgroup figure, and paired model demo are available under `runs/`. ImageNet seed 11 has 14.39M parameters and a 54.97 MB checkpoint. Model-only CPU latency at batch size one is 49.34 ms median and 53.54 ms p90; preprocessing/file I/O excluded.
- **Demo:** `scripts/demo_predict.py` and `scripts/demo_compare.py` implement offline inference. Paired seed-11 inference was run on `leonberger_6`; its per-image pet IoU/Dice are 0.9680/0.9837 for random and 0.9981/0.9990 for ImageNet. This is one illustrative example, not aggregate evidence.
- **Error-type analysis:** `scripts/analyze_error_types.py` recomputes per-image false-positive, false-negative, trimap-adjacent, and interior error rates from saved masks for all nine runs. Each run covers 3,662 scorable test images; summary CSVs and eight integrity-filtered ImageNet seed-11 examples are saved under `runs/error_analysis/`.
- **README checks:** the editable package installed in an isolated temporary virtual environment. The two-sample pipeline smoke check, figure-generation command, and TensorBoard export passed using `configs/checkpoint2.yaml`. No training was started. This was on the project Mac, not a separate computer.
- **TensorBoard:** event files were exported from the nine CSV histories and verified. Each run has six scalar tags with 20 epochs per tag. This was an artifact conversion only; no model training was repeated. The interactive dashboard was also opened locally; all nine runs and scalar charts loaded.
- **Colab access:** the notebook opens under the project owner’s account and sharing is set to “Anyone with the link — Viewer.” The setup cell mounts Drive and expects `/content/drive/MyDrive/dataset`; the instructor’s account has not been confirmed to have this folder. The dataset must be shared or the notebook path updated for that account.
- **Paper:** Sections 1–11 have a comparative literature table, full three-configuration settings table, expanded results discussion, quantitative FP/FN and trimap-neighbourhood analysis, sample-level failure table, limitations, reproducibility checklist, lessons learned, and prioritized future work. The paper has 13 references. The 16-page DOCX and PDF were rendered and visually reviewed on 8 December 2026. The provisional 70/30 author contribution allocation still needs author verification.

## Remaining before final handoff

1. **TensorBoard dashboard:** event export is complete and verified for all nine histories. The dashboard was opened locally and all nine runs and scalar charts loaded.
2. **Integrity-aware retraining:** `runs_integrity_checked/split_manifest.csv` is an alternate manifest only; it has not been used to train/evaluate. This is an optional robustness extension, separate from the completed primary comparison and frozen ablation.
3. **Reproducibility and access:** clean local virtual-environment setup and smoke check are complete. Colab link viewing is verified, but share the dataset folder with the instructor or change the notebook path; the current path is `/content/drive/MyDrive/dataset`.
4. **Authorship and presentation:** the paper contains a provisional 70/30 contribution allocation (Ayşegül/Sara) for both authors to verify and edit; prepare and rehearse the demo/presentation flow.
5. **Paper handoff:** before submission, replace the provisional author-contribution allocation with the verified statement and confirm the instructor can access the dataset in Colab.

## Interpretation rules

- The primary headline is macro-image mIoU; raw `mIoU` columns may represent pooled-pixel aggregation and must be labeled accordingly.
- The 14 masks without pet ID-1 pixels are source-annotation integrity cases, not model failures.
- Perceptual-hash pairs are similarity candidates, not confirmed leakage by themselves.
- Do not claim statistical significance, external-dataset generalization, or universal pretraining benefit from the current three-seed, one-split evidence.
