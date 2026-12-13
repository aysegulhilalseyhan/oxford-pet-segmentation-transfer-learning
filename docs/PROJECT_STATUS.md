# Project status — Oxford-IIIT Pet foreground segmentation

**Audit date:** 13 December 2026  
**Research status:** All nine runs across three configurations and three seeds, and their held-out test evaluations, are complete. Integrity sensitivity, subgroup/error analyses, figures, inference examples, and TensorBoard event exports are saved. No new training is needed for this final handoff.

## Completed experimental evidence

- Dataset: 7,349 official pairs; 37 breeds; official trainval/test lists contain 3,680 / 3,669 IDs. Fixed split: 3,312 train, 368 validation, 3,669 test; breed-stratified train/validation split seed 2026.
- Audit: no corrupt official images/masks, dimension mismatches, or exact SHA-256 image duplicates. Fourteen masks lack pet-labelled ID 1 pixels; 41 image and trimap files outside official lists are excluded.
- Similarity review: 45 pHash pair candidates were flagged; 23 cross-split candidates were manually reviewed. A similarity candidate alone is not confirmed duplication or leakage.
- Experiments: random initialization, ImageNet fine-tuned, and ImageNet frozen encoder; seeds 11, 23, 42; up to 20 epochs. All nine have histories, completion metadata, and validation-selected best checkpoints.
- Test macro-image mIoU: random 0.894130 ± 0.002006; fine-tuned 0.972674 ± 0.000431; frozen 0.966663 ± 0.000309.
- Pooled-pixel pet Dice: random 0.928557 ± 0.001438; fine-tuned 0.982476 ± 0.000097; frozen 0.978702 ± 0.000262.
- Integrity sensitivity: existing predictions were rescored after 30 unique test-image exclusions; the fine-tuned minus random gap is +0.079201. This is post-hoc sensitivity, not clean-split retraining.
- Test subgroups: 3,662 scorable test examples summarized by species, pet area, and boundary fraction. Error summaries cover background false-positive, pet false-negative, trimap-band, and interior rates.
- TensorBoard event files were reconstructed from CSV histories for all nine runs and verified locally (six tags, 20 epoch steps). No model was retrained during export.
- Inference: local CLI demo and paired seed-11 comparison are saved. The report's paired demo checkpoint is runs/imagenet_seed11/best.pt, selected by validation mIoU (0.972872).
- Runtime evidence: six random/fine-tuned runs took about 3.5 hours on Apple MPS; three frozen runs ran on CPU separately. No comparable total nine-run duration is reported.
- Final notebook: English, fixed split, no default training. Colab setup mounts Drive and loads the ZIP from `/content/drive/MyDrive/AysegulHilalSeyhan_ProjectCode.zip`; set `PROJECT_CODE_ZIP_PATH` for a Shared Drive or alternate folder. It validates all nine best checkpoints, then the evaluation cell recomputes held-out metrics and the inference cell runs `imagenet_seed11/best.pt`. This updated Drive loader has not yet been executed in Colab.

## Handoff status

- Public GitHub repository: verified public and contains the source, documentation, compact result tables, figures, and final notebook link.
- ProjectCode ZIP: includes all source files, nine best checkpoints, per-run CSV histories and metadata, TensorBoard events, split manifest, result tables, audit outputs, and figures. Raw dataset and temporary/cached files excluded.
- Dataset: excluded from ZIP. Notebook can use a shared folder already available to the instructor or download through TorchVision if no copy is available.
- Colab: the earlier clean CPU run validated environment, dataset acquisition, fixed split, and notebook cells. It did not have the ProjectCode ZIP. The newly configured Drive mount/ZIP path, actual checkpoint loading, checkpoint-based evaluation, and `imagenet_seed11` live inference remain NOT VERIFIED.
- Checkpoint sharing: the updated 521 MiB ProjectCode ZIP is local and in the public repository package metadata, but it was not found in Drive. Upload and professor-specific Drive permission are NOT VERIFIED.
- Separate computer: clean local environment check is recorded only on the project Mac.
- Video/presentation assets: not included in this technical audit. Do not report video as complete.
- Optional integrity-aware retraining: not evaluated and remains future work.
