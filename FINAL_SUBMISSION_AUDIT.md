# Final Technical and Academic Submission Audit

**Project:** Pet Image Segmentation with Pretrained Convolutional Networks  
**Audit date:** 13 December 2026  
**Primary evidence reviewed:** Checkpoint 3 assignment, course project guide, paper template, current editable paper, source tree, saved run artifacts, and final code archive.

## Executive status

The nine-run experimental study and its saved evidence are intact. The final paper, English Colab notebook, README, public repository, and a curated code ZIP have been prepared. The ZIP was extracted into a new directory and verified; it contains all nine best-validation checkpoints and excludes the raw dataset and temporary caches.

This is **not yet a complete four-file Classroom submission**. A fresh Colab CPU runtime was exercised; instructor-specific sharing of the dataset/checkpoints remains unverified. The video, poster, PowerPoint, presentation ZIP, and combined project ZIP were intentionally not prepared in this audit, as requested. The paper is 17 pages; the assignment’s 7–10 pages is an aim rather than a stated hard maximum, but this is longer than the target.

**Status key:** PASS = verified in project artifacts or this audit; PARTIAL = artifact exists but an access, runtime, or documentation check remains; MISSING = not present; NOT VERIFIED = cannot be concluded from the available evidence.

## HW4 requirement-by-requirement matrix

| HW4 requirement | Status | Evidence and remaining work |
|---|---|---|
| Reproducible Colab implementation with data access, preprocessing, split, EDA, training, validation, testing, checkpoint loading, inference | PARTIAL | `PetImageSegmentation_Final.ipynb` has 26 cells, is English, uses the fixed manifest, supports TorchVision acquisition, and does not train by default. The setup now mounts Drive in Colab, defaults `PROJECT_CODE_ZIP_PATH` to `/content/drive/MyDrive/AysegulHilalSeyhan_ProjectCode.zip`, accepts an alternate mounted path, and checks for all nine best checkpoints before using the ZIP. If present, the evaluation and inference cells use saved checkpoints. The notebook JSON parses and all 11 code cells compile. A previous clean Colab CPU run validated setup, dataset, split, EDA, and saved outputs, but the ZIP was absent. The modified Drive loader has not yet been run; live checkpoint inference and recomputed metrics are NOT VERIFIED. |
| Baseline/candidate comparison or controlled ablation with consistent split, metrics, and training budget | PASS | Nine completed runs: random, ImageNet fine-tuned, and ImageNet frozen, each with seeds 11, 23, 42. Same fixed split, metric protocol, and 20-epoch maximum. Histories and completion metadata are in the ZIP. |
| Changes since Checkpoint 2 and response to feedback | PASS | Paper Section 6.1 records the frozen-encoder runs, completed held-out evaluations, TensorBoard event export, sensitivity/subgroup/per-image analyses, and inference evidence. No new architecture or model was introduced. |
| Configurations, seeds, learning curves, evaluation outputs, TensorBoard/equivalent logs | PASS | ZIP has nine `best.pt` checkpoints, nine histories, nine completion records, nine TensorBoard events, run-level test metrics, saved predictions/per-image results, comparison figures, and analysis tables. |
| Fresh Colab or clean environment verification | PARTIAL | ZIP integrity/extraction and notebook JSON/code syntax are verified locally. The earlier Colab run passed before the Drive loader was added. A fresh run of the current Drive loader and instructor-owned shared Drive access are NOT VERIFIED. |
| Input-to-output inference with submitted checkpoint; applicable prototype | NOT VERIFIED | The package contains `runs/imagenet_seed11/best.pt` and the notebook invokes the saved CLI inference script. No new checkpoint-based inference was executed in this verification pass because the ZIP was not available in the Colab runtime. Existing saved demo evidence is not a substitute for this requested live test. |
| Project paper Sections 1–11 using the supplied template | PARTIAL | The editable manuscript and PDF contain the 11 numbered main sections, title/team details, abstract, keywords, and IEEE-style references. Captions and cross-references are sequential: 7 figures and 10 tables. The report is 17 pages against the template’s 7–10 page aim. Its first page has Colab and public GitHub links. The video link is intentionally absent until a real video exists. |
| Dataset source, license, labels, sample/class counts, split counts, preprocessing and augmentation | PASS | Paper/README report 7,349 official pairs, 37 breeds, 2,371 cats / 4,978 dogs, 3,312 / 368 / 3,669 split, trimap mapping, and synchronized transformations. Dataset terms and original-photo copyright are disclosed. Official Oxford and TorchVision sources are referenced. |
| Dataset integrity, duplicates/leakage, split manifest | PASS | Audit reports 14 masks without pet-labelled pixels; 23 manually reviewed cross-split perceptual-hash candidates are explicitly not called confirmed leakage. Fixed manifest is included and totals are verified. Post-hoc sensitivity rescoring is distinguished from integrity-aware retraining. |
| Own pipeline and neural-network diagrams, shapes | PASS | Paper includes the project pipeline and ResNet18 U-Net-style architecture diagrams with spatial shapes; corresponding source diagrams are included. |
| Hardware/software versions, code organization, development record, contributions with evidence | PARTIAL | Hardware execution context, code structure, configurations, seeds, and a contribution/evidence table are documented. Exact software/library versions and a milestone-by-milestone development record are incomplete in the paper. Contribution statements follow the team-provided, user-confirmed roles; no percentages are claimed. |
| Validation-based checkpoint selection, metrics, resource measurement | PASS | Best checkpoints use validation macro-image mIoU, not test scores. Nine per-run results, mean ± SD, macro-image mIoU, pooled Dice/precision/recall, parameter count, model size, training context, and CPU latency are reported with measurement qualifications. |
| Quantitative error analysis and representative cases with IDs | PASS | Error table reports FPR, FNR, boundary-neighbourhood and interior rates. Failure gallery/table identify held-out sample IDs, ground-truth/prediction area, IoU, and measured patterns. Subgroup summaries are included. |
| Ethics, limitations, AI assistance, reused resources | PASS | Paper includes dataset terms, use limitations, technical/generalization boundaries, AI-assistance disclosure, and independent review responsibility. |
| Conclusion, lessons learned, prioritized future work | PASS | Paper separates measured findings from optional integrity-aware retraining and other future work. |
| First-page Colab and video links; instructor access to notebook, data, checkpoint | NOT VERIFIED | The public notebook link is available. The ProjectCode ZIP was not found in Drive and the modified loader has not been tested against a Drive copy. Instructor-specific access to the ZIP/dataset is not verified. No fake video link was added. |
| Presentation video, one-page poster, 15–20-slide PowerPoint, presentation ZIP, combined project ZIP | MISSING / DEFERRED | Not created in this technical audit, as explicitly requested. HW4 still requires these items and the combined `NameSurname_Project.zip` before final Classroom submission. |
| ProjectCode ZIP contents and clean extraction | PASS | `AysegulHilalSeyhan_ProjectCode.zip` is 521,446,846 bytes (about 497 MiB), 137 files. ZIP integrity and extraction passed. It has nine best checkpoints, histories, logs, code, configs, fixed and integrity manifests, tables, predictions, figures, README, requirements, and checkpoint instructions. SHA-256: `71dcc5b7c922a8aa733714e9777d0bf2f94eee0698ccabeac2de131a470a39b0`. No raw dataset, `latest.pt`, cache, `.pyc`, or `.DS_Store` is included. |

## Existing and created artifacts

### Existing project evidence retained

- `src/petseg/`, `scripts/`, `configs/`, and `pyproject.toml`
- Nine run directories with `best.pt`, `history.csv`, and `complete.json`
- Fixed `data/split_manifest.csv` and `runs/split_manifest.csv`
- Run metrics, per-image predictions, error/subgroup analyses, and sensitivity outputs
- TensorBoard event exports and training/error/inference figures
- Existing team contribution information and recorded demo evidence

### Created or updated for this handoff

- `PetImageSegmentation_Final.ipynb` — final English notebook, no default training
- `AysegulHilalSeyhan_ProjectCode.zip` — curated final technical archive
- `CHECKPOINT_ACCESS.md` inside the archive
- Updated `README.md` and `docs/PROJECT_STATUS.md`
- `docs/results/dataset_audit.json`, `docs/results/integrity_sensitivity.json`
- Updated `docs/pipeline.svg` and rendered `reports/figures/pipeline.png`
- Updated `reports/build_final_project_paper.py`
- Updated editable paper `reports/AysegulHilalSeyhan_Project_Paper.docx`
- Updated PDF `reports/AysegulHilalSeyhan_Project_Paper.pdf` and the Desktop copy
- This `FINAL_SUBMISSION_AUDIT.md`

## Experiment and metric cross-check

No training was launched and no result, seed, configuration, or split was altered in this audit. Saved aggregate values in `runs/test_summary.csv` were compared against the numbers in the paper and the package:

| Configuration | Macro-image mIoU (mean ± SD) | Pooled pet Dice (mean ± SD) |
|---|---:|---:|
| Random initialization | 0.894130 ± 0.002006 | 0.928557 ± 0.001438 |
| ImageNet fine-tuned | 0.972674 ± 0.000431 | 0.982476 ± 0.000097 |
| ImageNet frozen encoder | 0.966663 ± 0.000309 | 0.978702 ± 0.000262 |

Precision/recall and error-rate summaries also match the saved result CSVs to the report’s displayed rounding. The integrity sensitivity artifact describes a post-hoc rescore of saved predictions over 3,639 remaining images; the ImageNet-minus-random gap is +0.079201. It is not a retraining result. The 14 no-pet-pixel masks and 23 reviewed similarity candidates remain disclosed.

## Tests executed in this audit

- ZIP CRC/integrity test: **PASS**.
- Extraction to a new temporary directory, all 137 members present/non-empty: **PASS**.
- Forbidden raw-data/cache/latest-checkpoint scan: **PASS**, zero forbidden entries.
- Best checkpoints / histories / TensorBoard event files: **PASS**, 9 / 9 / 9.
- Notebook JSON parse and code-cell syntax after Drive-loader edit: **PASS**. Current Colab run of the edited Drive loader: **NOT VERIFIED**. Earlier Colab run (before this edit): 26 cells / 11 code cells completed without code errors, dataset auto-acquisition and fixed manifest passed (7,349 pairs; 3,312/368/3,669), training skipped; it used saved metrics and inference evidence because the ZIP was absent.
- Fixed split manifest counts: **PASS**, 3,312 train / 368 validation / 3,669 test.
- Saved metric values versus expected paper values: **PASS**, all three configurations.
- Paper structure/numbering/cross-references: **PASS**, 17 pages, 11 main sections, figures 1–7 and tables 1–10 in sequence; all in-text figure/table references resolve, and all 13 IEEE citations match cited reference entries.
- Model training: **not run**, per instruction.
- Drive upload/search for the refreshed ZIP: **NOT VERIFIED**; the ZIP was not found in Drive after the upload attempt. The current Colab loader, all-nine checkpoint loading, live `imagenet_seed11` inference, checkpoint-based held-out metric recomputation, and professor permission/reproduction are **NOT VERIFIED**. No training or new experiment was run.

## Academic and formatting corrections made

- Added the pipeline figure and Checkpoint 2 progress record.
- Added the dataset license/copyright statement and precise data-integrity qualifications.
- Corrected the paper’s notebook link to the public final notebook and included the public repository link.
- Corrected a binary-output shape sentence, a missing space in the dataset paragraph, and the manual page break that had left two formulas on an otherwise empty page. The revised report is 17 pages.
- Rebuilt the Word manuscript and PDF, rendered all 17 pages, and inspected the resulting layouts. Figure/table numbering and the contribution table remain consistent.
- Kept the optional integrity-aware retraining in Future Work only; it is not represented as completed.

## Remaining handoff items

1. Upload the refreshed 497 MiB ProjectCode ZIP to Drive at `/content/drive/MyDrive/AysegulHilalSeyhan_ProjectCode.zip` or configure `PROJECT_CODE_ZIP_PATH` for its mounted Shared Drive location. It was not found in the current Drive and no upload completion could be verified.
2. Share the ZIP with the professor using the intended access policy; then verify their account can open the notebook and ZIP. The sharing permission change and professor-side reproduction have not been executed or tested.
3. Run the current notebook in a fresh Colab runtime with the ZIP mounted; capture the nine-checkpoint verification message, run `imagenet_seed11/best.pt` inference, run held-out checkpoint evaluation, and compare the regenerated CSV with the paper. None of these checkpoint-based tests has been executed in the current audit.
3. Complete the recorded video, poster, PowerPoint, presentation README/ZIP, and combined project ZIP required by HW4. Add a real viewable video link to the paper only after upload and access testing.
4. If desired, shorten the 17-page paper toward the template’s 7–10 page aim without removing required evidence; that target is an aim, not treated here as a hard cap.
5. Add exact software/library version and milestone-record details if available from the original environment/logs.

## Public links

- Repository: https://github.com/aysegulhilalseyhan/oxford-pet-segmentation-transfer-learning
- Colab notebook: https://colab.research.google.com/github/aysegulhilalseyhan/oxford-pet-segmentation-transfer-learning/blob/main/PetImageSegmentation_Final.ipynb
- Notebook source: https://github.com/aysegulhilalseyhan/oxford-pet-segmentation-transfer-learning/blob/main/PetImageSegmentation_Final.ipynb
- Dataset source/license: https://www.robots.ox.ac.uk/~vgg/data/pets/
- TorchVision dataset loader: https://docs.pytorch.org/vision/main/generated/torchvision.datasets.OxfordIIITPet.html
