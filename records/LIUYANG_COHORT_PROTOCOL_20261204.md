# Liuyang independent public cohort: pre-registered evaluation protocol

Status: frozen before inference on 4 December 2026.

## Dataset and role

- Dataset: Liuyang UAV Tobacco Crop-Weed Segmentation Dataset, version 1.0.0
  (Li et al., 2026), DOI 10.5281/zenodo.22253842, CC BY 4.0.
- Archive: `Liuyang_Annotated_Dataset_v1.0.0.zip`, 649,757,620 bytes,
  SHA-256 f7d10e8595951226f082aa585eb4783cc60f24c730f8321897d29bd9ea3a71de.
- Role: an independent public cohort acquired by third parties on tobacco
  fields in Liuyang, China, on 13 April, 23 April and 10 May 2026. It is not
  author-collected field validation and is reported separately from the
  original three-cohort macro.

## Cohort and exclusions

- Primary cohort: the dataset's official test split, 138 annotated patches
  (36 from 2026-04-13, 47 from 2026-04-23, 55 from 2026-05-10).
- Excluded before inference: the 2026-05-27 qualitative dense-canopy stress
  images, which the dataset itself excludes from quantitative evaluation;
  no other patch is excluded.
- All 24 terminal checkpoints from the eight-seed matched matrix are scored
  once; no checkpoint, threshold, class weight or input size is selected on
  this cohort.

## Inference

- RGB input resized to 384 x 512 (height x width) with torchvision bilinear
  antialias, then ImageNet mean/std normalization. This preserves the 4:3
  patch aspect ratio (1344 x 1008) and matches the WeedMap external-cohort
  geometry.
- Student logits are bilinearly resized to the native annotation grid and
  argmaxed; no test-time augmentation, tiling or postprocessing.
- Class mapping: dataset background -> 0, tobacco -> 1, weed -> 2; any
  ignore/void label is excluded from the confusion matrix.

## Endpoints

- Primary: pooled three-class mIoU on the 138 test patches, per checkpoint.
- Secondary: weed miss (one minus weed recall) and crop-to-weed error
  (ground-truth crop pixels predicted weed), with identical denominators
  across recipes and seeds.
- Reported: per-arm mean and sample SD across eight seeds; paired
  uniform-minus-supervised and CWD-minus-supervised contrasts with
  unadjusted two-sided 95% Student-t intervals (df=7); per-date descriptive
  results; source-selected recipe versus the cohort's external-mean oracle.
- These intervals describe training-seed variation on one fixed public
  cohort, not new farms or seasons.

## Provenance

- Archive SHA-256 and dataset DOI above; split manifest and per-image
  confusion matrices retained with the revision.
- The dataset licence permits research use with attribution; derived
  confusion matrices and aggregate results are reported, not redistributed
  imagery.
