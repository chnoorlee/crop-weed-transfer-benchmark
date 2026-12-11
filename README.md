# Crop–weed segmentation across datasets

[Training protocol](records/matched_matrix_protocol_20261203.json) · [Seed-level scores](records/matched_per_seed.csv) · [Liuyang scores](records/liuyang_per_seed.csv) · [Dataset indices](splits) · [Citation](CITATION.cff)

The v1.1.0 benchmark covers a matched comparison of three training methods, a separate evaluation on tobacco images from Liuyang and an exploratory label smoothing control. The counts support an independent check of the reported scores and paired differences. The original images and weights are distributed separately under their providers’ terms.

## Four-session CropAndWeed adaptation (v1.2.0)

The [adaptation folder](adaptation/CropAndWeed) contains the training and evaluation scripts, the fixed split, the training logs and the per-image confusion counts. The three source seeds each used 52 labelled images from four acquisition sessions. All three arms were evaluated on the same 553 images from 44 held-out sessions. From the repository root, run `python adaptation/CropAndWeed/summarize_counts.py` to reproduce the three-seed means from the released counts.

The [v1.2.0 release asset](https://github.com/chnoorlee/crop-weed-transfer-benchmark/releases/download/v1.2.0/CropAndWeed_adaptation.zip) contains the adaptation material alone. The earlier benchmark archive, including its 135 cohort matrices, remains available in [v1.1.0](https://doi.org/10.5281/zenodo.24886421).

## Recalculate the scores

Run `python verify_scores.py` from the repository root with Python 3.11 or later. The script uses only the standard library. It reads the 120 cohort-level confusion matrices in `records/matched_confusion_matrices.csv` and checks both per-seed tables and the corresponding JSON summaries. Use `--records PATH` to specify another records directory.

Rows denote the true class and columns the prediction. The script computes the mean IoU of background, crop and weed, the fraction of weed pixels missed and the fraction of crop pixels classified as weed. The external mean weights CropAndWeed, WeedMap and WeedsGalore equally. Liuyang is reported separately.

Run `python verify_scores.py --smoothing` to include the 15 matrices in `records/ls_confusion_matrices.csv` and check both `ls_primary_summary.json` and `ls_liuyang_summary.json`. This comparison uses seeds 3100–3102 for all four methods. The main comparison uses seeds 3100–3107.

The unadjusted 95% Student's t intervals use the sample standard deviation of paired seed differences within fixed cohorts. The script exits with a nonzero status for missing records or score discrepancies larger than 1e-8 percentage points. These aggregate checks cannot verify per-image predictions or the Liuyang stage breakdown.

See [the matrix notes](records/MATCHED_MATRICES.md) for details on how 50,352 image records were checked against the cohort definitions and aggregated for the original 24 runs.

## Main experiment

The frozen design in records/matched_matrix_protocol_20261203.json specifies three student recipes, eight paired seeds (3100 through 3107), 60 epochs and 21,120 successful updates per run. The supervised, uniform logit distillation and channel-wise distillation students use the same PhenoBench training and validation lists. The three-cohort mean gives equal weight to CropAndWeed, WeedMap and WeedsGalore. Liuyang is evaluated separately.

The matched completion receipt and results summary identify the 24 runs. The Liuyang checkpoint manifest lists the same model and seed pairs with terminal checkpoint digests. The Liuyang protocol, separate summary and original test manifest accompany them. The archived teacher configuration, result, dataset manifest and checkpoint replay record are under results/real/phenobench_teachers_v1/sam_faa_logit_bce_seed0. The [24 individual training configurations](records/matched_configs) retain the training parameters. Server paths and source file maps were removed from these copies.

## Label smoothing control

The [addendum](code/revision/label_smoothing_20261205/PROTOCOL.md) was specified after the eight-seed results had been examined. It uses the first three seeds of that comparison. Only the supervised cross-entropy target changes, mixing the one-hot label with a uniform distribution in proportions of 0.9 and 0.1. Each smoothed student uses the same initial parameters and example order as its supervised counterpart. See the [runner instructions](code/revision/label_smoothing_20261205/README.md) for the historical inputs and checks.

The released smoothing records contain the three training configurations, 15 aggregate matrices, their provenance and both score summaries. The server-side audit checked all 6,294 image records, terminal checkpoint identities and class support. A separate verifier recalculated the scores and paired intervals.

The [frozen protocol](records/ls_protocol.json) retains the server's original clock reading. At launch the host reported 19 October 2026 and the coordinating computer reported 6 December 2026 UTC. The protocol and source digests were recorded before training. Use the run sequence and elapsed process times for this comparison. The host timestamp does not establish a calendar date for registration.

## Per-seed results

Each CSV has one row per model and seed. Join on both columns. The values are percentages copied from the JSON arrays without rounding or recomputation.

- [Matched results](records/matched_per_seed.csv) come from the [matched summary](records/matched_matrix_summary_20261203.json). Each column combines a domain and an outcome from `arm_summaries[model][domain][outcome]`. The corresponding `seeds` array identifies each value. The source is PhenoBench validation. The macro columns reproduce the stored three-cohort means.
- [Liuyang results](records/liuyang_per_seed.csv) come from the [Liuyang summary](records/liuyang_summary_20261204.json). Each `arm_summaries[model][outcome].values` array follows the seed order in [the evaluator](code/revision/evaluate_liuyang.py), defined as 3100 through 3107 in [the campaign script](code/revision/cea_matched_campaign.py). Stage-specific results remain in the JSON.

## Source and environment

Keep the code directory structure. STATIC_INVENTORY.json identifies the source files checked against the frozen campaign and the later Liuyang evaluation script. The source set contains the implementation used for teacher inference in that campaign. Older controls and optional baselines have other prerequisites. The historical protocol lists additional files, including third-party code, tests and cache entries. Its inventory describes the original archive.

Use Python 3.11 or later for hashlib.file_digest. Read [code/requirements.txt](code/requirements.txt) and [requirements-extra.txt](requirements-extra.txt) for the main dependencies. Optional SegFormer dependencies appear in code/requirements-segformer.txt. The external evaluation summary records PyTorch 2.7.1+cu126, torchvision 0.22.1+cu126, CUDA 12.6, cuDNN 90501 and an NVIDIA GeForce RTX 4090. Package versions outside the recorded runtime remain unpinned. No clean-environment installation was tested.

The teacher requires Meta's Segment Anything package and ViT-B checkpoint. The historical third-party source copy differs from the upstream comparison revision dca509fe793f601edb92606367a655c15ac00fdf and is omitted. Consult https://github.com/facebookresearch/segment-anything for the upstream implementation and its Apache 2.0 terms. A fresh installation has no established byte equivalence to the original third-party tree. Student initialization uses torchvision MobileNet_V3_Large_Weights.IMAGENET1K_V1.

## Entry points and required inputs

**This release alone cannot reproduce training or checkpoint evaluation.** These commands describe the archived workflow. Before execution, restore the authorized data, weights and original validation records at the project-relative paths given in the protocol. The original teacher directory must include last.pt and source_archive in addition to the four supplied JSON files. The SAM checkpoint belongs under weights. Restore the PhenoBench images and labels and the nine external audit and cohort records specified by external_data_receipt_sha256. The split CSV files are index projections for comparison, not substitutes for full audit records. Historical checkpoint verification also depends on the original frozen tree, run directories, initialization records and training histories.

    python code/revision/cea_matched_campaign.py prepare --dry-run
    python code/revision/cea_matched_campaign.py prepare
    python code/revision/cea_matched_campaign.py train
    python code/revision/cea_matched_campaign.py validate
    python code/revision/evaluate_cea_matched.py --weedmap-archive PATH_TO_TILES_ZIP
    python code/revision/evaluate_liuyang.py --data-root LIUYANG_ROOT --manifest records/liuyang_test_manifest_20261204.csv --output LIUYANG_OUTPUT

Use a fresh campaign directory for a new execution. The default is results/cea_matched_fp32_v1. Supply the same --campaign argument to all stages for a different location. The Liuyang data root must contain the data_std paths in the manifest. That evaluator checks mask dimensions and pixel counts. Training uses scripts/run_public_baseline.py under the frozen code tree. Historical CWFID, ACRE and UAV Sorghum workflows have additional cohort, protocol and checkpoint requirements. The latter two use code/scripts/run_acre_source_only.py and code/revision/evaluate_sorghum.py. They are separate from the 24-run comparison.

## Index provenance and attribution

Each CSV in splits preserves the stored row order within each split or cohort. Read all identifiers as strings, including leading zeros. The source files, digests, field selections and row counts are recorded in splits/sources.json. Only existing split assignments and recorded inclusion flags were used. A list with no split column denotes the evaluation cohort used in this study. It creates no new training or test partition.

- PhenoBench, Weyler et al. (2024), https://doi.org/10.1109/TPAMI.2024.3419548. Official train 1,407 and val 772, with image paths as IDs. Source terms, the teacher dataset manifest and the extracted index are CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/.
- CWFID, Haug and Ostermann (2015), https://github.com/cwfid/dataset. Recorded 40 train and 20 test. The project removed the overlapping image 028 from test. The upstream dataset is restricted to non-commercial research.
- CropAndWeed, Steininger et al. (2023), WACV, pp. 3729–3738. Study membership for 605 images from 48 sessions. Non-commercial use and redistribution limits apply to the dataset. See https://github.com/cropandweed/cropandweed-dataset#licence. The index records only the project's selected identifiers and session keys. The source dataset and its derivatives are restricted to non-commercial use. See the [original licence](https://github.com/cropandweed/cropandweed-dataset/blob/main/LICENCE).
- WeedMap, Sa et al. (2018), https://doi.org/10.3390/rs10091423. The archived inclusion flag selects 557 of 970 entries.
- WeedsGalore, Celikkan et al. (2025), WACV, pp. 4767–4777. Upstream split order has 104 train, 26 val and 26 test IDs. The matched external cohort uses test only. ID projection under CC BY 4.0, https://creativecommons.org/licenses/by/4.0/.
- ACRE, Bertoglio et al. (2025), https://doi.org/10.1007/978-3-031-74633-8_21. The archived inclusion flag retains 997 of 1,000 entries. Batch identifiers preserve the acquisition grouping.
- UAV Sorghum v5, Genze, Ajekwe, Grieb and Grimm (2023), https://doi.org/10.17632/4hh45vkp38.5. All 21 archived capture IDs retain the original subset and growth-stage fields. The dataset record lists the MIT licence.
- Liuyang UAV Tobacco Crop-Weed Segmentation Dataset v1.0.0, Li, S., Song, Y., Peng, J., Zhou, Z., Duan, M. and Liang, J. (2026), https://doi.org/10.5281/zenodo.22253842. The index selects four fields from the official quantitative manifests. It contains 759 train, 121 val and 138 test IDs. Only the 138 test patches from 16 parent images entered this study. The test manifest in records is byte-identical to the published manifest retained with the study. Both the projection and test manifest carry CC BY 4.0, https://creativecommons.org/licenses/by/4.0/.

## Scope and checks

LICENSE contains the repository's MIT notice for original project contributions. Each data provider retains its own terms. Obtain imagery, masks, annotation archives, pretrained tensors, model weights and historical checkpoints from authorized sources. None is embedded here. Additional historical analysis, third-party code and complete raw experiment logs fall outside this release. The original training runs have not been repeated for this distribution. The public score check uses aggregate counts and needs no external data or GPU.

SHA256SUMS.txt covers all other members. Verify from the extracted root with sha256sum -c SHA256SUMS.txt.
