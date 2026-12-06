# Matched training configurations and aggregate pixel counts

The original 24 runs use three training recipes and eight seeds (3100–3107).
Join both CSV files on model, seed and domain. The configuration files in
`matched_configs` use the same model and seed. The primary summaries remain
unchanged.

## What the counts mean

Each row of `matched_confusion_matrices.csv` holds one 3 × 3 confusion matrix.
Rows are reference classes and columns are predictions in the order background,
crop, weed. Each cell counts valid pixels after the original dataset-specific
mapping and exclusions. The source is PhenoBench validation (772 images).
CropAndWeed (605), WeedMap (557) and WeedsGalore (26) form the three external
cohorts. Liuyang (138 test patches) is separate. The three-cohort mean is
the arithmetic mean of the three cohort scores. Pooling pixels across
datasets would give a different estimand.

For each class, divide the diagonal count by the sum of the corresponding
row and column minus the diagonal count. Average the three class IoUs to
obtain mIoU. The weed miss rate divides the two off-diagonal counts in the
weed row by the weed row total. The crop-to-weed error divides the crop
row's weed count by the crop row total. Multiply ratios by 100 for percentages.

## Verification and provenance

The export was checked on the original experiment server using stored results.
No training or inference was needed for this verification. The campaign
protocol, completion receipt, results summary, Liuyang summary and checkpoint
manifest were checked against their archived digests. Each configuration,
source result, training history, initialization record, dataset manifest and
terminal checkpoint was checked against the corresponding recorded digest.
All 72 external result files were checked against the historical summary.

Across 50,352 image records, each image ID had to occur exactly once per
run and cohort. Each matrix had to contain nonnegative integer counts and
match the image's true class totals. The reference totals came from
digest-checked validation masks for PhenoBench, archived cohort or audit
records for the three other external datasets and the frozen test manifest
for Liuyang. Aggregates had to match the stored source and three-cohort
matrices. Liuyang counts were summed from the individual records and
cross-checked against the full-cohort and date-specific scores. All three
outcomes and all three-cohort means were checked against the published
seed-level arrays with an absolute tolerance of 1e-8 percentage points.

`matched_matrix_provenance.csv` records original file digests.
The final column identifies the standalone per-image file for the source,
the combined evaluation file for each of the three external cohorts and
the per-run evaluation file for Liuyang. The source per-image files and
the Liuyang evaluation files had no separate digest in the original
summaries. Their digests were computed at export. The original source
aggregates and Liuyang checkpoint and score records provide independent
cross-checks. A hash cannot recover a private file.

## Configuration scope

Each JSON file is a publication copy of one verified training configuration.
All training and scoring parameters have been retained. The source file maps,
the teacher run directory and the CWD implementation path were omitted.
The original source inventory appears in the matched protocol. The CWD
reference commit remains in the configuration. The original configuration
digests in the provenance CSV refer to the unedited records. Use the
release checksum list to verify the distributed copies.

No image, mask, prediction, per-image matrix, local directory, checkpoint
or third-party source file is included in this export. The release's data
access and licensing notes continue to apply.
