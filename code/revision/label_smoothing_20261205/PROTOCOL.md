# Teacher-free label smoothing sensitivity analysis | 5 December 2026

This prospective addendum follows inspection of the December 3 matched matrix
and December 4 Liuyang results. It is exploratory. It leaves the original
eight-seed analysis and candidate set unchanged. The first three consecutive
registered seeds (3100, 3101, 3102) define every comparison. No seed, smoothing
strength, checkpoint or cohort will be selected by performance.

Train three SegFieldStudent models from the corresponding supervised starts.
Change only the supervised training CE to PyTorch label_smoothing=0.1. For
each valid pixel the target is 0.9 times its one-hot label plus 0.1 times
the uniform distribution over three classes. Preserve the original default
ignore_index, mask handling, mean reduction and lack of class weights.
There is no teacher. Use the frozen PhenoBench split (1,407 train, 772 val),
ImageNet initialization, 512 long side, horizontal and vertical flips,
two workers, batches of four including the last partial batch, FP32 with
TF32 disabled, AdamW (0.0003, weight decay 0.0001), polynomial decay
(power 0.9), 60 epochs of 352 successful updates each, 21,120 total.
The original trainer includes final-source validation in AMP FP16.

Require the historical matrix receipt, frozen sources, data receipts, all
training artifacts checked by the original validator, and exact within-seed
agreement on initialization and all epoch order hashes. Preserve failed
attempts. No external inference until all three new runs pass. Evaluate only
terminal checkpoints using unchanged scoring and cohort-specific masks.
Reuse the matched historical measurements for supervision, uniform KD and
output CWD with their original seed indices. Keep Liuyang (138 test patches
from one farm) separate. Do not add it to the original macro average.

The primary descriptive contrast is smoothing minus supervision in equal-weight
mean mIoU across CropAndWeed, WeedMap and WeedsGalore. Also report uniform KD
minus smoothing and output CWD minus smoothing. For all contrasts report
source, individual cohorts, macro and Liuyang for three-class mIoU, weed miss
and crop-to-weed. Higher mIoU and lower error rates favor the first arm.
Report all seed values, means, sample SDs and unadjusted two-sided 95% paired
t intervals (df 2, critical value 4.302652729911275) in percentage points.
These describe training-seed variability conditional on fixed cohorts.
Three seeds give imprecise estimates. No equivalence, mechanism, independent
farm generalization or confirmatory superiority claim follows. Report missing
or failed runs as incomplete and withhold pooled conclusions. Retain wall
time separately from the matched update count.
