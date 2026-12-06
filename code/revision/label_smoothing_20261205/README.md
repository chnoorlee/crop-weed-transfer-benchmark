# Label smoothing addendum

Use only on the original Linux CUDA server, from the project root. Read
`PROTOCOL.md` before starting. The scripts have no embedded credentials,
network destinations or job submission logic. No original training job is
launched. The historical project and its data must already be available.

Use the original Python 3.13.3 environment with PyTorch 2.7.1+cu126,
torchvision 0.22.1+cu126, CUDA 12.6, cuDNN 90501, RTX 4090, Pillow, NumPy,
cached MobileNet V3 Large ImageNet V1 weights and the original repository
dependencies including frozen `_vendor`. The original validator checks the
teacher archive, SAM weights, PhenoBench files, external receipts, campaign
protocol, frozen tree and all 24 training records, including the final
checkpoints. These historical inputs are read-only. Preserve exact file
bytes when transferring evidence. Use the default historical campaign
`results/cea_matched_fp32_v1` or supply `--campaign PATH` on each command.

The archived runner checks all three accelerators at every stage, including
preparation and evaluation. Export three distinct, available RTX 4090 UUIDs in
seed order (3100, 3101, 3102). Set GPU_A, GPU_B and GPU_C from the UUID column
of the host's GPU inventory. Each training child sees only its assigned GPU.
The preflight requires the original campaign's summary.json and the unchanged
Liuyang evaluator even for a three-cohort run. Work from the project root.

```bash
export CUDA_VISIBLE_DEVICES="${GPU_A:?},${GPU_B:?},${GPU_C:?}"
runner=code/revision/label_smoothing_20261205/run.py
python -u "$runner" all
```

Alternatively run these stages in order with the same arguments for paths.
The first command verifies and freezes only. Use a fresh output directory.

```bash
python -u "$runner" prepare
python -u "$runner" train --resume
python -u "$runner" evaluate
```

Supply `--output PATH` consistently to change the default
`results/cea_ls010_20261205`. The trainer retains its internal
`student_supervised` architecture key. The addendum protocol, config field
`label_smoothing`, frozen code and paired summaries identify the new arm.
Historical scores come from the byte-verified
`matched_matrix_summary_20261203.json` in
`paper/CEA_revision_20261127_selection/provenance` or the campaign's identical
`summary.json`. Use `--provenance DIR` to point to relocated receipts.
If the audited WeedMap archive moved, supply `--weedmap-archive FILE`.
Original per-image records are checked where retained. The primary summary
marks each pairing supported by aggregate evidence alone.

To include or subsequently complete Liuyang, use

```bash
python -u "$runner" evaluate --liuyang-root "$LIUYANG_ROOT" --provenance "$PROVENANCE"
```

The root must contain the manifest's `data_std` tree. The provenance directory
must include `liuyang_summary_20261204.json`,
`liuyang_checkpoint_manifest_20261204.json`, `liuyang_test_manifest_20261204.csv`
and the unchanged 649,757,620-byte Liuyang v1.0.0 archive named `liuyang.zip`.
The original ZIP digest is recorded in paired.py. The evaluator checks all 276
test files against the ZIP, both dimensions and all four mask pixel counts.
Keep the original `code/revision/evaluate_liuyang.py` available for this step.
Omit the root when data are absent. The historical pending receipt records
the omission at primary analysis. A subsequent complete `liuyang_summary.json`
supersedes it. The earlier Liuyang evaluation did not retain all backend flags.
The additional evaluation uses the three-cohort backend settings.

Read `primary_summary.json` and `liuyang_summary.json` separately. The gate
`training_complete.json` retains the pairing checks and execution timings.
On failure, inspect `failures.log` and the numbered logs before retrying
`train --resume` or `all --resume`. A valid checkpoint is required to resume
an interrupted seed. Preserve the directory if a fresh attempt is necessary.
An existing lock requires operator verification that the job has stopped.
Keep raw logs and command receipts private because they may carry host paths.
