# Four-session adaptation on CropAndWeed

Supplement to “Knowledge distillation for crop–weed segmentation: how model rankings change across datasets”, Supplementary Table S4.15. This archive documents a separate experiment completed after release v1.1.0 (https://doi.org/10.5281/zenodo.24886421).

## Recalculate the published results

Extract the ZIP and run:

    python summarize_counts.py

The command uses the Python standard library. It checks the held-out image identities and ground-truth support, adds the integer counts across images within each seed, verifies the saved cohort scores, and prints the three-seed means. Matrix rows denote ground truth and columns denote prediction. Class order is background, crop, weed. Label 255 is ignored. The mIoU score averages the three class IoUs. Weed miss is one minus weed recall. Crop-to-weed error is the fraction of annotated crop pixels labelled as weed.

## Records and methods

The first archived four-session draw allocated 52 images to calibration and 553 images from 44 other sessions to testing. All arms use the same images. The constrained selector used the calibration labels to select frozen all-boundary KD from six candidates. The adapted arm started from each of the three supervised 30-epoch source checkpoints and updated the fusion block and classifier using the 52 calibration images. The supervised arm is a concurrent frozen rerun of the same source checkpoints. All three test arms are evaluated at native label resolution.

- protocol.json fixes the partition, checkpoint identities and training schedule. verification.json lists all 605 image IDs, acquisition groups, class supports and input digests.
- seed0, seed1 and seed2 contain the per-image confusion counts and training logs. summary.json contains the pooled counts, per-seed scores and cross-seed means. The six historical per-session score files support the frozen-rerun comparison. The logs omit the host identifier and device UUID.
- run_control.py is the training and inference script. The six architecture source files correspond to the six original checkpoints. verify_control.py independently recounts saved native-resolution predictions on CPU against the source annotations. All 4,977 prediction masks matched. inputs_verified.json records input validation.

## Rerun from the original inputs

Full model replay requires the six matching source checkpoints specified in protocol.json and the provider's CropAndWeed data mapped to the three study classes. Obtain the original inputs separately. The archive contains neither images nor model weights. The counts-only command above is self-contained.

For model replay use a fresh run directory containing the top-level scripts, protocol, verification ledger, original checkpoint files, architecture files and historical score files. Leave the packaged seed output directories in the unmodified copy of the archive. Place the mapped data in the sibling directory ../data/CropAndWeedTransfer-v1 with cohort.json, images and semantics. Use PyTorch 2.8.0 with CUDA 12.8, torchvision 0.23.0, NumPy and Pillow. Set CUDA_VISIBLE_DEVICES to one healthy GPU. From the fresh run directory execute:

    python run_control.py prepare
    python run_control.py 0
    python run_control.py 1
    python run_control.py 2
    python verify_control.py
    python summarize_counts.py

The recorded hardware was one NVIDIA GeForce RTX 4090. The three seeds share one target partition. Variation across seeds measures training variability on that partition.
