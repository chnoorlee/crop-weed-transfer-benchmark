"""Reload a completed checkpoint and compare every prediction with saved PNGs."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from verify_public_results import verify_run, digest
from run_cropandweed_transfer import archived_runner
from cropandweed_transfer_common import write_new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--sam-checkpoint", type=Path)
    args = parser.parse_args()
    if (args.run / "checkpoint_replay.json").exists() or (args.run / "checkpoint_replay_source.py").exists():
        raise FileExistsError("A replay receipt or source already exists; preserve the recorded replay")
    torch.set_num_threads(4)
    receipt, config = verify_run(args.run, args.data_root)
    runner = archived_runner(args.run, config)
    pairs, _ = runner.public_splits(args.data_root, config["dataset"])
    dataset = runner.PublicAgriculture(pairs[config["eval_split"]], config["dataset"], False, config["long_side"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    model = runner.build_model(config["model"], pretrained=False, sam_checkpoint=args.sam_checkpoint)
    checkpoint = torch.load(args.run / "last.pt", map_location="cpu", weights_only=False)
    stored_config = json.loads(json.dumps(checkpoint["config"], allow_nan=False))
    if stored_config != config or checkpoint["epoch"] != config["epochs"]:
        raise ValueError("Checkpoint does not correspond to the final recorded configuration")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model = model.cuda().eval()
    differences = []
    with torch.inference_mode():
        for batch in DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0):
            with torch.autocast("cuda", dtype=torch.float16):
                output = runner.logits(model, batch["image"].cuda())
            predicted = F.interpolate(output.float(), batch["mask"].shape[-2:],
                                      mode="bilinear", align_corners=False).argmax(1).cpu().numpy()[0]
            name = batch["name"][0]
            with Image.open(args.run / "predictions" / "semantics" / (name + ".png")) as image:
                stored = np.asarray(image)
            differences.append({"name": name, "different_pixels": int(np.count_nonzero(predicted != stored))})
    total = sum(row["different_pixels"] for row in differences)
    report = {"status": "passed" if total == 0 else "failed", "different_pixels": total,
              "images": len(differences), "per_image": differences,
              "checkpoint_sha256": receipt["checkpoint_sha256"], "config_sha256": digest(args.run / "config.json"),
              "device": torch.cuda.get_device_name(0), "precision": "AMP FP16",
              "model_implementation": "hash-checked training-source archive",
              "configuration_comparison": "JSON representation; integer label keys become strings",
              "replay_source_sha256": digest(__file__),
              "checked_utc": datetime.now(timezone.utc).isoformat()}
    shutil.copyfile(__file__, args.run / "checkpoint_replay_source.py")
    write_new(args.run / "checkpoint_replay.json", report)
    if total:
        raise AssertionError(f"Reloaded checkpoint differs on {total} pixels")
    print(json.dumps({k: v for k, v in report.items() if k != "per_image"}, indent=2))


if __name__ == "__main__":
    main()
