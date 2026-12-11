"""Independently recount the saved PNG masks on the server CPU."""

import hashlib
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image


ROOT = Path.cwd()
ARMS = ("supervised", "constrained", "adapted")


def read(path):
    return json.loads(path.read_text())


def score(cm):
    diag = cm.diagonal()
    gt = cm.sum(axis=1)
    return {"miou": float((diag / (gt + cm.sum(axis=0) - diag)).mean() * 100),
            "weed_miss": float((1 - diag[2] / gt[2]) * 100),
            "crop_to_weed": float(cm[1,2] / gt[1] * 100)}


def recount(seed):
    path = ROOT / f"seed{seed}"
    data = ROOT.parent / "data/CropAndWeedTransfer-v1"
    protocol = read(ROOT / "protocol.json")
    metadata = {r["id"]:r for r in read(ROOT / "verification.json")["files"]
                if r["session"] in protocol["test_groups"]}
    records = read(path / "per_image.json")
    if len(records) != 553 or {r["id"] for r in records} != set(metadata):
        raise ValueError("Incomplete or repeated test images")
    history = read(path / "training.json")
    if (history["updates"] != 130 or len(history["loss"]) != 130 or
            hashlib.sha256((path / "adapted.pt").read_bytes()).hexdigest() != history["adapted_sha256"]):
        raise ValueError("Incomplete adaptation")
    total = {arm:np.zeros((3,3),dtype=np.int64) for arm in ARMS}
    for arm in ARMS:
        if {p.stem for p in (path / arm).glob("*.png")} != set(metadata):
            raise ValueError("Unknown or missing prediction")
    for row in records:
        name = row["id"]
        ref = metadata[name]
        if row["session"] != ref["session"]:
            raise ValueError("Session mismatch")
        with Image.open(data / "semantics" / (name+".png")) as img:
            truth = np.array(img)
        if truth.shape != (1088,1920) or truth.dtype != np.uint8:
            raise ValueError("Invalid annotation geometry or type")
        # Encode GT classes by lookup so the ignored class stays outside the 3x3 block.
        base = np.full(256, 9, dtype=np.uint8)
        base[:3] = (0,3,6)
        offset = base[truth]
        for arm in ARMS:
            with Image.open(path / arm / (name+".png")) as img:
                pred = np.array(img)
            if pred.shape != truth.shape or pred.dtype != np.uint8 or pred.max() > 2:
                raise ValueError("Invalid saved labels")
            cells = np.bincount((offset + pred).ravel(), minlength=12)
            cm = cells[:9].reshape(3,3)
            if (cm.tolist() != row["matrices"][arm] or cells[9:].sum() != ref["pixel_counts"]["255"]
                    or cm.sum(1).tolist() != [ref["pixel_counts"][str(i)] for i in range(3)]):
                raise ValueError(f"Count mismatch at {seed} {name} {arm}")
            total[arm] += cm
    result = {"seed":seed,"updated_parameters":history["trainable_parameters"],
              "optimizer_loop_seconds":history["optimizer_loop_seconds"], "arms":{}}
    for arm, cm in total.items():
        result["arms"][arm] = {"confusion":cm.tolist(),"scores":score(cm)}
        if arm != "adapted":
            recipe = "student_supervised" if arm == "supervised" else protocol["selected"]
            rows = read(ROOT / f"{recipe}_seed{seed}_historical.json")
            prior = sum(np.array(rows[g]["confusion_matrix"]) for g in protocol["test_groups"])
            if prior.sum(1).tolist() != cm.sum(1).tolist():
                raise ValueError("Historical and current GT supports differ")
            result["arms"][arm]["historical_scores"] = score(prior)
    print("Validated seed", seed, flush=True)
    return result


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(recount, range(3)))
    means = {arm:{key:float(np.mean([r["arms"][arm]["scores"][key] for r in rows]))
                  for key in ("miou","weed_miss","crop_to_weed")} for arm in ARMS}
    result = {"trial_id":read(ROOT/"protocol.json")["trial_id"], "heldout_images":553,
              "heldout_sessions":44,"verified_saved_masks":len(ARMS)*3*553,
              "seeds":rows, "mean_of_seed_scores":means}
    tmp = ROOT / "summary.tmp"
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    tmp.replace(ROOT / "summary.json")
    print(json.dumps(means,indent=2))
