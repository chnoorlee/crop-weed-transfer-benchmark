"""Run the fixed CropAndWeed adaptation control from its input directory."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision
from torchvision.transforms import functional as TF


ROOT = Path.cwd()
DATA = ROOT.parent / "data" / "CropAndWeedTransfer-v1"
PROTOCOL = json.loads((ROOT / "protocol.json").read_text())
ARMS = ("supervised", "constrained", "adapted")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def datasets():
    check(digest(ROOT / "verification.json") == PROTOCOL["verification_sha256"], "input ledger")
    check(digest(DATA / "cohort.json") == PROTOCOL["cohort_sha256"], "cohort")
    rows = json.loads((ROOT / "verification.json").read_text())["files"]
    train = [r for r in rows if r["session"] in PROTOCOL["selection_groups"]]
    test = [r for r in rows if r["session"] in PROTOCOL["test_groups"]]
    check(len(train) == 52 and len(test) == 553 and len(rows) == 605, "split size")
    check(len({r["id"] for r in train + test}) == 605, "image overlap")
    check(not set(PROTOCOL["selection_groups"]) & set(PROTOCOL["test_groups"]), "session overlap")
    return train, test


def prepare():
    train, test = datasets()
    for row in train + test:
        name = row["id"]
        check(digest(DATA / "images" / (name + ".jpg")) == row["image_sha256"], name)
        check(digest(DATA / "semantics" / (name + ".png")) == row["mask_sha256"], name)
    for arm, identity in PROTOCOL["sources"].items():
        for suffix, key in [(".pt", "checkpoint_sha256"), ("_architecture.py", "architecture_sha256"),
                            ("_historical.json", "archive_per_session_sha256")]:
            check(digest(ROOT / (arm + suffix)) == identity[key], arm + suffix)
    save(ROOT / "inputs_verified.json", {"protocol": digest(ROOT / "protocol.json"),
         "runner": digest(Path(__file__)), "train_images":52, "test_images":553})


def load_model(recipe, seed):
    arm = f"{recipe}_seed{seed}"
    spec = importlib.util.spec_from_file_location(arm, ROOT / (arm + "_architecture.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.SegFieldStudent(num_classes=3, pretrained=False)
    saved = torch.load(ROOT / (arm + ".pt"), map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model.eval().cuda()


def rgb(row):
    with Image.open(DATA / "images" / (row["id"] + ".jpg")) as img:
        check(img.size == (1920, 1088) and img.mode == "RGB", row["id"])
        x = TF.to_tensor(TF.resize(img, (288,512), antialias=True))
    return TF.normalize(x, (0.485,0.456,0.406), (0.229,0.224,0.225))


def fit(model, rows, seed):
    model.requires_grad_(False)
    for name in PROTOCOL["trainable"]:
        getattr(model, name).requires_grad_(True)
    weights = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(weights, lr=PROTOCOL["learning_rate"], weight_decay=PROTOCOL["weight_decay"])
    rng = torch.Generator().manual_seed(seed)
    x = torch.stack([rgb(r) for r in rows]).cuda()
    masks = []
    for row in rows:
        with Image.open(DATA / "semantics" / (row["id"] + ".png")) as image:
            masks.append(torch.from_numpy(np.array(image.resize((512,288), Image.Resampling.NEAREST))))
    y = torch.stack(masks).long().cuda()
    torch.cuda.synchronize()
    start = time.perf_counter()
    losses = []
    for epoch in range(PROTOCOL["epochs"]):
        for ix in torch.randperm(len(rows), generator=rng).split(PROTOCOL["batch_size"]):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[ix])["logits"], y[ix], ignore_index=255)
            check(torch.isfinite(loss).item(), "nonfinite training loss")
            loss.backward()
            opt.step()
            losses.append(loss.item())
    torch.cuda.synchronize()
    check(len(losses) == 130, "training updates")
    return {"trainable_parameters":sum(p.numel() for p in weights), "updates":len(losses),
            "optimizer_loop_seconds":time.perf_counter()-start, "loss":losses}


def run(seed):
    check(seed in PROTOCOL["train_seeds"], "unregistered seed")
    receipt = json.loads((ROOT / "inputs_verified.json").read_text())
    check(receipt["protocol"] == digest(ROOT / "protocol.json") and
          receipt["runner"] == digest(Path(__file__)), "preflight changed")
    train, test = datasets()
    dest = ROOT / f"seed{seed}"
    dest.mkdir()
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    models = {arm:load_model(PROTOCOL["selected"] if arm=="constrained" else "student_supervised",seed)
              for arm in ARMS}
    history = fit(models["adapted"], train, seed)
    history.update(seed=seed, torch=torch.__version__, torchvision=torchvision.__version__,
                   gpu=torch.cuda.get_device_name(), device_id=os.environ["CUDA_VISIBLE_DEVICES"],
                   cuda=torch.version.cuda, host=socket.gethostname(), protocol=receipt["protocol"])
    torch.save(models["adapted"].state_dict(), dest / "adapted.pt")
    history["adapted_sha256"] = digest(dest / "adapted.pt")
    save(dest / "training.json", history)
    print(f"seed {seed} finished 130 updates", flush=True)
    for arm in ARMS:
        (dest / arm).mkdir()
    records = []
    with torch.inference_mode():
        for i, row in enumerate(test, 1):
            x = rgb(row).unsqueeze(0).cuda()
            with Image.open(DATA / "semantics" / (row["id"]+".png")) as im:
                truth = torch.from_numpy(np.array(im)).cuda()
            valid = truth != 255
            counted = {}
            for arm, model in models.items():
                with torch.autocast("cuda",dtype=torch.float16):
                    logits = model(x)["logits"]
                check(torch.isfinite(logits).all().item(), "nonfinite evaluation logits")
                pred = F.interpolate(logits.float(), truth.shape, mode="bilinear", align_corners=False).argmax(1)[0].byte()
                # A sentinel bin keeps ignored labels out of all nine cells.
                encoded = torch.where(valid, 3*truth + pred, 9)
                counts = torch.bincount(encoded.flatten().long(), minlength=10)
                check(counts[9].item() == row["pixel_counts"]["255"], row["id"])
                counted[arm] = counts[:9].reshape(3,3).tolist()
                Image.fromarray(pred.cpu().numpy()).save(dest / arm / (row["id"]+".png"), compress_level=1)
            records.append({"id":row["id"],"session":row["session"],"matrices":counted})
            if i % 100 == 0:
                print(f"seed {seed}: {i}/{len(test)} held-out images", flush=True)
    save(dest / "per_image.json", records)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        run(int(sys.argv[1]))
