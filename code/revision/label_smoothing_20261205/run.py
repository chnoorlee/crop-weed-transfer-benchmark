"""Launch only the three additional supervised label-smoothing runs on Linux."""

import argparse
import code as _stdlib_code  # Load before the project's code/ directory enters sys.path.
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import platform
from pathlib import Path
import shutil
import sys
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import cea_matched_campaign as camp
from run_horizon_campaign import execute, read_json, sha256, utc_now, write_json
from summarize_horizon import execution_receipt, outcomes

SEEDS = (3100, 3101, 3102)
SUP = "student_supervised"
LS = "student_label_smoothing_010"
BASE = "scripts/run_public_baseline.py"
PROTOCOL = "b71afe6b3e1c2725c2960cf31dbe2ef8f2ca04633832c8a938bf1476e3e94c0a"
GATE = "5bca329dd58a761663671ca86f3042d4aef6a6d8124d17e7960b111fd2c46303"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def training_dir(root, model, seed):
    return root / "train" / model / f"seed{seed}"


def patched_trainer(old):
    source = (old / "frozen_code" / BASE).read_bytes()
    anchor = b"loss = F.cross_entropy(prediction_logits, mask)\n            if not torch.isfinite(loss):"
    loss = b'"loss": "unweighted CE",\n              "schedule":'
    require(source.count(anchor) == source.count(loss) == 1, "Unexpected frozen CE context")
    return source.replace(anchor, anchor.replace(b", mask)", b", mask, label_smoothing=0.1)")).replace(
        loss, b'"loss": "unweighted CE", "label_smoothing": 0.1,\n              "schedule":')


def freeze(old, out):
    require(sha256(old / "protocol.json") == PROTOCOL, "Historical protocol changed")
    require(sha256(old / "training_matrix_complete.json") == GATE, "Historical receipt changed")
    original = camp.validate_protocol(old)
    require(camp.validate_matrix(old, original) == read_json(old / "training_matrix_complete.json"),
            "Historical training matrix differs")
    for name in ("cea_matched_campaign", "run_horizon_campaign", "summarize_horizon",
                 "evaluate_horizon", "evaluate_cea_matched"):
        rel = f"revision/{name}.py"
        require(sha256(camp.ROOT / "code" / rel) == original["source_sha256"][rel], rel)
    trainer = patched_trainer(old)
    files = dict(original["source_sha256"])
    files[BASE] = hashlib.sha256(trainer).hexdigest()
    spec = {"arm": LS, "seeds": list(SEEDS), "label_smoothing": 0.1,
            "historical_protocol_sha256": PROTOCOL, "historical_gate_sha256": GATE,
            "source_sha256": files,
            "addendum_sha256": {n: sha256(HERE / n) for n in ("PROTOCOL.md", "run.py", "paired.py")}}
    frozen = out / "frozen_code"
    plan = out / "protocol.json"
    if not plan.exists():
        shutil.copytree(old / "frozen_code", frozen, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (frozen / BASE).write_bytes(trainer)
        write_json(plan, dict(spec, frozen_utc=utc_now()))
    stored = read_json(plan)
    stored.pop("frozen_utc")
    require(stored == spec and camp.inventory(frozen) == files, "Frozen addendum changed")
    return original, dict(original, source_sha256=files)


def source_support(run):
    metrics = read_json(run / "result.json")["metrics"]
    rows = read_json(run / "per_image.json")
    expected = [Path(r["image"]).stem for r in read_json(run / "dataset_manifest.json")["splits"]["val"]]
    require(len(rows) == len(set(expected)) == len(expected) == 772
            and [r["name"] for r in rows] == expected, "Source validation IDs or order differ")
    total = [[0] * 3 for _ in range(3)]
    signature = []
    for row in rows:
        cm = row["confusion_matrix"]
        require(len(cm) == 3 and all(len(r) == 3 for r in cm)
                and all(type(x) is int and x >= 0 for r in cm for x in r), "Invalid source matrix")
        counts = tuple(map(sum, cm))
        require(sum(counts) == row["valid_pixels"], "Source pixel count differs")
        signature.append((row["name"], counts))
        for i in range(3):
            for j in range(3):
                total[i][j] += cm[i][j]
    require(total == metrics["confusion_matrix"], "Source aggregates differ")
    return signature


def preflight(old, original):
    from paired import MATCHED, LIU_CODE, EVALUATOR_SOURCES, checked
    import torch
    import torchvision
    summary = checked(old / "summary.json", MATCHED)
    require(summary["training_gate"] == read_json(old / "training_matrix_complete.json")
            and summary["status"] == "complete", "Reference incomplete")
    for rel in EVALUATOR_SOURCES:
        require(sha256(camp.ROOT / "code" / rel) == original["source_sha256"][rel], rel)
    require(sha256(camp.ROOT / "code/revision/evaluate_liuyang.py") == LIU_CODE, "Liuyang code differs")
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    require(len(devices) == len(set(devices)) == len(SEEDS) == torch.cuda.device_count()
            and all(d.startswith("GPU-") for d in devices), "Expose three distinct GPUs by UUID")
    for i, seed in enumerate(SEEDS):
        ref = training_dir(old, SUP, seed)
        env = read_json(ref / "environment.json")
        runtime = (platform.python_version(), torch.__version__, torchvision.__version__,
                   torch.version.cuda, torch.backends.cudnn.version(), torch.cuda.get_device_name(i),
                   torch.cuda.get_device_properties(i).total_memory, platform.platform())
        require(runtime == tuple(env[k] for k in camp.ENVIRONMENT_FIELDS), "Training environment differs")
        source_support(ref)


def validate_pair(old, out, seed, original, modified):
    ref = training_dir(old, SUP, seed)
    new = training_dir(out, SUP, seed)
    baseline = camp.validate_run(ref, SUP, seed, original)
    current = camp.validate_run(new, SUP, seed, modified)
    for key in ("initialization", "sample_order", "runtime"):
        require(current[key] == baseline[key], f"Seed {seed} mismatch in {key}")
    config = read_json(ref / "config.json")
    config.update(label_smoothing=0.1, source_sha256=read_json(new / "config.json")["source_sha256"])
    require(config == read_json(new / "config.json"), "Unexpected supervised configuration change")
    outcomes(read_json(new / "result.json")["metrics"])
    require(source_support(new) == source_support(ref), "Source ground truth differs")
    current["execution"] = execution_receipt(out, SUP, seed, validated_result=True)
    current["reference_result_sha256"] = baseline["result_sha256"]
    return current


def train(old, out, original, modified):
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    def train_seed(seed, device):
        env = dict(os.environ, PYTHONPATH=str(out / "frozen_code/_vendor"), PYTHONUNBUFFERED="1",
                   CUDA_VISIBLE_DEVICES=device)
        run = training_dir(out, SUP, seed)
        if not (run / "result.json").exists():
            require(shutil.disk_usage(out).free >= camp.MIN_FREE_BYTES, "Insufficient space")
            args = camp.command(out, SUP, seed)
            if run.exists():
                require((run / "last.pt").is_file(), "No resumable checkpoint. Preserve failed run.")
                args.append("--resume")
            attempt = len(list(logs.glob(f"{SUP}_seed{seed}_attempt*.json"))) + 1
            stem = logs / f"{SUP}_seed{seed}_attempt{attempt}"
            print(utc_now(), LS, seed, attempt, flush=True)
            execute(args, stem.with_suffix(".log"), stem.with_suffix(".json"), env)
        validate_pair(old, out, seed, original, modified)

    with ThreadPoolExecutor(max_workers=len(SEEDS)) as pool:
        list(pool.map(train_seed, SEEDS, os.environ["CUDA_VISIBLE_DEVICES"].split(",")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train", "evaluate", "all"))
    parser.add_argument("--campaign", type=Path, default=camp.DEFAULT)
    parser.add_argument("--output", type=Path, default=camp.ROOT / "results/cea_ls010_20261205")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--liuyang-root", type=Path)
    parser.add_argument("--provenance", type=Path, default=camp.ROOT /
                        "paper/CEA_revision_20261127_selection/provenance")
    parser.add_argument("--weedmap-archive", type=Path)
    args = parser.parse_args()
    require(sys.platform == "linux", "Run only in the original Linux server environment")
    old, out = args.campaign.resolve(), args.output.resolve()
    require(old != out and old not in out.parents and out not in old.parents, "Separate outputs required")
    if args.resume or args.action == "evaluate":
        require((out / "protocol.json").is_file(), "No existing addendum")
    else:
        out.mkdir(parents=True, exist_ok=False)
    lock = out / "campaign.lock"
    with lock.open("x") as stream:
        stream.write(str(os.getpid()))
    try:
        original, modified = freeze(old, out)
        print("Frozen", sha256(out / "protocol.json"), flush=True)
        preflight(old, original)
        if args.action == "prepare":
            return
        if args.action in ("train", "all"):
            train(old, out, original, modified)
        original, modified = freeze(old, out)
        pairs = {str(s): validate_pair(old, out, s, original, modified) for s in SEEDS}
        gate = {"arm": LS, "protocol_sha256": sha256(out / "protocol.json"), "pairs": pairs}
        receipt = out / "training_complete.json"
        if not receipt.exists():
            write_json(receipt, gate)
        require(read_json(receipt) == json.loads(json.dumps(gate)), "Training receipt changed")
        if args.action in ("evaluate", "all"):
            from paired import evaluate
            evaluate(args, old, out, original, gate)
        print("Completed", args.action, flush=True)
    except BaseException:
        with (out / "failures.log").open("a", encoding="utf-8") as stream:
            print(utc_now(), file=stream)
            traceback.print_exc(file=stream)
        raise
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
