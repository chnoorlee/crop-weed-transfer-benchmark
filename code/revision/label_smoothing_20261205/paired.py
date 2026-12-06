"""Post-gate analysis for the three additional checkpoints. Called from run.py."""

import hashlib
import math
from pathlib import PurePosixPath
import statistics
import sys
import zipfile

from run import LS, SEEDS, SUP, PROTOCOL, camp, read_json, require, sha256, training_dir, write_json
from evaluate_cea_matched import result_path, validate_external
from evaluate_horizon import EVALUATOR_SOURCES, evaluation_provenance
from summarize_horizon import OUTCOMES, T_CRITICAL_DF2, outcomes

MATCHED = "1301164993eda12b3919abd0f06e34899c3a9c3d350a121185d2e50cb9f9be62"
LIUYANG = "c3d2144d89f147acd079e11b4f2efdb1801481fd4e0ea799f8a771b3273155f0"
CHECKPOINTS = "688fd4cc7a4c3850bb9c58eceaee12bae208ab8d9c19453c059f172aab12d913"
LIU_CODE = "78060949ebca131479f44fcd611e89ad882c1d14bbe603c17f1dceebfe13735e"
LIU_ARCHIVE = "f7d10e8595951226f082aa585eb4783cc60f24c730f8321897d29bd9ea3a71de"


def interval(values):
    require(len(values) == 3 and all(map(math.isfinite, values)), "Incomplete or nonfinite scores")
    mean, sd = statistics.mean(values), statistics.stdev(values)
    half = T_CRITICAL_DF2 * sd / math.sqrt(3)
    return dict(seeds=list(SEEDS), values=values, mean=mean, sd=sd,
                ci95_low=mean - half, ci95_high=mean + half)


def summarize(scores, domains):
    def block(a, b=None):
        return {d: {k: interval([scores[a, s][d][k] - (scores[b, s][d][k] if b else 0)
                                 for s in SEEDS]) for k in OUTCOMES} for d in domains}
    contrasts = [(LS, SUP), (camp.MODELS[1], LS), (camp.MODELS[2], LS)]
    return {"arm_percent": {a: block(a) for a in (*camp.MODELS, LS)},
            "paired_pp": {f"{a}_minus_{b}": block(a, b) for a, b in contrasts},
            "interval_scope": "unadjusted 95% Student t, df=2, seeds conditional on fixed cohorts"}


def save_once(path, payload):
    if path.exists():
        require(read_json(path) == payload, f"Existing result differs: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, payload)


def checked(path, digest):
    require(sha256(path) == digest, f"Reference digest mismatch: {path.name}")
    return read_json(path)


def load_model(out, seed, gate):
    import torch
    from model.cropdistill import SegFieldStudent
    run = training_dir(out, SUP, seed)
    source = checked(run / "result.json", gate["pairs"][str(seed)]["result_sha256"])
    require(sha256(run / "last.pt") == source["checkpoint_sha256"], "Checkpoint changed")
    saved = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    require(saved["epoch"] == 60 and saved["global_step"] == 21120
            and saved["config"] == read_json(run / "config.json")
            and saved["history"] == read_json(run / "training.json")
            and saved["initialization_sha256"] == source["initialization_sha256"],
            "Checkpoint identity differs")
    model = SegFieldStudent(num_classes=3, pretrained=False)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model.cuda().eval(), source


def historical(summary, domains):
    scores = {}
    for model in camp.MODELS:
        for seed in SEEDS:
            scores[model, seed] = {}
            for domain in domains:
                arm = summary["arm_summaries"][model]
                data = arm if domain == "liuyang" else arm[domain]
                for key in OUTCOMES:
                    require(data[key].get("seeds", list(camp.SEEDS)) == list(camp.SEEDS)
                            and len(data[key]["values"]) == 8, "Historical seed order differs")
                scores[model, seed][domain] = {
                    k: data[k]["values"][camp.SEEDS.index(seed)] for k in OUTCOMES}
    return scores


def verify_liuyang_inputs(archive, root, rows):
    from PIL import Image
    require(archive.stat().st_size == 649757620 and sha256(archive) == LIU_ARCHIVE,
            "Liuyang original archive differs")
    files = {}
    with zipfile.ZipFile(archive) as z:
        for row in rows:
            for key, folder in (("image_path", "images"), ("mask_path", "masks")):
                path = row[key]
                member = "Liuyang_Annotated_Dataset_v1.0.0/test/" + folder + "/" + PurePosixPath(path).name
                digest = hashlib.sha256(z.read(member)).hexdigest()
                require(path not in files and sha256(root / path) == digest, "Liuyang file mismatch")
                files[path] = digest
                with Image.open(root / path) as im:
                    require(im.size == (int(row["width"]), int(row["height"])) == (1344, 1008),
                            "Liuyang native dimensions differ")
                    if key == "mask_path":
                        hist = im.histogram()
                        names = ("background_pixels", "tobacco_pixels", "weed_pixels", "ignore_pixels")
                        counts = [hist[i] for i in (0, 1, 2, 255)]
                        require(counts == [int(row[n]) for n in names] and sum(counts) == 1344 * 1008,
                                "Liuyang ground truth differs")
    require(len(files) == 276, "Incomplete Liuyang input set")
    return files


def liuyang(args, old, out, gate, runtime):
    require(sha256(camp.ROOT / "code/revision/evaluate_liuyang.py") == LIU_CODE, "Liuyang code changed")
    import evaluate_liuyang as liu
    ref = args.provenance
    summary = checked(ref / "liuyang_summary_20261204.json", LIUYANG)
    registry = checked(ref / "liuyang_checkpoint_manifest_20261204.json", CHECKPOINTS)
    manifest = ref / "liuyang_test_manifest_20261204.csv"
    require(summary["protocol_sha256"] == PROTOCOL and summary["status"] == "complete"
            and sha256(manifest) == summary["manifest_sha256"], "Liuyang provenance changed")
    rows = liu.read_manifest(manifest)
    require(len({r["image_id"] for r in rows}) == 138 and all(r["split"] == "test" for r in rows),
            "Unexpected Liuyang split")
    scores = historical(summary, ("liuyang",))
    index = {(r["model"], r["seed"]): r for r in registry["runs"]}
    require(set(index) == set(camp.RUNS) and len(registry["runs"]) == 24, "Incomplete registry")
    for key, row in index.items():
        require(row["checkpoint_sha256"] == sha256(training_dir(old, *key) / "last.pt"),
                "Historical Liuyang checkpoint mismatch")
        if key in scores:
            require(row["mIoU_percent"] == scores[key]["liuyang"]["mIoU_percent"], "Liuyang score")
    files = verify_liuyang_inputs(ref / "liuyang.zip", args.liuyang_root, rows)
    hashes = {}
    for seed in SEEDS:
        model, source = load_model(out, seed, gate)
        payload = liu.evaluate_run(model, rows, args.liuyang_root)
        del model
        require([r["id"] for r in payload["per_image"]] == [r["image_id"] for r in rows],
                "Liuyang sample order changed")
        path = out / "liuyang" / f"seed{seed}.json"
        save_once(path, dict(payload, arm=LS, seed=seed, runtime=runtime,
                            checkpoint_sha256=source["checkpoint_sha256"],
                            manifest_sha256=summary["manifest_sha256"]))
        hashes[path.name] = sha256(path)
        scores[LS, seed] = {"liuyang": payload["metrics"]}
    require(all(sha256(args.liuyang_root / k) == v for k, v in files.items()), "Liuyang data changed")
    save_once(out / "liuyang_summary.json", dict(summarize(scores, ("liuyang",)), status="complete",
              historical_summary_sha256=LIUYANG, checkpoint_manifest_sha256=CHECKPOINTS,
              archive_sha256=LIU_ARCHIVE,
              test_file_sha256=files, result_sha256=hashes, training_gate_sha256=sha256(out / "training_complete.json")))


def evaluate(args, old, out, protocol, gate):
    ref = args.provenance / "matched_matrix_summary_20261203.json"
    summary = checked(ref if ref.is_file() else old / "summary.json", MATCHED)
    require(summary["training_gate"] == read_json(old / "training_matrix_complete.json")
            and summary["status"] == "complete", "Historical summary differs")
    for rel in EVALUATOR_SOURCES:
        require(sha256(camp.ROOT / "code" / rel) == protocol["source_sha256"][rel], rel)
    sys.path[:0] = [str(camp.ROOT / "code"), str(camp.ROOT / "code/scripts")]
    import torch
    import torchvision
    import evaluate_revision as reference
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runtime = dict(torch=torch.__version__, torchvision=torchvision.__version__, cuda=torch.version.cuda,
                   cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(0))
    require(runtime == summary["external_runtime"], "External inference environment changed")
    domains = ("source", *camp.COHORTS, "macro")
    scores = historical(summary, domains)
    signatures, hashes, historical_files = {}, {}, {}
    for seed in SEEDS:
        model, source = load_model(out, seed, gate)
        record = {"source": outcomes(source["metrics"])}
        for cohort in camp.COHORTS:
            provenance = evaluation_provenance(cohort)
            require(all(protocol["external_data_receipt_sha256"][k] == v
                        for k, v in provenance["data_receipt_sha256"].items()), "Cohort receipt changed")
            path = result_path(out, cohort, LS, seed)
            identity = dict(arm=LS, seed=seed, cohort=cohort, runtime=runtime,
                            protocol_sha256=gate["protocol_sha256"],
                            source_result_sha256=gate["pairs"][str(seed)]["result_sha256"],
                            checkpoint_sha256=source["checkpoint_sha256"], **provenance)
            if not path.exists():
                opts = {"archive_path": args.weedmap_archive} if cohort == "weedmap" else {}
                metrics, _, images = getattr(reference, cohort)(model, path.parent, **opts)
                payload = dict(identity, metrics=metrics, per_image=images)
                validate_external(payload, identity, cohort)
                save_once(path, payload)
            require(evaluation_provenance(cohort) == provenance, "Evaluator changed")
            record[cohort], sig = validate_external(read_json(path), identity, cohort)
            require(signatures.setdefault(cohort, sig) == sig, "Image support changed")
            for arm in camp.MODELS:
                prior = result_path(old, cohort, arm, seed)
                key = f"{cohort}/{arm}/seed{seed}"
                if prior.is_file():
                    data = checked(prior, summary["external_files_sha256"][key])
                    prior_score, prior_sig = validate_external(data, dict(model=arm, seed=seed,
                        cohort=cohort, matrix_protocol_sha256=PROTOCOL, **provenance), cohort)
                    require(prior_sig == sig and all(prior_score[k] == scores[arm, seed][cohort][k]
                            for k in OUTCOMES), "Historical support or score differs")
                    historical_files[key] = "hash_and_image_support_verified"
                else:
                    historical_files[key] = "pinned_summary_only"
            hashes[f"{cohort}/{seed}"] = sha256(path)
        record["macro"] = {k: statistics.mean(record[c][k] for c in camp.COHORTS) for k in OUTCOMES}
        scores[LS, seed] = record
        del model
    save_once(out / "primary_summary.json", dict(summarize(scores, domains), status="complete",
              historical_summary_sha256=MATCHED, historical_files=historical_files,
              result_sha256=hashes, training_gate_sha256=sha256(out / "training_complete.json")))
    if args.liuyang_root is not None:
        liuyang(args, old, out, gate, runtime)
    elif not (out / "liuyang_summary.json").exists():
        save_once(out / "liuyang_pending_at_primary.json", {"status": "pending", "reason": "data root omitted"})
        print("Liuyang pending separately", flush=True)
