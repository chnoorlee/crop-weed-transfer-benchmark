"""Reproduce the matched and optional smoothing summaries from aggregate counts."""

import argparse
import csv
import json
import math
from itertools import product
from pathlib import Path
from statistics import mean, stdev


ARMS = ("student_supervised", "student_kd_uniform", "student_kd_cwd")
SUP, KD, CWD = ARMS
LS = "student_label_smoothing_010"
SEEDS = tuple(range(3100, 3108))
SUBSET = SEEDS[:3]
EXTERNAL = ("cropandweed", "weedmap", "weedsgalore")
PRIMARY = ("source", *EXTERNAL, "macro")
IMAGES = dict(source=772, cropandweed=605, weedmap=557, weedsgalore=26, liuyang=138)
CLASSES = ("background", "crop", "weed")
CELLS = [f"true_{a}_pred_{b}" for a, b in product(CLASSES, repeat=2)]
OUTCOMES = ("mIoU_percent", "weed_miss_percent", "crop_to_weed_percent")
T_975_BY_DF = {7: 2.3646242515927844, 2: 4.302652729911275}
TOLERANCE = 1e-8


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(actual, expected, path):
    """Check the full structure of a score block, including array order."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(),
                f"{path} has missing or extra keys")
        for key, value in expected.items():
            check(actual[key], value, f"{path}/{key}")
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected),
                f"{path} has wrong array length or type")
        for i, value in enumerate(expected):
            check(actual[i], value, f"{path}[{i}]")
    elif isinstance(expected, float):
        require(type(actual) in (int, float)
                and math.isclose(actual, expected, abs_tol=TOLERANCE, rel_tol=0),
                f"{path} recorded {actual!r}, calculated {expected!r}")
    else:
        require(type(actual) is type(expected) and actual == expected,
                f"{path} recorded {actual!r}, expected {expected!r}")


def unique_object(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate JSON key")
    return result


def verify_summary(path, expected):
    record = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object)
    require(record["status"] == "complete", f"{path.name} is incomplete")
    for key, value in expected.items():
        check(record[key], value, f"{path.name}/{key}")


def csv_rows(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == columns, f"Unexpected header in {path.name}")
        for row in reader:
            require(None not in row and None not in row.values(),
                    f"{path.name} line {reader.line_num} has the wrong field count")
            yield row


def read_matrices(path, arms, seeds, supports):
    """Rows are ground truth, columns are predictions. All outcomes are percentages."""
    pending = set(product(arms, seeds, IMAGES))
    scores = {}
    columns = ["model", "seed", "domain", "images", "valid_pixels", *CELLS]
    for row in csv_rows(path, columns):
        arm, seed, domain = row["model"], int(row["seed"]), row["domain"]
        key = arm, seed, domain
        require(key in pending, f"Duplicate or unexpected matrix {key}")
        pending.remove(key)
        require(int(row["images"]) == IMAGES[domain], f"Wrong image count for {key}")
        cells = [int(row[name]) for name in CELLS]
        require(min(cells) >= 0 and sum(cells) == int(row["valid_pixels"]),
                f"Invalid pixel counts for {key}")
        cm = [cells[i:i + 3] for i in (0, 3, 6)]
        support = tuple(map(sum, cm))
        require(min(support) > 0 and supports.setdefault(domain, support) == support,
                f"Missing or inconsistent ground-truth class counts for {key}")
        predicted = tuple(map(sum, zip(*cm)))
        iou = [100 * cm[i][i] / (support[i] + predicted[i] - cm[i][i]) for i in range(3)]
        scores[key] = {
            "mIoU_percent": mean(iou),
            "weed_miss_percent": 100 * (cm[2][0] + cm[2][1]) / support[2],
            "crop_to_weed_percent": 100 * cm[1][2] / support[1],
        }
    require(not pending, f"{path.name} missing matrices {sorted(pending)}")
    for arm, seed in product(arms, seeds):
        scores[arm, seed, "macro"] = {
            k: mean(scores[arm, seed, d][k] for d in EXTERNAL) for k in OUTCOMES
        }
    return scores


def verify_csv(path, scores, domains):
    pending = set(product(ARMS, SEEDS))
    columns = ["model", "seed", *(f"{d}_{k}" for d in domains for k in OUTCOMES)]
    for row in csv_rows(path, columns):
        key = row["model"], int(row["seed"])
        require(key in pending, f"Duplicate or unexpected score row {key}")
        pending.remove(key)
        for domain, metric in product(domains, OUTCOMES):
            field = f"{domain}_{metric}"
            check(float(row[field]), scores[key + (domain,)][metric], f"{path.name}/{key}/{field}")
    require(not pending, f"{path.name} missing rows {sorted(pending)}")


def interval(values, seeds, include_seeds):
    center, sd = mean(values), stdev(values)
    margin = T_975_BY_DF[len(seeds) - 1] * sd / math.sqrt(len(seeds))
    result = dict(values=values, mean=center, sd=sd, ci95_low=center - margin, ci95_high=center + margin)
    if include_seeds:
        result["seeds"] = list(seeds)
    return result


def summaries(scores, seeds, arms, contrasts, domains, flat=False):
    """Pair before computing the sample SD. The original Liuyang JSON omits the domain level."""
    def series(arm, reference, domain, metric):
        values = [scores[arm, s, domain][metric] for s in seeds]
        if reference is not None:
            values = [v - scores[reference, s, domain][metric] for v, s in zip(values, seeds)]
        return interval(values, seeds, not flat)

    def block(arm, reference=None):
        result = {d: {k: series(arm, reference, d, k) for k in OUTCOMES} for d in domains}
        return result["liuyang"] if flat else result

    return ({a: block(a) for a in arms},
            {name: block(a, b) for name, a, b in contrasts})


def verify_matched(root, scores):
    verify_csv(root / "matched_per_seed.csv", scores, PRIMARY)
    verify_csv(root / "liuyang_per_seed.csv", scores, ("liuyang",))
    contrasts = [(a, a, SUP) for a in (KD, CWD)]
    arms, pairs = summaries(scores, SEEDS, ARMS, contrasts, PRIMARY)
    tobacco, tobacco_pairs = summaries(scores, SEEDS, ARMS, contrasts, ("liuyang",), flat=True)

    def miou(arm, domain):
        block = tobacco[arm] if domain == "liuyang" else arms[arm][domain]
        return block["mIoU_percent"]["mean"]

    def winner(domain):
        return max(ARMS, key=lambda a: miou(a, domain))

    selected = winner("source")

    def regret(domain):
        return miou(winner(domain), domain) - miou(selected, domain)

    selection = {d: dict(external_mean_oracle=winner(d), regret_points=regret(d))
                 for d in (*EXTERNAL, "macro")}
    verify_summary(root / "matched_matrix_summary_20261203.json", dict(
        arm_summaries=arms, paired_kd_minus_supervised=pairs,
        source_mean_winner=selected, retrospective_selection=selection))
    verify_summary(root / "liuyang_summary_20261204.json", dict(
        arm_summaries=tobacco, paired_minus_supervised=tobacco_pairs,
        source_mean_winner_in_campaign=selected, cohort_mean_winner=winner("liuyang"),
        descriptive_regret_points=regret("liuyang")))
    print("Verified 120 matrices, both seed tables and the eight-seed summaries.")
    for a in ARMS:
        print(f"{a:<28} mIoU (%)   source {miou(a, 'source'):6.2f}   "
              f"macro {miou(a, 'macro'):6.2f}   Liuyang {miou(a, 'liuyang'):6.2f}")
    for a in (KD, CWD):
        show_contrast(f"{a} minus {SUP}", pairs[a]["macro"], tobacco_pairs[a])


def show_contrast(name, macro, liuyang):
    print(f"{name} (mIoU difference in points, paired 95% CI)")
    for domain, block in (("macro", macro), ("Liuyang", liuyang)):
        x = block["mIoU_percent"]
        print(f"  {domain:<8} {x['mean']:+.2f} [{x['ci95_low']:+.2f}, {x['ci95_high']:+.2f}]")


def verify_smoothing(root, scores, supports):
    scores.update(read_matrices(root / "ls_confusion_matrices.csv", (LS,), SUBSET, supports))
    contrasts = [(f"{a}_minus_{b}", a, b) for a, b in ((LS, SUP), (KD, LS), (CWD, LS))]
    results = {}
    for part, domains in (("primary", PRIMARY), ("liuyang", ("liuyang",))):
        arms, pairs = summaries(scores, SUBSET, (*ARMS, LS), contrasts, domains)
        verify_summary(root / f"ls_{part}_summary.json", dict(
            arm_percent=arms, paired_pp=pairs,
            interval_scope="unadjusted 95% Student t, df=2, seeds conditional on fixed cohorts"))
        results[part] = pairs
    print("Verified 15 additional matrices and the separate three-seed sensitivity analysis.")
    for name, a, b in contrasts:
        show_contrast(f"{a} minus {b}", results["primary"][name]["macro"],
                      results["liuyang"][name]["liuyang"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=Path("records"),
                        help="directory containing the released counts, scores and summaries")
    parser.add_argument("--smoothing", action="store_true", help="also check the three-seed comparison")
    args = parser.parse_args()
    supports = {}
    try:
        scores = read_matrices(args.records / "matched_confusion_matrices.csv", ARMS, SEEDS, supports)
        verify_matched(args.records, scores)
        if args.smoothing:
            verify_smoothing(args.records, scores, supports)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, csv.Error) as error:
        parser.exit(1, f"Verification failed. {error}\n")


if __name__ == "__main__":
    main()
