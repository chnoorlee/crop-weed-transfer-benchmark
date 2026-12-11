"""Recalculate the four-session supplement from its published integer counts."""

import json
import math
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
ARMS = ("supervised", "constrained", "adapted")


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def scores(matrix):
    support = [sum(row) for row in matrix]
    predicted = [sum(column) for column in zip(*matrix)]
    iou = [matrix[i][i] / (support[i] + predicted[i] - matrix[i][i]) for i in range(3)]
    return {"miou": 100 * mean(iou), "weed_miss": 100 * (1 - matrix[2][2] / support[2]),
            "crop_to_weed": 100 * matrix[1][2] / support[1]}


def main():
    protocol = read("protocol.json")
    result = read("summary.json")
    groups = set(protocol["test_groups"])
    ledger = read("verification.json")["files"]
    heldout = {row["id"]: row for row in ledger if row["session"] in groups}
    require(len(heldout) == 553 and len(groups) == 44, "Incorrect held-out cohort")
    require(groups.isdisjoint(protocol["selection_groups"]), "Overlapping acquisition groups")
    seed_scores = {arm: [] for arm in ARMS}
    for expected in result["seeds"]:
        seed = expected["seed"]
        rows = read(f"seed{seed}/per_image.json")
        require(len(rows) == len(heldout) and {r["id"] for r in rows} == set(heldout),
                f"Incorrect images for seed {seed}")
        for arm in ARMS:
            total = [[0] * 3 for _ in range(3)]
            for row in rows:
                source = heldout[row["id"]]
                matrix = row["matrices"][arm]
                require(row["session"] == source["session"] and len(matrix) == 3, row["id"])
                for i, counts in enumerate(matrix):
                    require(len(counts) == 3 and all(type(n) is int and n >= 0 for n in counts)
                            and sum(counts) == source["pixel_counts"][str(i)], row["id"])
                    for j, count in enumerate(counts):
                        total[i][j] += count
            recorded = expected["arms"][arm]
            current = scores(total)
            require(total == recorded["confusion"] and all(
                math.isclose(value, recorded["scores"][k], abs_tol=1e-10, rel_tol=0)
                for k, value in current.items()), f"Mismatch for {seed}/{arm}")
            seed_scores[arm].append(current)
    require(sorted(row["seed"] for row in result["seeds"]) == [0, 1, 2], "Seed coverage")
    print("Method          mIoU (%)    Weed miss (%)    Crop-to-weed (%)")
    for arm, records in seed_scores.items():
        means = {key: mean(row[key] for row in records) for key in records[0]}
        require(all(math.isclose(value, result["mean_of_seed_scores"][arm][key],
                                 abs_tol=1e-10, rel_tol=0) for key, value in means.items()),
                f"Mean mismatch for {arm}")
        print(f"{arm:12} {means['miou']:10.2f} {means['weed_miss']:16.2f}"
              f" {means['crop_to_weed']:19.2f}")


if __name__ == "__main__":
    main()
