"""Project the original AIT cohort and the recorded per-case first reviews."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def project(cohort, reviews, output):
    shifts = defaultdict(lambda: {"records": 0, "A": [], "B": []})
    origin = {}
    family_a = {"service_scan", "dns_scan", "wpscan", "dirb", "webshell_cmd", "crack_passwords",
                "online_cracking", "attacker_change_user", "escalated_sudo_command"}
    for row in read_csv(cohort):
        scene = row["scene"]
        shift = int((float(row["end"]) + 300) // (8 * 3600))
        origin[scene] = min(origin.get(scene, shift), shift)
        entry = shifts[scene, shift]
        cost = int(row["records"])
        entry["records"] += cost
        tags = set(json.loads(row["tag_counts"]))
        if tags - family_a - {"dnsteal"}:
            raise ValueError("Unknown AIT event tag")
        if tags & family_a:
            entry["A"].append(cost)
        if "dnsteal" in tags:
            entry["B"].append(cost)
    inventory = [(scene, shift-origin[scene], info["records"],
                  *("|".join(map(str, sorted(info[family]))) for family in ("A", "B")))
                 for (scene, shift), info in sorted(shifts.items())]
    write_csv(output / "eligible.csv", ["scene", "shift", "records", "costs_A", "costs_B"], inventory)

    first = defaultdict(dict)
    for row in read_csv(reviews):
        key = tuple(row[k] for k in ("rotation", "fold", "seed", "scene", "family"))
        if row["arm"] in first[key]:
            raise ValueError("Duplicate case appearance for the same method")
        first[key][row["arm"]] = int(row["first_shift"]) - origin[row["scene"]] if row["first_shift"] else ""
    arms = ("current", "host_reference", "augur")
    write_csv(output / "first_reviews.csv", ["rotation", "fold", "seed", "scene", "family", *arms],
              ((*key, *(values[arm] for arm in arms)) for key, values in sorted(first.items())))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cohort", type=Path, help="original cohort.csv")
    cli.add_argument("reviews", type=Path, help="original first_case_review.csv")
    cli.add_argument("output", type=Path, help="new or empty output directory")
    args = cli.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if any(args.output.iterdir()):
        cli.error("output directory must be empty")
    project(args.cohort, args.reviews, args.output)
