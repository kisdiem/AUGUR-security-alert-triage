"""Project archived experiment outputs into the four CSVs used by reproduce.py."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


SOURCES = {"AIT": "AIT-ADS", "DEDALE": "DEDALE", "SOCBED": "SOCBED", "APT29S2": "APT29S2"}
MODELS = {"tree5": "risk_only", "host": "host", "host_rule": "host_rule", "tree17": "host_rule_pair"}
SEEDS = (42, 123, 2024, 3407, 31415)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def session_keys(ids, prefix):
    # Opaque local keys preserve membership across scorers, without copying archive IDs.
    ordered = sorted(ids, key=lambda sid: hashlib.sha256(sid.encode()).digest())
    return {sid: f"{prefix}{index:02}" for index, sid in enumerate(ordered, 1)}


def transfer(source, output):
    labels = json.loads((source / "source_session_labels.json").read_text(encoding="utf-8"))
    roster = {name: set() for name in SOURCES}
    stream_prefix = {"ait": "AIT", "dedale": "DEDALE", "socbed": "SOCBED", "apt29": "APT29S2"}
    for sid, record in labels.items():
        environment = stream_prefix[record["stream"].split("_")[0]]
        if record["positive_records"] < 1:
            raise ValueError("Nonpositive session in positive-session roster")
        roster[environment].add(sid)

    queues = {}
    for row in read_csv(source / "source_per_seed.csv"):
        if row["design"] != "alert_refit" or row["arm"] not in MODELS:
            continue
        ids = row["sids"].split("|") if row["sids"] else []
        key = (row["source"], int(row["seed"]), row["arm"])
        if (key in queues or len(set(ids)) != len(ids) or len(ids) != int(row["positive_sessions"])
                or not set(ids).issubset(roster[row["source"]])):
            raise ValueError(f"Invalid archived queue {key}")
        queues[key] = set(ids)

    records = []
    for source_name, environment in SOURCES.items():
        for sid, key in session_keys(roster[source_name], "p").items():
            for seed in SEEDS:
                row = {"environment": environment, "positive_session": key, "seed": seed}
                for arm, model in MODELS.items():
                    row[model] = int(sid in queues[source_name, seed, arm])
                records.append(row)
    write_csv(output / "transfer_admissions.csv", records[0].keys(), records)


def vista(replay, matching_audit, output):
    reviewed = read_csv(replay / "reviewed_sessions.csv")
    ranks = read_csv(replay / "positive_session_ranks.csv")
    ids = session_keys({r["sid"] for r in reviewed + ranks}, "s")
    shifts = {start: i for i, start in enumerate(sorted({r["shift_start_utc"] for r in reviewed}), 1)}
    reviews = [{
        "scorer": r["arm"], "shift": shifts[r["shift_start_utc"]], "rank": r["rank"],
        "session": ids[r["sid"]], "flow_status": r["status"], "stages": r["stages"]
    } for r in reviewed]
    write_csv(output / "vista_reviews.csv", reviews[0].keys(), reviews)
    positives = [{
        "session": ids[r["sid"]], "alerts": r["rows"], "stages": r["stages"],
        "current_rank": r["current_rank"], "host_rank": r["host_rank"], "full_rank": r["full_rank"]
    } for r in ranks]
    write_csv(output / "vista_positive_ranks.csv", positives[0].keys(), positives)

    audit = json.loads(matching_audit.read_text(encoding="utf-8"))
    schedule = [r["stage_id"] for r in audit["original_schedule_local"]]
    if len(schedule) != len(set(schedule)) or not set(audit["stages"]).issubset(schedule):
        raise ValueError("Stage attribution is inconsistent with the schedule roster")
    stage_rows = [{"stage": key, "qualifying_alerts": audit["stages"].get(key, 0)} for key in schedule]
    write_csv(output / "vista_stage_roster.csv", stage_rows[0].keys(), stage_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("transfer_exports", "vista_replay", "matching_audit", "output_directory"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    args.output_directory.mkdir(parents=True, exist_ok=True)
    transfer(args.transfer_exports, args.output_directory)
    vista(args.vista_replay, args.matching_audit, args.output_directory)
