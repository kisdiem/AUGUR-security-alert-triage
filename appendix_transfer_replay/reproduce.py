"""Recompute the two appendix tables and check them against expected.json."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
HISTORY = ("risk_only", "host", "host_rule", "host_rule_pair")
SCORERS = ("current", "host", "full")
SEEDS = {42, 123, 2024, 3407, 31415}


def read_csv(name):
    with (ROOT / "data" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def transfer_result():
    appearances = defaultdict(set)
    positives = defaultdict(set)
    totals = Counter()
    for row in read_csv("transfer_admissions.csv"):
        environment, session, seed = row["environment"], row["positive_session"], int(row["seed"])
        seen = appearances[environment, session]
        if seed in seen or any(row[arm] not in ("0", "1") for arm in HISTORY):
            raise ValueError("Invalid admission indicator or duplicate session–seed appearance")
        seen.add(seed)
        positives[environment].add(session)
        for arm in HISTORY:
            totals[environment, seed, arm] += int(row[arm])
    if any(seeds != SEEDS for seeds in appearances.values()):
        raise ValueError("A positive session is missing an experimental seed")
    hits = {env: [mean(totals[env, seed, arm] for seed in SEEDS) for arm in HISTORY]
            for env in positives}
    return {
        "models": list(HISTORY),
        "positive_sessions": {env: len(ids) for env, ids in positives.items()},
        "mean_admitted": hits,
        "total_mean_admitted": [round(sum(row[i] for row in hits.values()), 2) for i in range(len(HISTORY))]
    }


def vista_result():
    stage_alerts = {}
    for row in read_csv("vista_stage_roster.csv"):
        stage = row["stage"]
        count = int(row["qualifying_alerts"])
        if stage in stage_alerts or count < 0:
            raise ValueError("Invalid stage roster")
        stage_alerts[stage] = count
    observable = {stage for stage, count in stage_alerts.items() if count > 0}
    reviews = {arm: {} for arm in SCORERS}
    first_seen = {arm: {} for arm in SCORERS}
    ranks = defaultdict(list)
    for row in read_csv("vista_reviews.csv"):
        arm, session = row["scorer"], row["session"]
        shift, rank = int(row["shift"]), int(row["rank"])
        stages = set(filter(None, row["stages"].split("|")))
        status = row["flow_status"]
        if session in reviews[arm] or not stages.issubset(observable):
            raise ValueError("Duplicate review or unknown stage")
        if status not in ("positive", "all_benign") or (stages and status != "positive"):
            raise ValueError("Inconsistent flow status")
        ranks[arm, shift].append(rank)
        reviews[arm][session] = (rank, status, stages)
        for stage in stages:
            first_seen[arm][stage] = min(shift, first_seen[arm].get(stage, shift))
    for arm in SCORERS:
        for shift in (1, 2):
            if sorted(ranks[arm, shift]) != list(range(1, 11)):
                raise ValueError("Expected ten ranked reviews in each shift")

    positive_ranks = []
    positive_ids = set()
    for row in read_csv("vista_positive_ranks.csv"):
        sid = row["session"]
        if sid in positive_ids:
            raise ValueError("Repeated positive in rank table")
        positive_ids.add(sid)
        stages = row["stages"].split("|")
        if not set(stages).issubset(observable):
            raise ValueError("Positive-session rank has an unrecognized stage")
        arm_ranks = [int(row[f"{arm}_rank"]) for arm in SCORERS]
        for arm, rank in zip(SCORERS, arm_ranks):
            if rank < 1 or (rank <= 10) != (sid in reviews[arm]):
                raise ValueError("Rank and admission disagree")
            if sid in reviews[arm] and reviews[arm][sid] != (rank, "positive", set(stages)):
                raise ValueError("Rank or stage disagrees with review ledger")
        positive_ranks.append({"alerts": int(row["alerts"]), "stages": stages, "ranks": arm_ranks})
    for ledger in reviews.values():
        if any(sid not in positive_ids and status == "positive" for sid, (_, status, _) in ledger.items()):
            raise ValueError("Reviewed positive missing from rank table")

    host, full = reviews["host"], reviews["full"]
    return {
        "scorers": list(SCORERS),
        "scheduled_stages": len(stage_alerts),
        "observable_stages": sorted(observable),
        "reviews_per_scorer": {arm: len(reviews[arm]) for arm in SCORERS},
        "first_review_shift_by_stage": first_seen,
        "host_full_common_sessions": len(host.keys() & full.keys()),
        "host_only_flow_status": sorted(host[sid][1] for sid in host.keys() - full.keys()),
        "full_only_flow_status": sorted(full[sid][1] for sid in full.keys() - host.keys()),
        "positive_session_ranks": sorted(positive_ranks, key=lambda r: (r["stages"], -r["alerts"]))
    }


if __name__ == "__main__":
    from vista_scores import verify
    verify()
    result = {"transfer": transfer_result(), "vista": vista_result()}
    print(json.dumps(result, indent=2, sort_keys=True))
    expected = json.loads((ROOT / "expected.json").read_text(encoding="utf-8"))
    if result != expected:
        raise SystemExit("Computed results differ from expected.json")
