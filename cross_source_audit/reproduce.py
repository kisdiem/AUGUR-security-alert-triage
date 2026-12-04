"""Rebuild session peaks and greedy queues from archived alert scores, using the standard library."""

import csv
import io
import json
import math
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import mean
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
ARMS = ("cats", "tree5", "tree17")
SEEDS = (42, 123, 2024, 3407, 31415)


def read(archive, path):
    with archive.open(path) as compressed, io.TextIOWrapper(compressed, encoding="ascii", newline="") as text:
        yield from csv.DictReader(text)


def average_precision(ranked, scores, labels):
    """Award every threshold all examples in its tied block."""
    n = positives = 0
    weighted_precision = 0.0
    for _, members in groupby(ranked, key=scores.__getitem__):
        block = list(members)
        hits = sum(labels[sid] for sid in block)
        n += len(block)
        positives += hits
        weighted_precision += hits * positives / n
    return weighted_precision / positives


def sensor(archive, stream, expected_alerts):
    columns = ["cats"] + [f"{arm}__{seed}" for arm in ARMS[1:] for seed in SEEDS]
    column_index = {col: i for i, col in enumerate(columns)}
    costs = Counter()
    peaks = {}
    for r in read(archive, f"{stream}/alerts.csv"):
        sid = int(r["session"])
        costs[sid] += 1
        scores = [float(r[c]) for c in columns]
        if not all(map(math.isfinite, scores)):
            raise ValueError("Nonfinite alert score")
        if sid in peaks:
            peaks[sid] = list(map(max, peaks[sid], scores))
        else:
            peaks[sid] = scores
    if sum(costs.values()) != expected_alerts:
        raise ValueError(f"Alert count disagrees with manifest for {stream}")

    references = defaultdict(dict)
    labels = {}
    for r in read(archive, f"{stream}/sessions.csv"):
        sid, seed, label = int(r["session"]), int(r["seed"]), int(r["positive"])
        if (int(r["cost"]) != costs[sid] or label not in (0, 1) or label != labels.setdefault(sid, label)
                or sid in references[seed]):
            raise ValueError(f"Invalid archived session in {stream}")
        references[seed][sid] = r
    if set(references) != set(SEEDS) or any(set(rows) != peaks.keys() for rows in references.values()):
        raise ValueError("Expected one reference per session in every seed")

    result = []
    for seed in SEEDS:
        for arm in ARMS:
            col = column_index["cats" if arm == "cats" else f"{arm}__{seed}"]
            scores = {sid: row[col] for sid, row in peaks.items()}
            ranked = sorted(scores, key=lambda sid: (-scores[sid], sid))
            remaining = expected_alerts // 20
            hits = 0
            for sid in ranked:
                admitted = costs[sid] <= remaining
                ref = references[seed][sid]
                if scores[sid] != float(ref[arm]) or int(admitted) != int(ref[arm + "_selected5"]):
                    raise ValueError(f"Peak or decision mismatch in {stream}, {arm}, seed {seed}, session {sid}")
                if admitted:
                    remaining -= costs[sid]
                    hits += labels[sid]
            result.append({"seed": seed, "arm": arm, "ap": average_precision(ranked, scores, labels),
                           "hits": hits, "spent": expected_alerts // 20 - remaining})
    return result, len(labels), sum(labels.values()), len(columns)


def recompute():
    manifest = json.loads((ROOT / "source_manifest.json").read_text(encoding="utf-8"))
    datasets = manifest["streams"]
    all_streams = {s["stream"] for s in datasets}
    groups = defaultdict(list)
    counts = Counter()
    with ZipFile(ROOT / "score_inputs.zip") as archive:
        for s in datasets:
            fold = manifest["folds"][s["source"]]
            test = {item["stream"] for item in datasets if item["source"] == s["source"]}
            if set(fold["test_streams"]) != test or set(fold["train_streams"]) != all_streams - test:
                raise ValueError("Environment holdout mismatch")
            cells, size, positives, arrays = sensor(archive, s["stream"], s["observed"])
            for cell in cells:
                groups[s["source"], cell["arm"]].append(cell)
            counts.update(alerts=s["observed"], sessions=size, positives=positives,
                          alert_arrays=arrays, sensor_seed_arm_cells=len(cells),
                          checked_peaks_and_decisions=size * len(cells))
    environments = sorted(manifest["folds"])
    results = {}
    for arm in ARMS:
        ap = {src: mean(cell["ap"] for cell in groups[src, arm]) * 100 for src in environments}
        cells = [cell for src in environments for cell in groups[src, arm]]
        results[arm] = {
            "session_ap_percent_by_environment": {src: round(value, 2) for src, value in ap.items()},
            "macro_session_ap_percent": round(mean(ap.values()), 2),
            "mean_positive_sessions_reviewed": sum(c["hits"] for c in cells) / len(SEEDS),
            "mean_alerts_spent": sum(c["spent"] for c in cells) / len(SEEDS)
        }
    return {"counts": dict(counts), "results": results}


if __name__ == "__main__":
    result = recompute()
    print(json.dumps(result, sort_keys=True, indent=2))
    if result != json.loads((ROOT / "expected.json").read_text(encoding="utf-8")):
        raise SystemExit("Computed results differ from expected.json")
