"""Recompute the published scorecards with Python's standard library."""
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
D = ROOT / "Evidence"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable experiment assertions")
    trial = D / "v15"
    records = rows(trial / "trials.csv")
    pairs = rows(trial / "pairs.csv")
    responses = rows(trial / "responses.csv")
    summary = read(trial / "summary.json")
    ids = {r["id"] for r in read(ROOT / "engine/demo_cases.json")}
    check(len(records) == 1500 and len(pairs) == len(ids) == 500, "trial count")
    for mode in ("v15", "v5", "v14"):
        m = summary["results"][mode]
        outcomes = {r["id"]: r["status"] for r in records if r["mode"] == mode}
        check(set(outcomes) == ids and Counter(outcomes.values()) == m["outcome"], mode)
        check(all(outcomes[r["id"]] == r[mode] for r in pairs), "case pairing")
        for name in ("push", "wet"):
            events = [r for r in responses if r["mode"] == mode and r["event"].startswith(name)]
            check(len(events) == m[name]["n"], "event count")
            check(sum(bool(r["plan"]) and float(r["plan"]) < 100 for r in events) == m[name]["under"], "deadline")
        print(mode, m["outcome"])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        for block in ("ablation", "confirm"):
            shutil.copytree(D / block, path / block)
        subprocess.run([sys.executable, str(ROOT / "engine/ablation_report.py"), str(path)], check=True)
        for name in ("scores.json", "clock.json"):
            check(read(path / name) == read(D / name), name)
        for name in ("paired100.csv", "runs600.csv"):
            check(rows(path / name) == rows(D / name), name)
    total = 0
    for run in read(D / "ros/ros.json"):
        data = rows(D / "ros" / run["case"] / "telemetry.csv")
        check(len(data) == run["frames"], "ROS frame count")
        check(all(int(r["sim_ns"]) == (i+1)*20000000 for i,r in enumerate(data)), "ROS timestamps")
        for prefix in ("q_", "dq_", "target_"):
            check(sum(k.startswith(prefix) and k != "target_rx_ns" for k in data[0]) == 21, "ROS joint count")
        total += len(data)
    check(total == 575, "ROS frame total")
    print("PASS: 500 paired courses, 600 ablation runs, 575 ROS frames")


if __name__ == "__main__":
    main()
