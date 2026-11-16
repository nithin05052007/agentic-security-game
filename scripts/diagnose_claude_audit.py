import json
from pathlib import Path

json_path = Path("results/F1_decisive/f1_decisive_benchmark.json")
if json_path.exists():
    with open(json_path) as f:
        data = json.load(f)
    print("Keys in benchmark JSON:", list(data.keys()))
    print("Keys in summary:", list(data["summary"].keys()) if "summary" in data else None)
    if "results_by_planner_sigma" in data:
        res = data["results_by_planner_sigma"]
    else:
        res = (
            data["summary"]["mean_by_planner_sigma"]
            if "mean_by_planner_sigma" in data["summary"]
            else data["summary"]
        )
    for p, val in res.items():
        print(p, val)
