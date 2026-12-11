"""Predeclared development/holdout protocol for the December 2026 trial.

Run from the repository root after starting league training. The development
games choose a checkpoint; only a new, disjoint seed block decides promotion.
This script never pushes or replaces the previous release.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/v4"
FROZEN = "runs/v4/frozen_v3.pt"
PROTOCOL = {
    "training": {"rounds": 3, "games_per_round": 16, "simulations": 8,
                 "lr": 0.0001, "steps": 400, "seed": 611120},
    "development": {"games_per_checkpoint": 12, "seed": 1100000,
                    "simulations": 16, "tactical_depth": 3},
    "holdout": {"games": 32, "seed": 1200000, "simulations": 48,
                "tactical_depth": 3},
    "heuristic_regression": {"games": 12, "seed": 1300000},
    "gate": {"min_holdout_score": 0.625, "paired_bootstrap_lower_95_above": 0.5,
             "min_heuristic_score": 0.9, "allowed_truncated": 0},
    "bootstrap": {"resamples": 20000, "seed": 611122},
    "timing_note": "Equal simulations; no per-move deadline in offline evaluation.",
    "windows_portable": "The pre-existing portable ZIP still contains frozen V3.",
}


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def evaluate(model, name, *, games, seed, simulations, opponent=FROZEN):
    report = OUT / (name + ".json")
    if report.exists():
        raise RuntimeError(f"Refusing to rerun an existing evaluation: {report}")
    command = [sys.executable, "-u", "tools/offline.py", "evaluate", "--model", model,
               "--opponent", opponent, "--games", str(games), "--seed", str(seed),
               "--simulations", str(simulations), "--tactical-depth", "3",
               "--opponent-simulations", str(simulations), "--opponent-tactical-depth", "3",
               "--rng-protocol", "seat", "--max-turns", "500", "--workers", "4",
               "--device", "cpu", "--threads", "1", "--output", str(report.relative_to(ROOT))]
    print(json.dumps({"phase": name, "status": "started", "model": model}), flush=True)
    with (OUT / (name + ".log")).open("w", encoding="utf-8") as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    result = json.loads(report.read_text(encoding="utf-8"))
    print(json.dumps({"phase": name, "wins": result["wins"], "losses": result["losses"],
                      "draws": result["draws"], "truncated": result["truncated"],
                      "score": result["score_finished"]}), flush=True)
    return result


def paired_interval(report):
    import numpy as np
    details = report["details"]
    assert len(details) % 2 == 0 and report["truncated"] == 0
    points = {"wins": 1.0, "draws": 0.5, "losses": 0.0}
    pairs = np.array([(points[details[i]["outcome"]] +
                       points[details[i + 1]["outcome"]]) / 2
                      for i in range(0, len(details), 2)])
    rng = np.random.default_rng(PROTOCOL["bootstrap"]["seed"])
    means = pairs[rng.integers(len(pairs), size=(20000, len(pairs)))].mean(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / "protocol.json", PROTOCOL)
    results = []
    for iteration in range(1, 4):
        checkpoint = f"runs/v4/league/iteration_{iteration:06d}.pt"
        waited = time.monotonic()
        while not (ROOT / checkpoint).is_file():
            if time.monotonic() - waited > 7200:
                raise TimeoutError(checkpoint)
            time.sleep(3)
        result = evaluate(checkpoint, f"development_{iteration:06d}",
                          games=12, seed=1100000, simulations=16)
        results.append(result)
    # Ties prefer the earlier checkpoint (a fixed rule, not a fresh seed search).
    selected = max(results, key=lambda r: r["score_finished"] if not r["truncated"] else -1)
    summary = {"status": "development_complete", "development": [
        {k: r[k] for k in ("model", "wins", "losses", "draws", "truncated", "score_finished")}
        for r in results], "selected_model": selected["model"], "promote": False}
    save(OUT / "selection.json", summary)
    if selected["truncated"] or selected["score_finished"] <= 0.5:
        summary["status"] = "not_promoted_development"
        save(OUT / "selection.json", summary)
        return
    holdout = evaluate(selected["model"], "holdout_vs_v3", games=32,
                       seed=1200000, simulations=48)
    interval = paired_interval(holdout) if not holdout["truncated"] else None
    summary.update(holdout_score=holdout["score_finished"], paired_95_interval=interval)
    if (holdout["truncated"] or holdout["score_finished"] < 0.625
            or interval[0] <= 0.5):
        summary["status"] = "not_promoted_holdout"
        save(OUT / "selection.json", summary)
        return
    regression = evaluate(selected["model"], "regression_heuristic", games=12,
                          seed=1300000, simulations=48, opponent="heuristic")
    summary["heuristic_score"] = regression["score_finished"]
    summary["promote"] = not regression["truncated"] and regression["score_finished"] >= 0.9
    summary["status"] = "promotion_candidate" if summary["promote"] else "not_promoted_regression"
    summary["model_sha256"] = hashlib.sha256((ROOT / selected["model"]).read_bytes()).hexdigest()
    save(OUT / "selection.json", summary)


if __name__ == "__main__":
    run()
