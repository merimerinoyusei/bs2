"""A conservative follow-up candidate after unstable league updates.

The development suite is shared with the original trial for model selection.
Any follow-up confirmation uses fresh seeds, not the original holdout block.
"""
import hashlib
import json
import time

import offline  # Set process opt-outs and install the local-network audit hook.
import torch

from bs2.model import load_checkpoint, save_checkpoint
from v4_experiment import ROOT, OUT, evaluate, paired_interval, save


def main():
    torch.set_num_threads(1)
    baseline_path = ROOT / "runs/v4/frozen_v3.pt"
    trained_path = ROOT / "runs/v4/league/iteration_000003.pt"
    baseline, _ = load_checkpoint(baseline_path)
    trained, _ = load_checkpoint(trained_path)
    before, after = baseline.state_dict(), trained.state_dict()
    baseline.load_state_dict({key: torch.lerp(before[key], after[key], 0.25)
                              for key in before})
    model = "runs/v4/anchored_025.pt"
    path = ROOT / model
    if path.exists():
        raise RuntimeError("Anchor model already exists")
    save_checkpoint(path, baseline, method="0.75 frozen V3 + 0.25 trained V4 parameters",
                    frozen_sha256=hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
                    trained_sha256=hashlib.sha256(trained_path.read_bytes()).hexdigest())
    plan = {"model": model, "anchor_new_weight": 0.25,
            "development_seed": 1100000, "development_games": 12,
            "holdout_seed": 1400000, "holdout_games": 32,
            "regression_seed": 1500000,
            "reason": "First two league checkpoints lost the development comparison.",
            "promote": False}
    save(OUT / "anchor_protocol.json", plan)
    result = evaluate(model, "development_anchored_025", games=12,
                      seed=1100000, simulations=16)
    plan["development_score"] = result["score_finished"]
    if result["truncated"] or result["score_finished"] <= 0.5:
        plan["status"] = "not_promoted_development"
        save(OUT / "anchor_selection.json", plan)
        return
    while not (OUT / "selection.json").exists():
        time.sleep(3)
    while True:
        original = json.loads((OUT / "selection.json").read_text())
        if original["status"] != "development_complete":
            break
        time.sleep(3)
    if original.get("promote"):
        plan["status"] = "not_used_original_candidate_passed"
        save(OUT / "anchor_selection.json", plan)
        return
    holdout = evaluate(model, "holdout_anchored_vs_v3", games=32,
                       seed=1400000, simulations=48)
    interval = paired_interval(holdout) if not holdout["truncated"] else None
    plan.update(holdout_score=holdout["score_finished"], paired_95_interval=interval)
    if (holdout["truncated"] or holdout["score_finished"] < 0.625
            or interval[0] <= 0.5):
        plan["status"] = "not_promoted_holdout"
        save(OUT / "anchor_selection.json", plan)
        return
    regression = evaluate(model, "regression_anchored_heuristic", games=12,
                          seed=1500000, simulations=48, opponent="heuristic")
    plan["heuristic_score"] = regression["score_finished"]
    plan["promote"] = not regression["truncated"] and regression["score_finished"] >= 0.9
    plan["status"] = "promotion_candidate" if plan["promote"] else "not_promoted_regression"
    save(OUT / "anchor_selection.json", plan)


if __name__ == "__main__":
    main()
