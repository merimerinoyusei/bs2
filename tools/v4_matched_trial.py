"""Fresh trial with the frozen opponent's tactical depth matched to evaluation."""
import hashlib
import json
import time

from v4_experiment import ROOT, OUT, evaluate, paired_interval, save


def main():
    plan = {"training": {"rounds": 2, "games": 32, "steps": 300,
                          "lr": 0.00005, "seed": 611200,
                          "simulations": 8, "frozen_simulations": 8, "frozen_depth": 3},
            "development_seed": 1700000, "development_games": 12,
            "holdout_seed": 1800000, "holdout_games": 32,
            "regression_seed": 1900000, "promote": False,
            "reason": "Test a matched tactical opponent and reduce update size after unstable earlier updates."}
    save(OUT / "matched_protocol.json", plan)
    results = []
    for iteration in (1, 2):
        model = f"runs/v4/matched/iteration_{iteration:06d}.pt"
        waited = time.monotonic()
        while not (ROOT / model).is_file():
            if time.monotonic() - waited > 7200:
                raise TimeoutError(model)
            time.sleep(3)
        results.append(evaluate(model, f"development_matched_{iteration:06d}",
                                games=12, seed=1700000, simulations=16))
    best = max(results, key=lambda r: r["score_finished"] if not r["truncated"] else -1)
    plan["development"] = [{k: r[k] for k in ("model", "wins", "losses", "draws", "truncated", "score_finished")}
                           for r in results]
    plan["selected_model"] = best["model"]
    plan["status"] = "development_complete"
    save(OUT / "matched_selection.json", plan)
    if best["truncated"] or best["score_finished"] <= 0.5:
        plan["status"] = "not_promoted_development"
        save(OUT / "matched_selection.json", plan)
        return
    holdout = evaluate(best["model"], "holdout_matched_vs_v3", games=32,
                       seed=1800000, simulations=48)
    interval = paired_interval(holdout) if not holdout["truncated"] else None
    plan.update(holdout_score=holdout["score_finished"], paired_95_interval=interval)
    if (holdout["truncated"] or holdout["score_finished"] < 0.625
            or interval[0] <= 0.5):
        plan["status"] = "not_promoted_holdout"
        save(OUT / "matched_selection.json", plan)
        return
    regression = evaluate(best["model"], "regression_matched_heuristic", games=12,
                          seed=1900000, simulations=48, opponent="heuristic")
    plan["heuristic_score"] = regression["score_finished"]
    plan["promote"] = not regression["truncated"] and regression["score_finished"] >= 0.9
    plan["status"] = "promotion_candidate" if plan["promote"] else "not_promoted_regression"
    plan["model_sha256"] = hashlib.sha256((ROOT / best["model"]).read_bytes()).hexdigest()
    save(OUT / "matched_selection.json", plan)


if __name__ == "__main__":
    main()
