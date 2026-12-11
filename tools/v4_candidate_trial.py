"""Screen one further candidate, then confirm it on fresh paired seeds."""
import argparse
import hashlib
import time

from v4_experiment import ROOT, OUT, evaluate, paired_interval, save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--development-seed", required=True, type=int)
    parser.add_argument("--holdout-seed", required=True, type=int)
    parser.add_argument("--regression-seed", required=True, type=int)
    args = parser.parse_args()
    plan = vars(args).copy()
    plan.update(development_games=12, holdout_games=32, regression_games=12,
                promote=False, holdout_min_score=0.625, heuristic_min_score=0.9)
    save(OUT / f"{args.name}_protocol.json", plan)
    started = time.monotonic()
    while not (ROOT / args.checkpoint).exists():
        if time.monotonic() - started > 7200:
            raise TimeoutError(args.checkpoint)
        time.sleep(3)
    development = evaluate(args.checkpoint, f"development_{args.name}", games=12,
                           seed=args.development_seed, simulations=16)
    plan["development_score"] = development["score_finished"]
    if development["truncated"] or development["score_finished"] <= 0.5:
        plan["status"] = "not_promoted_development"
    else:
        holdout = evaluate(args.checkpoint, f"holdout_{args.name}_vs_v3", games=32,
                           seed=args.holdout_seed, simulations=48)
        interval = paired_interval(holdout) if not holdout["truncated"] else None
        plan.update(holdout_score=holdout["score_finished"], paired_95_interval=interval)
        if (holdout["truncated"] or holdout["score_finished"] < 0.625
                or interval[0] <= 0.5):
            plan["status"] = "not_promoted_holdout"
        else:
            regression = evaluate(args.checkpoint, f"regression_{args.name}_heuristic",
                                  games=12, seed=args.regression_seed, simulations=48,
                                  opponent="heuristic")
            plan["heuristic_score"] = regression["score_finished"]
            plan["promote"] = not regression["truncated"] and regression["score_finished"] >= 0.9
            plan["status"] = "promotion_candidate" if plan["promote"] else "not_promoted_regression"
    plan["model_sha256"] = hashlib.sha256((ROOT / args.checkpoint).read_bytes()).hexdigest()
    save(OUT / f"{args.name}_selection.json", plan)


if __name__ == "__main__":
    main()
