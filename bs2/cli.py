import argparse


def main():
    parser = argparse.ArgumentParser(description="11x11 1v1 Battlesnake self-play")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="Self-play and train a policy/value network")
    train.add_argument("--output", default="runs/main")
    train.add_argument("--resume", help="Resume a checkpoint, including optimizer, replay and RNG")
    train.add_argument("--iterations", type=int, default=10, help="Additional iterations when resuming")
    train.add_argument("--games", type=int, default=16, help="Self-play games per iteration")
    train.add_argument("--train-steps", type=int, default=100)
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--replay-capacity", type=int, default=50000)
    train.add_argument("--channels", type=int, default=32)
    train.add_argument("--blocks", type=int, default=3)
    train.add_argument("--lr", type=float, default=0.001)
    improve = sub.add_parser("improve", help="Parallel tactical bootstrap and neural self-play curriculum")
    improve.add_argument("--output", default="runs/strong")
    improve.add_argument("--resume", help="Resume an improve checkpoint including replay and optimizer")
    improve.add_argument("--init", help="Initialize from weights only (also accepts v1 checkpoints)")
    improve.add_argument("--rounds", type=int, default=4)
    improve.add_argument("--bootstrap-games", type=int, default=96)
    improve.add_argument("--bootstrap-replay", help="Use existing expert replay instead of collecting initial games")
    improve.add_argument("--games", type=int, default=32)
    improve.add_argument("--steps", type=int, default=400)
    improve.add_argument("--batch-size", type=int, default=128)
    improve.add_argument("--workers", type=int, default=4)
    improve.add_argument("--replay-capacity", type=int, default=50000)
    improve.add_argument("--channels", type=int, default=32)
    improve.add_argument("--blocks", type=int, default=3)
    improve.add_argument("--lr", type=float, default=0.001)
    league = sub.add_parser("league", help="Experimental training against a frozen release")
    league.add_argument("--output", default="runs/league")
    league.add_argument("--init", default="runs/strong/best.pt")
    league.add_argument("--frozen", default="runs/strong/best.pt")
    league.add_argument("--frozen-simulations", type=int, default=16,
                        help="Search simulations for the frozen training opponent")
    league.add_argument("--frozen-depth", type=int, choices=(1, 2, 3), default=2,
                        help="Tactical depth for the frozen training opponent")
    league.add_argument("--balanced-seats", action="store_true",
                        help="Alternate candidate seats within each opponent kind; use games divisible by 8")
    league.add_argument("--replay", default="runs/strong/replay_000004.npz")
    league.add_argument("--resume")
    league.add_argument("--rounds", type=int, default=3)
    league.add_argument("--games", type=int, default=24)
    league.add_argument("--steps", type=int, default=400)
    league.add_argument("--batch-size", type=int, default=128)
    league.add_argument("--workers", type=int, default=3)
    league.add_argument("--simulations", type=int, default=8)
    league.add_argument("--max-turns", type=int, default=500)
    league.add_argument("--replay-capacity", type=int, default=50000)
    league.add_argument("--lr", type=float, default=0.0003)
    league.add_argument("--seed", type=int, default=2050)
    evaluate = sub.add_parser("evaluate", help="Paired-seat benchmark against a baseline or checkpoint")
    evaluate.add_argument("--model", default="heuristic-search", help="Checkpoint, heuristic, heuristic-search, random")
    evaluate.add_argument("--opponent", default="heuristic")
    evaluate.add_argument("--games", type=int, default=20, help="Must be even")
    evaluate.add_argument("--output", help="JSON evaluation report")
    evaluate.add_argument("--replay", help="Directory for per-game JSON replays")
    evaluate.add_argument("--workers", type=int, default=1, help="CPU evaluation processes")
    evaluate.add_argument("--rng-protocol", choices=("agent","seat"), default="seat",
                          help="Paired physical-seat random streams; agent reproduces v2")
    evaluate.add_argument("--engine", choices=("matrix", "legacy", "policy", "refined", "merged", "dynamic", "lean", "native"), default="matrix")
    evaluate.add_argument("--opponent-engine", choices=("matrix", "legacy", "policy", "refined", "merged", "dynamic", "lean", "native"), default="matrix")
    evaluate.add_argument("--opponent-simulations", type=int, help="Override the opponent's simulation count")
    evaluate.add_argument("--opponent-tactical-depth", type=int, choices=(1, 2, 3))
    evaluate.add_argument("--opponent-neural-weight", type=float)
    server = sub.add_parser("serve", help="Start the Battlesnake HTTP server")
    server.add_argument("--model", help="Checkpoint; omitted = heuristic evaluator + MCTS")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8000)
    server.add_argument("--budget-ms", type=float, default=300)
    server.add_argument("--engine", choices=("matrix", "legacy"), default="matrix")
    for p in (train, improve, evaluate, server):
        p.add_argument("--simulations", type=int,
                       default=8 if p is improve else 64 if p is train else 16)
        p.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
        p.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")
    for p in (evaluate, server):
        p.add_argument("--tactical-depth", type=int, choices=(1, 2, 3), default=2)
        p.add_argument("--neural-weight", type=float, default=0.2)
    for p in (train, improve, evaluate):
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--max-turns", type=int, default=500)
    args = parser.parse_args()
    try:
        if args.command == "league":
            from .league import league as run
        elif args.command == "improve":
            from .curriculum import improve as run
        elif args.command == "train":
            from .training import train as run
        elif args.command == "evaluate":
            from .evaluation import evaluate as run
        else:
            from .server import serve as run
        run(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
