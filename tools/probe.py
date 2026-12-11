import argparse
import json
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from bs2.game import initial_state, step
from bs2.baseline import HeuristicEvaluator
from bs2.matrix_search import MatrixMCTS
from bs2.strategy import canonical
from bs2.search import choose, MCTS
from bs2.model import NeuralEvaluator, load_checkpoint

p = argparse.ArgumentParser()
p.add_argument('--games', type=int, default=20)
p.add_argument('--depth', type=int, default=2)
p.add_argument('--simulations', type=int, default=0)
p.add_argument('--opponent', default='heuristic')
p.add_argument('--seed', type=int, default=1000)
p.add_argument('--model')
p.add_argument('--output', default='runs/probe.json')
a = p.parse_args()
torch.set_num_threads(1)
e = NeuralEvaluator(load_checkpoint(a.model)[0]) if a.model else None
baseline = HeuristicEvaluator()
w = l = d = truncated = 0
start = time.perf_counter()
details = []
for game in range(a.games):
    rng = random.Random(a.seed + game // 2)
    move_rng = random.Random(a.seed + game // 2 + 100000)
    s = initial_state(rng)
    seat = game % 2
    search = MatrixMCTS(e, a.simulations, seed=a.seed+game//2, tactical_depth=a.depth)
    opp_search = MCTS(baseline, 32, seed=a.seed+game//2+1)
    elapsed = []
    for turn in range(600):
        actions = [None, None]
        own = canonical(s, seat)
        t = time.perf_counter()
        policies = search.run(own).policies
        elapsed.append(time.perf_counter()-t)
        actions[seat] = choose(policies[0], move_rng, temperature=1)
        other = canonical(s, 1-seat)
        if a.opponent == 'heuristic-search':
            policy = opp_search.run(other).policies[0]
        elif a.opponent == 'tactical':
            policy = MatrixMCTS(simulations=0,tactical_depth=1,seed=game*1000+turn).run(other).policies[0]
        else:
            policy = baseline(other)[0][0]
        actions[1-seat] = choose(policy, move_rng)
        s = step(s, tuple(actions), rng)
        if s.terminal:
            break
    outcome = s.result * (1 if seat == 0 else -1) if s.terminal else None
    w += outcome == 1
    l += outcome == -1
    d += outcome == 0
    truncated += outcome is None
    detail = dict(game=game,seat=seat,result=outcome,turns=s.turn,
                  ms=sum(elapsed)/len(elapsed)*1000)
    details.append(detail)
    print(json.dumps(detail),flush=True)
report = dict(wins=w,losses=l,draws=d,truncated=truncated,seconds=time.perf_counter()-start,
              args=vars(a),details=details)
Path(a.output).parent.mkdir(parents=True,exist_ok=True)
Path(a.output).write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
