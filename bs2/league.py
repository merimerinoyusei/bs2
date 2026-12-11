"""Experimental league training against a frozen reference opponent.

Unlike v2's easy-opponent curriculum, half the games target the frozen release.
Recent search targets receive half the minibatch. Value labels are explicitly
shaped: 75% terminal utility + 25% strategic teacher (not pure AlphaZero labels).
"""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from .encoding import encode
from .evaluation import Agent
from .game import initial_state, step
from .matrix_search import MatrixMCTS
from .model import NeuralEvaluator, load_checkpoint, save_checkpoint
from .search import choose
from .selfplay import Episode
from .strategy import canonical, strategic_value
from .training import ReplayBuffer, update


class BalancedReplay:
    def __init__(self, historical, recent):
        self.historical, self.recent = historical, recent

    def batch(self, size, rng):
        a = self.historical.batch(size-size//2, rng)
        b = self.recent.batch(size//2, rng) if size//2 else a
        return tuple(np.concatenate([x,y]) if size//2 else x for x,y in zip(a,b))


def league_game(job):
    seed, actor, frozen, simulations, max_turns, kind, *options = job
    torch.set_num_threads(1)
    model, _ = load_checkpoint(actor)
    evaluator = NeuralEvaluator(model)
    search = MatrixMCTS(evaluator, simulations, seed=seed+10_000, tactical_depth=3)
    rng = random.Random(seed)
    state = initial_state(rng)
    settings = options[0] if options else (16, 2)
    frozen_simulations, frozen_depth = settings[:2]
    seat = settings[2] if len(settings) > 2 else seed % 2
    if seat not in (0, 1):
        raise ValueError('Candidate seat must be 0 or 1')
    opponent = Agent(frozen if kind == 'frozen' else 'heuristic',
                     frozen_simulations, seed=seed+20_000,
                     tactical_depth=frozen_depth)
    xs, ps, players, teachers = [], [], [], []
    for _turn in range(max_turns):
        if kind == 'self':
            result = search.run(state, noise=True)
            for i in range(2):
                xs.append(encode(state,i));ps.append(result.policies[i]);players.append(i)
                teachers.append(strategic_value(state)*(1 if i == 0 else -1))
            actions = tuple(choose(result.policies[i],rng,1) for i in range(2))
        else:
            own = canonical(state,seat)
            result = search.run(own,noise=True)
            xs.append(encode(state,seat));ps.append(result.policies[0]);players.append(seat)
            teachers.append(strategic_value(own))
            actions = [None,None]
            actions[seat] = choose(result.policies[0],rng,1)
            actions[1-seat] = opponent.move(state,1-seat)
            actions = tuple(actions)
        state = step(state,actions,rng)
        if state.terminal:
            break
    utility = state.result if state.terminal else strategic_value(state)
    zs = np.asarray([0.75*utility*(1 if i == 0 else -1)+0.25*t
                     for i,t in zip(players,teachers)],dtype=np.float32)
    episode = Episode(np.asarray(xs,dtype=np.float32),np.asarray(ps,dtype=np.float32),
                      zs,state.turn,not state.terminal,utility)
    outcome = utility*(1 if seat == 0 else -1) if state.terminal else None
    return episode, {'kind':kind,'outcome':outcome,'seat':seat}


def league(args):
    if min(args.rounds,args.games,args.steps,args.batch_size,args.workers,args.max_turns) < 1:
        raise ValueError('Positive training counts required')
    if args.batch_size < 2:
        raise ValueError('Balanced replay needs batch-size >= 2')
    if args.simulations < 0 or getattr(args,'frozen_simulations',16) < 0:
        raise ValueError('Search simulation counts must be nonnegative')
    if getattr(args,'balanced_seats',False) and args.games % 8:
        raise ValueError('Balanced league seats require games divisible by 8')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = Path(args.output).resolve()
    out.mkdir(parents=True,exist_ok=True)
    history = ReplayBuffer(args.replay_capacity)
    start = 0
    if args.resume:
        model,saved = load_checkpoint(args.resume)
        if saved.get('league_format') != 1:
            raise ValueError('Expected a league checkpoint')
        start = saved['iteration']
        history.load(Path(args.resume).resolve().parent/saved['replay_file'])
        rng.bit_generator.state = json.loads(saved['numpy_rng'])
        torch.set_rng_state(saved['torch_rng'].cpu())
    else:
        if (out/'latest.pt').exists():
            raise ValueError('Use --resume or a new output')
        model,_ = load_checkpoint(args.init)
        if args.replay:
            history.load(args.replay)
        saved = {}
    optimizer = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    if args.resume:
        optimizer.load_state_dict(saved['optimizer'])
    if (out/f'iteration_{start+1:06d}.pt').exists():
        raise ValueError('Next checkpoint already exists')
    save_checkpoint(out/'actor.pt',model)
    frozen = str(Path(args.frozen).resolve())
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for iteration in range(start+1,start+args.rounds+1):
            started = time.perf_counter()
            recent = ReplayBuffer(args.replay_capacity)
            jobs = [(args.seed+iteration*100000+k,str(out/'actor.pt'),frozen,
                     args.simulations,args.max_turns,('frozen','self','frozen','heuristic')[k%4],
                     ((getattr(args,'frozen_simulations',16),getattr(args,'frozen_depth',2),
                       (k//4)%2) if getattr(args,'balanced_seats',False) else
                      (getattr(args,'frozen_simulations',16),getattr(args,'frozen_depth',2))))
                    for k in range(args.games)]
            outcomes = {'frozen':{'wins':0,'losses':0,'draws':0,'truncated':0},
                        'heuristic':{'wins':0,'losses':0,'draws':0,'truncated':0},
                        'self':{'wins':0,'losses':0,'draws':0,'truncated':0}}
            seat_counts = {kind:{'0':0,'1':0} for kind in outcomes}
            for k,(episode,detail) in enumerate(pool.map(league_game,jobs),1):
                history.add(episode);recent.add(episode)
                key = ('truncated' if detail['outcome'] is None else 'wins' if detail['outcome']>0
                       else 'losses' if detail['outcome']<0 else 'draws')
                outcomes[detail['kind']][key] += 1
                seat_counts[detail['kind']][str(detail['seat'])] += 1
                if k%4 == 0:
                    print(json.dumps({'round':iteration,'games':k,'total':args.games,
                                      'samples':len(recent.samples)}),flush=True)
            loss = update(model,optimizer,BalancedReplay(history,recent),rng,
                          steps=args.steps,batch_size=args.batch_size,device='cpu')
            replay_file = f'replay_{iteration:06d}.npz'
            history.save(out/replay_file)
            extra = dict(league_format=1,iteration=iteration,optimizer=optimizer.state_dict(),
                         replay_file=replay_file,numpy_rng=json.dumps(rng.bit_generator.state),
                         torch_rng=torch.get_rng_state(),training_args=vars(args),
                         value_target='0.75 terminal utility + 0.25 strategic teacher',
                         frozen_opponent=frozen)
            save_checkpoint(out/f'iteration_{iteration:06d}.pt',model,**extra)
            save_checkpoint(out/'latest.pt',model,**extra)
            save_checkpoint(out/'actor.pt',model)
            metrics = {'round':iteration,'outcomes':outcomes,'recent_samples':len(recent.samples),
                       'samples':len(history.samples),'candidate_seats':seat_counts,
                       'seconds':time.perf_counter()-started,**loss}
            with (out/'metrics.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(metrics)+'\n')
            print(json.dumps(metrics),flush=True)
