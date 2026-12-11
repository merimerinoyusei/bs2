"""Recover completed game outcomes from an interrupted, frozen evaluation."""
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bs2.evaluation import _play_game


def main():
    source=Path('runs/deep48-final.log')
    completed={}
    for line in source.read_text(encoding='utf-8-sig').splitlines():
        try:r=json.loads(line)
        except (ValueError,UnicodeError):continue
        if 'game' in r and 'candidate_seat' in r and 'outcome' in r:
            completed[r['game']-1]=r
    path=Path('runs/strong/best.pt').resolve()
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest=='2d96e92d8644c79d2917ad5f6d9a646f6d3704c21bd96f77c60a40437b21264c'
    args=Namespace(model=str(path),opponent=str(path),engine='matrix',opponent_engine='matrix',
                   simulations=48,opponent_simulations=16,tactical_depth=3,opponent_tactical_depth=2,
                   neural_weight=0.2,opponent_neural_weight=0.2,threads=1,device='cpu',
                   seed=46000,rng_protocol='seat',max_turns=500,replay=False)
    missing=[k for k in range(24) if k not in completed]
    recovered=len(completed);times=[];started=time.perf_counter()
    journal=Path('runs/deep48-recovered.jsonl')
    with ProcessPoolExecutor(max_workers=3) as pool:
        for detail,timing,_ in pool.map(_play_game,[(args,k) for k in missing]):
            completed[detail['game']-1]=detail;times.extend(timing)
            with journal.open('a',encoding='utf-8') as f:f.write(json.dumps(detail)+'\n')
            print(json.dumps(detail),flush=True)
    counts={key:sum(g['outcome']==key for g in completed.values())
            for key in ('wins','losses','draws','truncated')}
    report={'model':'runs/strong/best.pt','opponent':'runs/strong/best.pt','model_sha256':digest,
            'opponent_sha256':digest,'games':24,'seed':46000,'rng_protocol':'seat',
            'simulations':48,'opponent_simulations':16,'engine':'matrix','opponent_engine':'matrix',
            'tactical_depth':3,'opponent_tactical_depth':2,'neural_weight':0.2,'opponent_neural_weight':0.2,
            **counts,'score_finished':(counts['wins']+0.5*counts['draws'])/(24-counts['truncated']),
            'recovered_games':recovered,'resumed_seconds':time.perf_counter()-started,
            'timing_note':'Timing covers only resumed games; original timing was not recoverable',
            'timing_games':[k+1 for k in missing],
            'resumed_decision_ms':{'mean':float(np.mean(times)*1000),'p95':float(np.percentile(times,95)*1000)},
            'details':[completed[k] for k in range(24)]}
    out=Path('runs/v3_final/deep48_vs_v2.json');out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
