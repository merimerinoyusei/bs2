"""Package the completed experiment separately from the fixed v2 release."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tempfile
from zipfile import ZipFile,ZIP_DEFLATED

root=Path(__file__).resolve().parents[1]
assert (root/'TRIALS.md').is_file()
files=[root/name for name in ('README.md','README_V1.md','README_V2.md','RESULTS.md',
                              'BENCHMARKS.md','TRIALS.md','V3_RECIPE.json','requirements.txt','pyproject.toml','.gitignore')]
for directory in ('bs2','tests','tools'):
    files += sorted(p for p in (root/directory).rglob('*')
                    if p.is_file() and p.suffix in ('.py','.c','.dll') and '__pycache__' not in p.parts)
for directory in ('runs/strong','runs/league','runs/v3_development','runs/v3_validation',
                  'runs/v3_final','verification'):
    files += sorted(p for p in (root/directory).rglob('*')
                    if p.is_file() and p.name!='actor.pt' and '__pycache__' not in p.parts)
files += [root/'runs/tests-v3-final.log',root/'runs/native-validation.log',
          root/'runs/league-training.log',root/'runs/deep48-final.log',root/'runs/deep48-recovered.jsonl']
manifest={'kind':'v3-experimental','files':[{'path':p.relative_to(root).as_posix(),
          'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]}
destination=root/'dist/bs2-v3-trial.zip';destination.parent.mkdir(exist_ok=True)
with ZipFile(destination,'w',ZIP_DEFLATED,compresslevel=6) as z:
    for p in files:z.write(p,'bs2/'+p.relative_to(root).as_posix())
    z.writestr('bs2/MANIFEST.json',json.dumps(manifest,indent=2))
with ZipFile(destination) as z:
    assert z.testzip() is None
    with tempfile.TemporaryDirectory(prefix='bs2-v3-check-') as directory:
        z.extractall(directory)
        result=subprocess.run([sys.executable,'-m','bs2','--help'],cwd=Path(directory)/'bs2',
                               capture_output=True,text=True)
        assert result.returncode==0,result.stderr
        result=subprocess.run([sys.executable,'-c',
            "import torch; torch.set_num_threads(1); "
            "from bs2.model import load_checkpoint,NeuralEvaluator; "
            "from bs2.game import initial_state; import random; "
            "m,d=load_checkpoint('runs/league/iteration_000003.pt'); "
            "assert d['league_format']==1; "
            "p,v=NeuralEvaluator(m)(initial_state(random.Random(0))); "
            "assert p.shape==(2,4); assert abs(p.sum()-2)<1e-5"],
            cwd=Path(directory)/'bs2',capture_output=True,text=True)
        assert result.returncode==0,result.stderr
print(json.dumps({'file':str(destination),'files':len(files)+1,'bytes':destination.stat().st_size,
                  'sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),
                  'checks':['ZIP CRC','packaged CLI','packaged model inference']}))
