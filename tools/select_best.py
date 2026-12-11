"""Select among checkpoints on a common development benchmark, never the final test."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

p = argparse.ArgumentParser()
p.add_argument("--reports", nargs="+", required=True)
p.add_argument("--output", required=True)
a = p.parse_args()
reports = [json.loads(Path(path).read_text()) for path in a.reports]
keys = ("opponent", "seed", "games", "simulations", "engine", "tactical_depth", "neural_weight", "max_turns")
signature = {k: reports[0][k] for k in keys}
for report in reports:
    if {k: report[k] for k in keys} != signature:
        raise ValueError("Validation reports must use identical settings")
    digest = hashlib.sha256(Path(report["model"]).read_bytes()).hexdigest()
    if digest != report["model_sha256"]:
        raise ValueError("Checkpoint changed since validation")
best = max(enumerate(reports), key=lambda pair: ((pair[1]["wins"] + 0.5 * pair[1]["draws"]) / pair[1]["games"], pair[0]))[1]
out = Path(a.output)
out.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(best["model"], out)
receipt = {"criterion": "development score including truncations as zero, later round breaks ties",
           "source": best["model"], "sha256": best["model_sha256"], "benchmark": signature,
           "selected_wins": best["wins"], "selected_losses": best["losses"],
           "candidates": [{"model": r["model"], "wins": r["wins"], "losses": r["losses"],
                           "draws": r["draws"], "truncated": r["truncated"]} for r in reports]}
out.with_suffix(".selection.json").write_text(json.dumps(receipt, indent=2))
print(json.dumps(receipt))
