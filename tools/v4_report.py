"""Summarize completed trial evidence without changing the adoption gates."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/v4"


def main():
    selections = {}
    for name in ("selection", "anchor_selection", "anchor_replication_selection",
                 "matched_selection", "balanced_selection"):
        path = OUT / (name + ".json")
        if path.exists():
            selections[name] = json.loads(path.read_text(encoding="utf-8"))
    chosen = next((s for s in selections.values() if s.get("promote")), None)
    required = {"selection", "anchor_selection", "matched_selection", "balanced_selection"}
    if not required.issubset(selections):
        raise RuntimeError("Trials are incomplete; do not publish a final summary yet")
    selected = None
    if chosen:
        selected = chosen.get("selected_model") or chosen.get("model") or chosen.get("checkpoint")
        source = ROOT / selected
        target = OUT / "best.pt"
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise RuntimeError("Refusing to replace an already-selected model")
        shutil.copyfile(source, target)
        if source.stem.startswith("iteration_"):
            replay = source.with_name(source.name.replace("iteration_", "replay_")).with_suffix(".npz")
            shutil.copyfile(replay, OUT / replay.name)
    reports = []
    for path in sorted(OUT.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "details" in data and "score_finished" in data:
            reports.append((path.name, data))
    lines = ["# V4 additional training trial (2026-12-11)", "",
             "Frozen V3: `b64136052bea2f0fc809f65792e5b9e171a2d02e617f770af6bd69aa1d499019`.",
             "Source baseline: commit `a269f029f6583e474b98172face4edcdab28a6b4`.", "",
             "144 completed training games: 3 x 16 original league games, 2 x 32 matched-opponent games, and 32 balanced-seat games.",
             "The anchored candidate uses 75% frozen V3 parameters plus 25% of the third original league checkpoint.",
             "Development games choose candidates. Holdout blocks use disjoint board seeds. All direct checkpoint comparisons use equal search settings on both sides.", "",
             "| Report | Games | W | L | D | Truncated | Score | Simulations | Seed |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, data in reports:
        lines.append(f"| [{name}](runs/v4/{name}) | {data['games']} | {data['wins']} | {data['losses']} | {data['draws']} | {data['truncated']} | {data['score_finished']:.4f} | {data['simulations']} | {data['seed']} |")
    lines += ["", "## Decision", "", f"Selected source: `{selected}`." if selected else "No candidate passed the promotion gates. Frozen V3 remains recommended.",
              "", "Gates: holdout score >= 0.625, descriptive paired-bootstrap lower 95% bound > 0.5, no truncated games, and heuristic score >= 0.9.",
              "A single predeclared 32-game replication is allowed only for the fixed anchored candidate if its initial score meets the threshold but the interval remains inconclusive.",
              "Multiple candidates and seed blocks were explored. These bootstrap intervals are descriptive, not a familywise sequential significance guarantee. Results do not establish superiority over external strong Battlesnakes.",
              "Offline comparison uses fixed simulation counts without a move deadline. HTTP timing is measured separately with a soft 300ms budget.", "",
              "## Training changes", "", "`league --frozen-depth` and `--frozen-simulations` configure the training opponent. Their defaults preserve the previous trajectory.",
              "`--balanced-seats` uses both physical seats within each opponent kind and requires games divisible by 8. Previously, kind scheduling and seed parity put every frozen-opponent game in the same candidate seat.",
              "The inference engine and movement rules are unchanged.", "",
              "The existing portable Windows ZIP still contains V3. A selected V4 checkpoint is used with the Python server, not automatically by that ZIP.", ""]
    (ROOT / "V4_TRIALS.md").write_text("\n".join(lines), encoding="utf-8")
    summary = {"selected_source": selected, "promote": bool(chosen), "selections": selections,
               "selected_sha256": hashlib.sha256((OUT / "best.pt").read_bytes()).hexdigest() if chosen else None,
               "reports": [name for name, _ in reports]}
    (OUT / "trial_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected": selected, "promote": bool(chosen), "reports": len(reports)}))


if __name__ == "__main__":
    main()
