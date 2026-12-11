"""Package validated source, trained weights, replay and benchmark evidence."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED


def main():
    root = Path(__file__).resolve().parents[1]
    best = root / "runs/strong/best.pt"
    digest = hashlib.sha256(best.read_bytes()).hexdigest()
    for name in ("heuristic.json", "heuristic-search.json", "http.json"):
        report = json.loads((root / "runs/benchmarks" / name).read_text())
        assert report["model_sha256"] == digest, name
    files = [root / name for name in ("README.md", "README_V1.md", "RESULTS.md", "BENCHMARKS.md",
                                      "pyproject.toml", "requirements.txt", ".gitignore")]
    for directory in ("bs2", "tests", "tools"):
        files += sorted((root / directory).glob("*.py"))
    for directory in ("runs/strong", "runs/benchmarks", "runs/validation", "verification"):
        files += sorted(p for p in (root / directory).rglob("*")
                        if p.is_file() and p.name != "actor.pt" and "__pycache__" not in p.parts)
    for name in ("latest.pt", "replay_000003.npz", "metrics.jsonl"):
        files.append(root / "runs/initial" / name)
    manifest = {"format": 2, "selected_model_sha256": digest,
                "files": [{"path": p.relative_to(root).as_posix(), "bytes": p.stat().st_size,
                           "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]}
    dist = root / "dist"
    dist.mkdir(exist_ok=True)
    destination = dist / "bs2.zip"
    with ZipFile(destination, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, "bs2/" + path.relative_to(root).as_posix())
        archive.writestr("bs2/MANIFEST.json", json.dumps(manifest, indent=2))
    with ZipFile(destination) as archive:
        assert archive.testzip() is None
        with tempfile.TemporaryDirectory(prefix="bs2-release-") as temporary:
            archive.extractall(temporary)
            packaged = Path(temporary) / "bs2"
            check = subprocess.run([sys.executable, "-m", "bs2", "--help"], cwd=packaged,
                                   capture_output=True, text=True)
            assert check.returncode == 0, check.stderr
            check = subprocess.run([sys.executable, "-c",
                                    "from bs2.model import load_checkpoint; "
                                    "m,d=load_checkpoint('runs/strong/best.pt'); "
                                    "assert m.config['head_activation']=='silu'; "
                                    "assert d['curriculum_format']==1"],
                                   cwd=packaged, capture_output=True, text=True)
            assert check.returncode == 0, check.stderr
    print(json.dumps({"file": str(destination), "bytes": destination.stat().st_size,
                      "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                      "files": len(files)+1, "model_sha256": digest,
                      "checks": ["ZIP integrity", "packaged CLI", "packaged checkpoint"]}))


if __name__ == "__main__":
    main()
