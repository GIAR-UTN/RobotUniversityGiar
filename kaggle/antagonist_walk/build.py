"""Write out/ (run.py + kernel-metadata.json) for a Kaggle round of a walk stage.

The kernel clones the published commit and unpacks the local, unpublished
training files on top of it (embedded below as base64), so a round needs no
push to the team's public repo. The kernel itself is private.

    python kaggle/antagonist_walk/build.py --stage walk_far [--minutes 120]
    kaggle kernels push -p kaggle/antagonist_walk/out_walk_far
"""
import argparse
import base64
import io
import json
import subprocess
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FILES = ["legged_gym/scripts/mjlab_train.py", "mjlab_tasks/moving_tiles.py",
         *sorted(str(p.relative_to(REPO)) for p in (REPO / "mjlab_tasks/antagonist").glob("*.py"))]

ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True, choices=["walk_two", "walk_far", "walk_point"])
ap.add_argument("--dataset", default=None, help="private dataset (user/slug) with the train_checkpoint.pt to start from; default: walk_v0")
ap.add_argument("--extra", default="--learning_rate 0.0001 --entropy_coef 0 --critic_warmup 30", help="more mjlab_train.py arguments")
ap.add_argument("--minutes", type=float, default=120)
a = ap.parse_args()
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as t:
    for f in FILES:
        t.add(REPO / f, arcname=f)
commit = subprocess.run(["git", "rev-parse", "giar/g1edu-antagonist"], cwd=REPO, capture_output=True, text=True,
                        check=True).stdout.strip()
src = (HERE / "run_template.py").read_text()
for k, v in {"@COMMIT@": commit, "@MINUTES@": str(a.minutes), "@STAGE@": a.stage, "@EXTRA@": a.extra, "@DATASET@": repr(bool(a.dataset)),
             "@OVERLAY@": base64.b64encode(buf.getvalue()).decode()}.items():
    assert src.count(k) == 1, k
    src = src.replace(k, v)
out = HERE / f"out_{a.stage}"
out.mkdir(exist_ok=True)
(out / "run.py").write_text(src)
slug = "rugiar-antagonist-" + a.stage.replace("_", "-")
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": f"jostabuyo/{slug}", "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script",
    "is_private": True, "enable_gpu": True, "machine_shape": "GPU_T4X2", "enable_internet": True,
    "dataset_sources": [a.dataset] if a.dataset else [], "competition_sources": [], "kernel_sources": []}, indent=1))
print(commit, len(src), "bytes;", len(FILES), "files:", *FILES)
