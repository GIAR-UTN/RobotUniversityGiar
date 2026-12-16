"""Runs mjlab_tasks/antagonist/point_distill.py (a plain script: with ``-m`` the repo's own rsl_rl shadows the installed one)."""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.environ.setdefault("SIMULATOR", "mjlab")

from mjlab_tasks.antagonist.point_distill import main  # noqa: E402

if __name__ == "__main__":
    main()
