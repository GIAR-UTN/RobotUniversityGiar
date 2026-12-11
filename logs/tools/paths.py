"""Where the tools find things, the same from a plain clone (everything in one repo) and from the
worktree layout they were born in (RobotUniversityGiar-antagonist training, RobotUniversityGiar-hands
serving the web, the venvs in RobotUniversityGiar). Import after os.chdir(REPO)."""
import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _first(*cands):
    for c in cands:
        if os.path.exists(c):
            return c
    return cands[0]


# the mjlab interpreter: this repo's own venv, else the main checkout's beside it
PY = _first(os.path.join(REPO, ".venv-mjlab/bin/python"),
            os.path.join(os.path.dirname(REPO), "RobotUniversityGiar/.venv-mjlab/bin/python"))
# the checkout whose web serves the policies: a sibling -hands worktree if there is one, else this repo
_hands = os.path.join(os.path.dirname(REPO), "RobotUniversityGiar-hands")
WEB_REPO = _hands if os.path.isdir(_hands) and os.path.realpath(_hands) != os.path.realpath(REPO) else REPO
WEB_POLICIES = os.path.join(WEB_REPO, "policies")


def link_into_web(folder: str, name: str) -> None:
    """Make policies/<name> visible to the web's checkout (nothing to do when it is this repo)."""
    dst = os.path.join(WEB_POLICIES, name)
    if os.path.realpath(WEB_POLICIES) == os.path.realpath(os.path.join(REPO, "policies")):
        return
    if not os.path.lexists(dst):
        os.symlink(os.path.abspath(folder), dst)
