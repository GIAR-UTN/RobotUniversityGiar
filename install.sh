#!/usr/bin/env bash
# One-command native setup for macOS/Linux — mirrors README.md §2 exactly.
# Not needed if you're using Docker Compose (see README §2's "Docker Compose"
# subsection) — that path has no venv/pip steps at all.
set -euo pipefail

RED='\033[31m'; GREEN='\033[32m'; YELLOW='\033[33m'; CYAN='\033[36m'; RESET='\033[0m'

WITH_KAGGLE=0
WITH_MJLAB=0
for arg in "$@"; do
  case "$arg" in
    --with-kaggle) WITH_KAGGLE=1 ;;
    --with-mjlab) WITH_MJLAB=1 ;;
    -h|--help)
      echo "Usage: ./install.sh [--with-kaggle] [--with-mjlab]"
      echo "  --with-kaggle   also install the 'kaggle' package for --backend kaggle training jobs"
      echo "  --with-mjlab    also build the SEPARATE .venv-mjlab for mjlab motion-tracking"
      echo "                  tasks (e.g. Rugiar-G1-Mimic). See docs/compute_backends.md."
      exit 0
      ;;
  esac
done

if ! command -v python3.12 &>/dev/null; then
  echo -e "${RED}python3.12 not found.${RESET}"
  echo -e "${YELLOW}macOS:${RESET}  brew install python@3.12"
  echo -e "${YELLOW}Linux:${RESET}  sudo apt install python3.12 python3.12-venv   (Debian/Ubuntu; use your distro's package manager otherwise)"
  exit 1
fi

echo -e "${CYAN}[1/7]${RESET} Creating venv at .venv ..."
python3.12 -m venv .venv

echo -e "${CYAN}[2/7]${RESET} Activating .venv ..."
# shellcheck source=/dev/null
source .venv/bin/activate

# torch/torchvision are intentionally NOT left unpinned: `pip install torch`
# grabs the newest release, and the project is validated against 2.9.0 /
# 0.24.0 (the exact pair the Dockerfile ships -- see Dockerfile's cu128
# upgrade step). Newer torch releases have already broken the prebuilt
# gymtorch.so in .torch_extensions/ (compiled against an older ABI) and
# downstream deps (genesis/mjlab), so pin them here instead. On linux/amd64
# match the Dockerfile's CUDA build (cu128, Blackwell/sm_120 support); on
# macOS/arm64 the +cu128 wheels don't exist, so use the generic PyPI wheels.
install_torch() {
  local pip_bin="$1"
  if [ "$(uname -m)" = "x86_64" ] && [ "$(uname -s)" = "Linux" ]; then
    "$pip_bin" install "torch==2.9.0+cu128" "torchvision==0.24.0+cu128" \
      --extra-index-url https://download.pytorch.org/whl/cu128
  else
    "$pip_bin" install "torch==2.9.0" "torchvision==0.24.0"
  fi
}

echo -e "${CYAN}[3/7]${RESET} Installing Python dependencies (this can take a few minutes) ..."
pip install --upgrade pip
install_torch pip
pip install matplotlib tensorboard xlsxwriter pandas tqdm scipy pygame trimesh rich-argparse viser pytest
pip install genesis-world warp-lang
pip install -e .

if [ "$WITH_KAGGLE" -eq 1 ]; then
  echo -e "${CYAN}[4/7]${RESET} Installing Kaggle cloud-training extra ..."
  pip install -e '.[cloud]'
  if [ ! -f "$HOME/.kaggle/kaggle.json" ]; then
    echo -e "${YELLOW}No ~/.kaggle/kaggle.json found yet — see README §2 'Kaggle (cloud GPU)' for how to get one.${RESET}"
  fi
else
  echo -e "${CYAN}[4/7]${RESET} Skipping Kaggle extra (pass --with-kaggle to include it)."
fi

# mjlab MUST live in its own venv, never in .venv above: the repo vendors a
# top-level rsl_rl/ that shadows PyPI rsl-rl-lib, and genesis pins mujoco 3.10
# while mjlab needs 3.11 (see docs/mjlab_migration.md R1, docs/compute_backends.md).
# Deliberately built with a SUBSHELL-free explicit interpreter path instead of
# `source`, so the .venv activated above stays the active one for this script.
if [ "$WITH_MJLAB" -eq 1 ]; then
  echo -e "${CYAN}[5/7]${RESET} Creating the separate mjlab venv at .venv-mjlab ..."
  python3.12 -m venv .venv-mjlab
  ./.venv-mjlab/bin/pip install --upgrade pip
  install_torch ./.venv-mjlab/bin/pip
  # tensordict pinned: the newest release requires torch>=2.11, which breaks
  # the torch 2.9.0 pin above (mjlab imports torch.jit.script, removed in 2.11+).
  # 0.14.1 is what the Dockerfile's uv resolution lands on for torch 2.9.
  ./.venv-mjlab/bin/pip install "tensordict==0.14.1"
  ./.venv-mjlab/bin/pip install pytest
  ./.venv-mjlab/bin/pip install -e '.[mjlab]'
else
  echo -e "${CYAN}[5/7]${RESET} Skipping mjlab venv (pass --with-mjlab to build .venv-mjlab)."
fi

# Non-destructive: only sets it if nothing else already points core.hooksPath
# somewhere else, so this never silently overrides a dev's own existing hook
# setup. See .githooks/pre-push's own header for what this actually runs (a
# non-blocking local test check before every push).
echo -e "${CYAN}[6/7]${RESET} Configuring git hooks (non-blocking pre-push test check) ..."
current_hooks_path="$(git config --local --get core.hooksPath || true)"
if [ -z "$current_hooks_path" ]; then
  git config core.hooksPath .githooks
elif [ "$current_hooks_path" != ".githooks" ]; then
  echo -e "${YELLOW}core.hooksPath is already set to '${current_hooks_path}' -- leaving it alone.${RESET}"
  echo -e "${YELLOW}Run 'git config core.hooksPath .githooks' yourself to opt into the pre-push check.${RESET}"
fi

echo -e "${CYAN}[7/7]${RESET} Done."
echo ""
echo -e "${GREEN}Setup complete.${RESET} Every new terminal session needs:"
echo -e "  ${CYAN}source .venv/bin/activate${RESET}"
echo -e "  ${CYAN}export SIMULATOR=genesis${RESET}   # required — legged_gym refuses to import without this set"
echo ""
if [ "$WITH_MJLAB" -eq 1 ]; then
  echo -e "${GREEN}.venv-mjlab is ready too.${RESET} You never activate it by hand —"
  echo -e "  ${CYAN}rugiar train${RESET} picks the right interpreter per task. See docs/compute_backends.md."
  echo ""
fi
echo "Next: README.md §2 'Train a policy' or 'Run the policy-switching demo'."
echo "Where each backend actually runs: docs/compute_backends.md"
