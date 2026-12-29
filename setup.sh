#!/usr/bin/env bash
# Create a local environment. No system package manager or sudo required.
set -euo pipefail
cd -- "$(dirname -- "$0")"
backend=${1:-cpu}
case "$backend" in
    cpu|cu130) ;;
    *) echo 'Usage: ./setup.sh [cpu|cu130]' >&2; exit 2;;
esac
py=${PYTHON:-python3.12}
"$py" -c 'import sys; assert sys.version_info[:2]==(3,12), "Use Python 3.12"'
"$py" -m venv .venv
py=.venv/bin/python
"$py" -m pip install --upgrade pip
"$py" -m pip install --index-url "https://download.pytorch.org/whl/$backend" \
    "torch==2.10.0+$backend" "torchvision==0.25.0+$backend"
"$py" -m pip install -r requirements.txt
# Headless OpenCV replaces the GUI wheel on Linux servers.
"$py" -m pip install --no-deps ultralytics==8.4.98
"$py" -B aerotfc.py --help
echo "Next: python3 fetch_models.py inference   # or: python3 fetch_models.py all"
