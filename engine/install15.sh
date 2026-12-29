#!/bin/bash
# Ubuntu 22.04 / Python 3.10 / CUDA 12.8 capable NVIDIA driver.
set -eo pipefail
cd "$(dirname "$0")"
command -v g++ >/dev/null
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c 'import torch;assert torch.cuda.is_available();print(torch.cuda.get_device_name())'
bash build15.sh
