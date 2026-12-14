#!/usr/bin/env bash
# Two-way sign language web app (app/server.py). One GPU, about 5 GB. Setup and model files: README.md
# Run inside the conda env of README.md (conda activate Uni-Sign); model files in ./sign_app_models
#   bash app/run.sh                    # GPU 0, http://127.0.0.1:7860
#   GPU=1 PORT=7861 bash app/run.sh
# Open it from a laptop through a tunnel (camera and microphone need https or localhost):
#   VS Code Remote-SSH: "Ports" panel -> Forward a Port -> 7860, then http://localhost:7860
#   or: ssh -L 7860:localhost:7860 <user>@<this server>
set -euo pipefail
py=${PYTHON:-python}     # the Python of the active conda env (conda activate Uni-Sign)
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# onnxruntime-gpu needs the pip CUDA 12 / cuDNN 9 libraries, else RTMPose silently runs on the CPU
nv=$($py -c 'import site; print(site.getsitepackages()[0])')/nvidia
for c in cublas cuda_runtime cudnn cufft curand nvjitlink; do
  LD_LIBRARY_PATH=$nv/$c/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
done
export LD_LIBRARY_PATH PYTHONPATH=$repo/demo/rtmlib-main CUDA_VISIBLE_DEVICES=${GPU:-0}
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
cd "$repo"
exec $py app/server.py --host "${HOST:-127.0.0.1}" --port "${PORT:-7860}" "$@"
