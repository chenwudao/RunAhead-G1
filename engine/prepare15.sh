#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
if [[ -f .venv/bin/activate ]]; then source .venv/bin/activate; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
python fetch_assets.py "$@"
bash build15.sh
for stage in 14 15; do
    if [[ ! -s "adapt$stage.pt" ]]; then
        python -Bu adaptfield.py "$stage"
    fi
done
