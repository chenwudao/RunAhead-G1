#!/bin/bash
# Work outside the project tree so that existing scores will never be overwritten.
set -eo pipefail
cd "$(dirname "$0")"
if [ -f .venv/bin/activate ];then source .venv/bin/activate;fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0
case "${1:-}" in
  paired|ablation|train|new) ;;
  *) echo 'usage: bash redo15.sh paired|ablation|train|new';exit 2;;
esac
if [ ! -f fieldtouch.so ];then bash build15.sh;fi
out=$(mktemp -d ../experiment-XXXXXX)
out=$(realpath "$out")
echo "$out"
if [ "$1" = train ];then
    # Train only in an isolated code copy to protect the frozen checkpoints.
    mkdir "$out/code"
    cp -a *.py *.sh *.cpp *.so *.pt *.json *.npy *.npz *.yaml robot_rl-main SuperMimic-Repro-Sim2Real-main e13i_0291000 "$out/code/"
    cd "$out/code"
    mkdir training
    for v in 11 12 13 14 15;do
      n=320;if [ "$v" -eq 11 ];then n=400;fi
      if [ "$v" -eq 15 ];then n=480;fi
      python -Bu posttrain.py "$v" "$n" "training/v$v" | tee "training/v$v.log"
      python -Bu choose.py "$v" "$n" | tee "training/choose$v.log"
      if [ "$v" -ge 14 ];then python -Bu adaptfield.py "$v" | tee "training/adapt$v.log";fi
    done
elif [ "$1" = paired ];then
    cp demo_cases.json "$out/cases.json"
    python -Bu run15.py "$out" v15
    python -Bu fieldtest.py "$out" v5
    python -Bu runadapt.py "$out" v14
elif [ "$1" = new ];then
    python -Bu ablate15.py "$out/block"
    python -Bu auditcourse.py "$out/block"
else
    for stage in ablation confirm; do
        folder="$out/$stage";mkdir "$folder";cp "../Evidence/$stage/cases.json" "$folder/"
        arms="full stock physics no_ppo no_mpc bank"
        if [ "$stage" = confirm ];then arms="bank no_mpc no_ppo physics stock full";fi
        for arm in $arms;do
           mkdir "$folder/$arm";cp "$folder/cases.json" "$folder/$arm/"
           python -Bu compare15.py "$folder/$arm" "$arm"
        done
        python - "$folder" $arms <<'PY'
import json,sys,pathlib
p=pathlib.Path(sys.argv[1]);(p/'freeze.json').write_text(json.dumps(dict(arms=sys.argv[2:],source='replay of archived inputs')))
PY
        python -Bu auditcourse.py "$folder"
    done
fi
