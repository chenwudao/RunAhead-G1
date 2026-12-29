#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
mode=${1:-sim}
caseid=${2:-150022}
if [ -f .venv/bin/activate ];then source .venv/bin/activate;fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE PYTHONDONTWRITEBYTECODE=1 DEPLOY_VERSION=15
if [ ! -f fieldtouch.so ];then bash build15.sh;fi
if [ ! -f adapt15.pt ];then echo "Run bash prepare15.sh first.";exit 1;fi
folder=$(mktemp -d "$PWD"/demo-XXXXXXXX)
echo "$folder"
python - "$caseid" "$folder" <<'PY'
import sys,pathlib,json
x=[c for c in json.load(open('demo_cases.json')) if c['id']==sys.argv[1]]
assert len(x)==1,'case id must be in demo_cases.json'
pathlib.Path(sys.argv[2],'cases.json').write_text(json.dumps(x))
PY
if [ "$mode" = ros ];then
    source /opt/ros/humble/setup.bash
    export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=${RUNAHEAD_DOMAIN:-93}
    python -Bu ros_monitor15.py "$folder" >"$folder/listener.log" 2>&1 &
    listener=$!
    python -Bu ros_live15.py "$folder" >"$folder/sim.log" 2>&1 || { cat "$folder/sim.log";exit 1; }
    wait "$listener" || { cat "$folder/listener.log";exit 1; }
    cat "$folder/ros_check.json"
else
    python -Bu run15.py "$folder" v15
fi
