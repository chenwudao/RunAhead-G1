#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
src=$(python -c 'import mujoco,os;assert mujoco.__version__=="3.3.7";print(os.path.dirname(mujoco.__file__))')
for unit in roll stepsim guard_ensemble sole_clock sense_clock fleet fieldtouch race10; do
  out="$unit"; if [ "$unit" = race10 ]; then out=race10_dynamics; fi
  g++ -O3 -march=native -fopenmp -fno-math-errno -fPIC -shared -I"$src/include" "$unit.cpp" "$src/libmujoco.so.3.3.7" -Wl,-rpath,"$src" -o "$out.so"
done
