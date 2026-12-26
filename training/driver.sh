# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: training/driver.sh
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#!/bin/bash
# Idempotent driver for the KneE-PAD neural grid on this box.
# Usage: driver.sh prep | one <fold> <config> | phase2 | phase3 | phase4
set -u
export PORT_RAW=/downloads/raw/dataset
export PORT_WORK=/downloads/exp/port
export PORT_SPLITS=/downloads/run/splits
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
RUN=/downloads/run
LOG=$RUN/logs
FLAGS=$RUN/flags
mkdir -p "$LOG" "$FLAGS"
say(){ echo "[$(date -Is)] $*" >> "$LOG/driver.log"; }

do_prep(){
  cd "$RUN" || return 1
  if [ ! -f "$FLAGS/prep.COMPLETION" ]; then
    $PY prep.py >> "$LOG/prep.log" 2>&1 || { say "prep FAILED"; return 1; }
    echo done > "$FLAGS/prep.COMPLETION"; say "prep complete"
  fi
  for w in base; do
    if [ ! -f "$PORT_WORK/pack/labels_$w.npy" ]; then
      $PY port2.py pack --which $w >> "$LOG/pack_$w.log" 2>&1 || { say "pack $w FAILED"; return 1; }
      say "pack $w complete"
    fi
  done
}

infer_done(){ python3 - "$1" "$2" <<'PY'
import sys, numpy as np, pathlib
w=pathlib.Path('/downloads/exp/port'); f,c=sys.argv[1],sys.argv[2]
p=w/f'infer_f{f}_{c}.npz'
print(int(np.load(p)['done']) if p.exists() else 0)
PY
}

one(){ # fold config
  local F=$1 C=$2
  local FLAG=$FLAGS/f${F}_${C}.COMPLETION
  if [ -f "$FLAG" ]; then say "f$F $C already complete"; return 0; fi
  local W=base; [ "$C" = loo ] && W=loo
  cd "$RUN" || return 1
  export PORT_FOLD=$F
  local L=$LOG/f${F}_${C}.log
  if [ ! -f "$PORT_WORK/pack/stats_f${F}_${W}.npz" ]; then
    $PY port2.py stats --which $W >> "$L" 2>&1 || { say "stats f$F $W FAILED"; return 1; }
  fi
  local tries=0
  while [ $tries -lt 8 ]; do
    $PY port2.py train --config $C --minutes 90 >> "$L" 2>&1
    if grep -q "train step finished" "$L"; then break; fi
    tries=$((tries+1)); say "train f$F $C not finished (attempt $tries); resuming from checkpoint"
    sleep 3
  done
  if ! grep -q "train step finished" "$L"; then say "train f$F $C FAILED after $tries retries"; return 1; fi
  local nwin=$(( $(python3 -c "import numpy as np;print(len(np.load('$PORT_WORK/pack/labels_$W.npy')))") * 4 ))
  tries=0
  while [ $tries -lt 8 ]; do
    local d; d=$(infer_done "$F" "$C")
    if [ "$d" -ge "$nwin" ]; then break; fi
    $PY eval_port.py infer --config $C --minutes 60 >> "$L" 2>&1
    tries=$((tries+1)); say "infer f$F $C at $(infer_done "$F" "$C")/$nwin, attempt $tries"
  done
  if [ "$(infer_done "$F" "$C")" -lt "$nwin" ]; then say "infer f$F $C INCOMPLETE"; return 1; fi
  $PY eval_port.py metrics --config $C >> "$L" 2>&1 || { say "metrics f$F $C FAILED"; return 1; }
  [ -f "$PORT_WORK/eval_f${F}_${C}.json" ] || { say "metrics f$F $C produced no eval json"; return 1; }
  date -Is > "$FLAG"
  $PY "$RUN/status_row.py" "$F" "$C" >> "$RUN/STATUS.md"
  say "f$F $C COMPLETE"
}

case "${1:-}" in
  prep) do_prep ;;
  one) one "$2" "$3" ;;
  phase2) for f in 2 3 4; do one "$f" w16 || exit 1; done ;;
  phase3) for f in 0 1; do one "$f" w16 || exit 1; done ;;
  phase4) for f in 0 1 2 3 4; do one "$f" modea || exit 1; done ;;
  *) echo "usage: $0 prep|one F C|phase2|phase3|phase4"; exit 2 ;;
esac
