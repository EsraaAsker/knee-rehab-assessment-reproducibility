# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: analysis/804_reproduction/drive_cfg.sh
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#!/bin/bash
# Advance one extra configuration by one ~105 s slice per invocation.
# Usage: CFG=tw TW=1 ./drive_cfg.sh      (time-warping, base arm, seed 1)
#        CFG=w256 TW=0 ./drive_cfg.sh    (width-256 control, base arm, seed 1)
# Writes to the same work dir as the main grid; checkpoint names carry the config.
export PORT_RAW=/downloads/raw/dataset
export PORT_SPLITS=/downloads/exp/splits
export PORT4_WORK=/downloads/exp/port4work
export PORT4_PACK=/downloads/exp/port/pack
export PORT_TW=${TW:-0}
CFG=${CFG:-tw}
export PORT_SEED=1
mkdir -p "$PORT4_WORK"
cd /downloads/exp/code || exit 1
for F in 0 1 2 3 4; do
  evaljson=/downloads/exp/port4work/eval4_f${F}_${CFG}.json
  [ -f "$evaljson" ] && continue
  export PORT_FOLD=$F
  ck=$PORT4_WORK/ck4_f${F}_${CFG}.pt
  ep=0
  [ -f "$ck" ] && ep=$(python3 -c "import torch;print(torch.load('$ck',map_location='cpu',weights_only=False)['epoch'])" 2>/dev/null)
  best=$PORT4_WORK/best4_f${F}_${CFG}.pt
  if [ ! -f "$best" ]; then
    if [ "${ep:-0}" -lt 25 ]; then
      echo "SLICE train $CFG fold$F from epoch $ep"
      timeout 114 python3 port4.py train --config $CFG --minutes 1.5 2>/dev/null | grep -E '^epoch|budget|finished|resuming|mid-epoch'
      exit 0
    fi
    echo "SLICE select $CFG fold$F"
    python3 port4.py select --config $CFG 2>/dev/null | tail -2
    exit 0
  fi
  echo "SLICE eval $CFG fold$F"
  python3 eval_port4.py infer --config $CFG --minutes 5 2>/dev/null | tail -1
  python3 eval_port4.py metrics --config $CFG 2>/dev/null | grep -E '"L2"|"L3"|"SqL3"|"ExtL3"|ckpt_epoch'
  exit 0
done
echo "ALL DONE $CFG"
