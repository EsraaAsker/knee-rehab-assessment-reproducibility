# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: analysis/804_reproduction/drive4.sh
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#!/bin/bash
# Advance the new-rule (port4) grid by one ~105 s slice per invocation.
# Order: both arms seed by seed so a complete seed pair lands as early as possible.
# Never touches /downloads/exp/port (the old-rule set); everything goes to /downloads/exp/port4work.
export PORT_RAW=/downloads/raw/dataset
export PORT_SPLITS=/downloads/exp/splits
export PORT4_WORK=/downloads/exp/port4work
export PORT4_PACK=/downloads/exp/port/pack
mkdir -p "$PORT4_WORK"
cd /downloads/exp/code || exit 1
for job in base:1 loo:1 base:2 loo:2 base:3 loo:3; do
  cfg=${job%%:*}; seed=${job##*:}
  if [ "$seed" = "1" ]; then suf=""; else suf="_s${seed}"; fi
  for F in 0 1 2 3 4; do
    evaljson=/downloads/exp/port4work/eval4_f${F}_${cfg}${suf}.json
    [ -f "$evaljson" ] && continue
    export PORT_FOLD=$F PORT_SEED=$seed
    if [ "$cfg" = loo ]; then which=loo; else which=base; fi
    ck=$PORT4_WORK/ck4_f${F}_${cfg}${suf}.pt
    ep=0
    [ -f "$ck" ] && ep=$(python3 -c "import torch;print(torch.load('$ck',map_location='cpu',weights_only=False)['epoch'])" 2>/dev/null)
    best=$PORT4_WORK/best4_f${F}_${cfg}${suf}.pt
    if [ ! -f "$best" ]; then
      if [ "${ep:-0}" -lt 25 ]; then
        echo "SLICE train $cfg s$seed fold$F from epoch $ep"
        timeout 112 python3 port4.py train --config $cfg --minutes 1.1 2>/dev/null | grep -E '^epoch|budget|finished|resuming|mid-epoch'
        exit 0
      fi
      echo "SLICE select $cfg s$seed fold$F"
      python3 port4.py select --config $cfg 2>/dev/null | tail -2
      exit 0
    fi
    echo "SLICE eval $cfg s$seed fold$F"
    python3 eval_port4.py infer --config $cfg --minutes 5 2>/dev/null | tail -1
    python3 eval_port4.py metrics --config $cfg 2>/dev/null | grep -E '"L2"|"L3"|"SqL3"|"ExtL3"|"L1_exercise_acc"|"probe"|ckpt_epoch'
    python3 /downloads/exp/export_preds4.py $cfg $F $seed
    exit 0
  done
done
echo "ALL DONE"
