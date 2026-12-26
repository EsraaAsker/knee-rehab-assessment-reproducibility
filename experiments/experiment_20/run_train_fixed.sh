# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: experiments/experiment_20/run_train_fixed.sh
# READS: the inputs named below, plus anything passed as an argument or environment variable
# WRITES: the outputs named below, or the paths given as arguments
# INVOKE: python run_train_fixed.sh
#
#!/bin/bash
# advance one training run on the audit-fixed port4 (RNG complete at every checkpoint)
export PORT_NO_EMG=1 PORT4_WORK=/downloads/exp/port_fix PORT_SPLITS=/downloads/work/splits PORT4_PACK=/downloads/exp/port/pack
CFG=${1:-modea}; FOLD=${2:-0}; SEED=${3:-1}; TMO=${4:-100}
export PORT_FOLD=$FOLD PORT_SEED=$SEED
end=$((SECONDS+TMO))
while [ $SECONDS -lt $end ]; do
  timeout $((end-SECONDS)) python3 fixed/port4.py train --config $CFG --minutes 0.4 >> /tmp/fix_${CFG}_f${FOLD}_s${SEED}.log 2>&1
  n=$(python3 -c "import json;print(len(json.load(open('/downloads/exp/port_fix/log4_f${FOLD}_${CFG}$([ $SEED -eq 1 ] && echo '' || echo _s${SEED}).json'))))" 2>/dev/null || echo 0)
  [ "$n" -ge 25 ] && break
done
tail -1 /tmp/fix_${CFG}_f${FOLD}_s${SEED}.log
