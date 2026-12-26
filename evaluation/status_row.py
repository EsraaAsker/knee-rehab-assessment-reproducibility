# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: evaluation/status_row.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
import json, sys, pathlib
w = pathlib.Path('/downloads/exp/port'); f, c = sys.argv[1], sys.argv[2]
d = json.load(open(w / f'eval_f{f}_{c}.json'))
keys = ['L1_exercise_acc', 'L2', 'L2_flat', 'L3', 'SqL3', 'ExtL3', 'probe', 'ckpt_epoch', 'inner_flat_macro_f1']
def fmt(k):
    v = d.get(k)
    if isinstance(v, float): return f'{v:.4f}'
    return str(v)
row = f"| fold {f} | {c} | " + " | ".join(fmt(k) for k in keys) + f" | n_test {d.get('n_test_trials')} | n_L3 {d.get('n_L3')} |"
print(row)
