# WHAT IT DOES: Optical (mocap) reader for PHYTMO raw CSV exports. Each file has a multi-line header: row 2 = marker/body types, row 3 = names, row 5 = channel kinds (Rotation / Position), row 6 = header labels; data starts at row 7. On
# FILE: training/opt_io.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
"""Optical (mocap) reader for PHYTMO raw CSV exports.

Each file has a multi-line header: row 2 = marker/body types, row 3 = names,
row 5 = channel kinds (Rotation / Position), row 6 = header labels; data starts
at row 7.  Only rigid-body rotations for the lower-limb bodies are kept.

Verbatim from the recovered pipeline.
"""
import numpy as np
import pandas as pd

BODIES = ['shin', 'thigh', 'shin2', 'thigh2']


def parse_optical(path):
    hdr = pd.read_csv(path, skiprows=6, nrows=1, header=None).values[0]
    names = pd.read_csv(path, skiprows=3, nrows=1, header=None).values[0]
    types = pd.read_csv(path, skiprows=2, nrows=1, header=None).values[0]
    kinds = pd.read_csv(path, skiprows=5, nrows=1, header=None).values[0]
    df = pd.read_csv(path, skiprows=7, header=None)
    out = {}
    for i in range(len(hdr)):
        nm = str(names[i]); ty = str(types[i]); kd = str(kinds[i])
        if ty == 'Rigid Body' and nm in BODIES:
            out.setdefault(nm, {'rot': [], 'pos': []})
            if kd == 'Rotation':
                out[nm]['rot'].append(i)
            elif kd == 'Position':
                out[nm]['pos'].append(i)
    t = df[1].values.astype(float)
    res = {'t': t}
    for b, v in out.items():
        if len(v['rot']) == 4:
            q = df.iloc[:, v['rot']].values.astype(float)  # X,Y,Z,W
            res[b] = {'q': q, 'pos': df.iloc[:, v['pos']].values.astype(float)}
    return res
