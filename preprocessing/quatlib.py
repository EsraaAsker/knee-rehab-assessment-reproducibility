# WHAT IT DOES: Quaternion helpers (x, y, z, w convention). Verbatim from the recovered pipeline.
# FILE: preprocessing/quatlib.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
"""Quaternion helpers (x, y, z, w convention).  Verbatim from the recovered pipeline."""
import numpy as np


def qmul(a, b):
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def qconj(q):
    return np.concatenate([-q[..., :3], q[..., 3:4]], axis=-1)


def qnorm(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def ang_speed_deg(q, t):
    q = qnorm(q)
    dq = qmul(q[1:], qconj(q[:-1]))
    ang = 2 * np.degrees(np.arctan2(np.linalg.norm(dq[:, :3], axis=1), np.abs(dq[:, 3])))
    dt = np.diff(t); dt[dt <= 0] = 1e-6
    return ang / dt
