# WHAT IT DOES: PHYTMO optical/inertial agreement library. Reads the raw PHYTMO archive (inertial/lower, optical raw/rigid_bodies/lower), reconstructs sensor orientation from accelerometer + gyroscope + magnetometer (Mahony complementar
# FILE: evaluation/phy_lib.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
"""PHYTMO optical/inertial agreement library.

Reads the raw PHYTMO archive (inertial/lower, optical raw/rigid_bodies/lower),
reconstructs sensor orientation from accelerometer + gyroscope + magnetometer
(Mahony complementary filter), and compares it with the optical rigid-body
quaternions.
"""
import os, re, glob
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

ROOT = '/tmp/phy'
SENSORS = ['Lshin', 'Lthigh', 'Rshin', 'Rthigh']
BODIES = ['shin', 'thigh', 'shin2', 'thigh2']
PAT = re.compile(r'^([A-E])(\d{2})([A-Z]{3})([LR]?)(\d)_(\d)\.csv$')

# ---------------- quaternions (x, y, z, w) ----------------
def qmul(a, b):
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
        aw*bw - ax*bx - ay*by - az*bz], axis=-1)

def qconj(q):
    return np.concatenate([-q[..., :3], q[..., 3:4]], axis=-1)

def qnorm(q):
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return q / n

def qangle(q):
    """Rotation angle (deg) of a quaternion, in [0, 180]."""
    return 2.0 * np.degrees(np.arctan2(np.linalg.norm(q[..., :3], axis=-1), np.abs(q[..., 3])))

def qrot(q, v):
    """Rotate vector(s) v by quaternion(s) q."""
    v = np.asarray(v, dtype=float)
    vv = np.broadcast_to(v, q.shape[:-1] + (3,))
    p = np.concatenate([vv, np.zeros(q.shape[:-1] + (1,))], axis=-1)
    return qmul(qmul(q, p), qconj(q))[..., :3]

def qrotT(q, v):
    return qrot(qconj(q), v)

def mean_quat(qs):
    """Markley's quaternion average (sign-invariant)."""
    A = np.zeros((4, 4))
    for q in qs:
        q = q / np.linalg.norm(q)
        A += np.outer(q, q)
    w, v = np.linalg.eigh(A)
    m = v[:, np.argmax(w)]
    if m[3] < 0:
        m = -m
    return m / np.linalg.norm(m)

def q_angle_between(a, b):
    """Angle (deg) between two rotation sequences: angle of a^-1 * b."""
    return qangle(qmul(qconj(a), b))

# ---------------- IO ----------------
def parse_optical(path):
    """Return dict t, body -> quaternion array (x,y,z,w)."""
    names = pd.read_csv(path, skiprows=3, nrows=1, header=None).values[0]
    types = pd.read_csv(path, skiprows=2, nrows=1, header=None).values[0]
    kinds = pd.read_csv(path, skiprows=5, nrows=1, header=None).values[0]
    df = pd.read_csv(path, skiprows=7, header=None)
    res = {'t': df[1].values.astype(float)}
    for b in BODIES:
        idx = [i for i in range(len(names))
               if str(types[i]) == 'Rigid Body' and str(names[i]) == b and str(kinds[i]) == 'Rotation']
        if len(idx) == 4:
            res[b] = qnorm(fill_nan(df.iloc[:, idx].values.astype(float)))
    return res

def fill_nan(q):
    q = pd.DataFrame(q).ffill().bfill().values
    q = np.where(np.isnan(q), 0.0, q)
    n = np.linalg.norm(q, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return q / n

def load_imu(series, sensor, root=ROOT):
    f = os.path.join(root, 'inertial/lower', series[0], sensor, series + '.csv')
    a = pd.read_csv(f, header=None, skiprows=1).values.astype(float)
    t = a[:, 0] - a[0, 0]
    return t, np.radians(a[:, 1:4]), a[:, 4:7], a[:, 7:10]

def series_list(root=ROOT):
    rows = []
    for f in glob.glob(os.path.join(root, 'inertial/lower/*/*/*.csv')):
        p = os.path.relpath(f, os.path.join(root, 'inertial/lower')).split(os.sep)
        age, sensor, name = p
        m = PAT.match(name)
        if not m or sensor != 'Lshin':
            continue
        G, sub, ex, leg, perf, ser = m.groups()
        if ex not in ('SQT', 'KFE'):
            continue
        rows.append(dict(subject=G + sub, age=age, exercise=ex, leg=leg or 'NA',
                         perf=int(perf), series=int(ser), name=name[:-4]))
    d = pd.DataFrame(rows).drop_duplicates(subset=['subject', 'exercise', 'leg', 'perf', 'series'])
    return d.sort_values(['exercise', 'subject', 'leg', 'perf', 'series']).reset_index(drop=True)

# ---------------- optical knee angle and segmentation ----------------
def knee_angle(qp, qd):
    return qangle(qmul(qconj(qp), qd))

def rep_peaks(ang, fs):
    a = -ang
    k = max(3, int(fs * 0.4))
    a = a - np.convolve(a, np.ones(k) / k, mode='same')
    p, _ = find_peaks(a, distance=int(0.8 * fs),
                      prominence=max(np.percentile(a, 60) - np.percentile(a, 10), 1e-6))
    return p

def opt_bodies(leg):
    return ('thigh2', 'shin2') if leg == 'L' else ('thigh', 'shin')

# ---------------- Mahony AHRS ----------------
def mahony(gyr, acc, mag, t, kp=1.0, ki=0.05, q0=None):
    """Mahony complementary filter. gyr rad/s (sensor frame), acc g, mag uT.

    World frame: z up (gravity), heading from the magnetometer's horizontal
    projection.  Returns (N,4) quaternion, sensor -> world, xyz w.
    """
    N = len(gyr)
    a = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-9)
    m = mag / np.maximum(np.linalg.norm(mag, axis=1, keepdims=True), 1e-9)
    if q0 is None:
        q = init_quat(a[:200].mean(0), m[:200].mean(0))
    else:
        q = np.array(q0, dtype=float)
    # world magnetic reference from the initial attitude
    m_world = qrot(q, m[:200].mean(0))
    m_world[2] = 0.0
    m_world /= np.linalg.norm(m_world)
    bias = np.zeros(3)
    Q = np.empty((N, 4))
    dt = np.diff(t, prepend=t[0] - np.median(np.diff(t)))
    dt = np.clip(dt, 1e-4, 0.1)
    for i in range(N):
        v_a = qrotT(q, np.array([0.0, 0.0, 1.0]))     # predicted gravity in sensor frame
        v_m = qrotT(q, m_world)                        # predicted field in sensor frame
        e = np.cross(a[i], v_a) + np.cross(m[i], v_m)
        if ki > 0:
            bias += -ki * e * dt[i]
        w = gyr[i] - bias + kp * e
        th = np.linalg.norm(w) * dt[i]
        if th > 0:
            dq = np.array([*(w / np.linalg.norm(w) * np.sin(th/2)), np.cos(th/2)])
            q = qnorm(qmul(q, dq))
        Q[i] = q
    return Q

def init_quat(a, m):
    a = a / np.linalg.norm(a)
    v = np.cross(a, np.array([0.0, 0.0, 1.0]))
    c = np.dot(a, np.array([0.0, 0.0, 1.0]))
    s = np.linalg.norm(v)
    if s < 1e-8:
        q = np.array([0.0, 0.0, 0.0, 1.0]) if c > 0 else np.array([1.0, 0.0, 0.0, 0.0])
    else:
        q = np.array([v[0], v[1], v[2], c + 1.0])
        q = q / np.linalg.norm(q)
    mw = qrot(q, m)
    yaw = -np.arctan2(mw[1], mw[0])
    qy = np.array([0.0, 0.0, np.sin(yaw/2), np.cos(yaw/2)])
    return qnorm(qmul(qy, q))

def ang_speed(q, t):
    rel = qmul(qconj(q[:-1]), q[1:])
    ang = qangle(rel)
    return np.concatenate([[0.0], ang / np.maximum(np.diff(t), 1e-6)])

def est_lag(t_opt, sp_opt, t_imu, sp_imu, coarse=0.1):
    """Lag (s) such that optical time + lag = imu time."""
    go = np.arange(0, t_opt[-1], coarse)
    gi = np.arange(0, t_imu[-1], coarse)
    a = np.gradient(np.interp(go, t_opt, sp_opt))
    b = np.gradient(np.interp(gi, t_imu, sp_imu))
    n, m = len(b), len(a)
    if m <= n + 5:
        return 0.0, 0.0
    best = (-9, 0)
    for lag in range(0, m - n, 2):
        c = np.corrcoef(a[lag:lag+n], b)[0, 1]
        if c > best[0]:
            best = (c, lag)
    return best[1] * coarse, best[0]
