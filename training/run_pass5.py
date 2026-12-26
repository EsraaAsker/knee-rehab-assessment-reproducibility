# WHAT IT DOES: PHYTMO optical-vs-inertial agreement: production pass (v5). Changes from v4: the optical-to-IMU clock offset is estimated from like-for-like events (optical knee-angle minima vs IMU-derived knee-angle minima), which remo
# FILE: training/run_pass5.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
"""PHYTMO optical-vs-inertial agreement: production pass (v5).

Changes from v4: the optical-to-IMU clock offset is estimated from like-for-like
events (optical knee-angle minima vs IMU-derived knee-angle minima), which removes
the detector phase bias; and repetition-detection agreement is scored as a
one-to-one assignment of an independent inertial detector (shin gyroscope peaks)
to the optical repetition intervals.

usage: python3 run_pass5.py OUTDIR [nslice islice] [kp] [ki]
"""
import os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, '/tmp')
import phy_lib as L

BODY_OF = {'Lshin': 'shin2', 'Lthigh': 'thigh2', 'Rshin': 'shin', 'Rthigh': 'thigh'}
LEG_OF = {'Lshin': 'L', 'Lthigh': 'L', 'Rshin': 'R', 'Rthigh': 'R'}
SHIN_OF = {'L': 'Lshin', 'R': 'Rshin'}


def interp_q(tq, q, t):
    out = np.column_stack([np.interp(t, tq, q[:, k]) for k in range(4)])
    idx = np.clip(np.searchsorted(tq, t), 0, len(tq) - 1)
    flip = np.sign(np.sum(out * q[idx], axis=1)); flip[flip == 0] = 1
    return L.qnorm(out * flip[:, None])


def interp_v(tq, v, t):
    return np.column_stack([np.interp(t, tq, v[:, k]) for k in range(v.shape[1])])


def peaks_t(ang, t, fs=100.0):
    return t[L.rep_peaks(ang, fs)]


def gyro_peaks(gyr, t, fs=100.0, fc=3.0, frac=0.2, dist=0.7):
    """Independent inertial repetition detector: peaks of the shin gyroscope magnitude."""
    from scipy.signal import find_peaks
    k = max(1, int(fs / fc))
    g = np.convolve(np.linalg.norm(gyr, axis=1), np.ones(k) / k, mode='same')
    k2 = max(1, int(fs * 0.4))
    a = g - np.convolve(g, np.ones(k2) / k2, mode='same')
    prom = frac * (np.percentile(a, 90) - np.percentile(a, 10))
    p, _ = find_peaks(a, distance=int(dist * fs), prominence=prom)
    return t[p]


def event_offset(po, pi, tol=0.25, span=(-5, 200), step=0.05):
    D = (po[None, :] - pi[:, None]).ravel()
    D = D[(D > span[0]) & (D < span[1])]
    if len(D) < 3:
        return np.nan, np.nan, 0
    edges = np.arange(span[0], span[1], step)
    cnt, _ = np.histogram(D, bins=edges)
    k = int(np.argmax(cnt))
    c = (edges[k] + edges[k + 1]) / 2
    d = D[np.abs(D - c) < tol]
    if len(d) < 3:
        return np.nan, np.nan, 0
    return float(np.median(d)), float(np.std(d)), int(len(d))


def excursion_ref(q, i0, k):
    ref = L.mean_quat(q[i0:i0 + k])
    return L.qangle(L.qmul(L.qconj(ref)[None, :], q))


def process(row, kp, ki):
    s = row['name']; leg = row['leg']
    o = L.parse_optical(f"/tmp/phy/optical raw/rigid_bodies/lower/{row['subject'][0]}/{s}.csv")
    raw = {sen: L.load_imu(s, sen) for sen in L.SENSORS}
    tmin = min(v[0][-1] for v in raw.values())
    T = raw['Lshin'][0]; T = T[T <= tmin]
    Q = {sen: interp_q(raw[sen][0], L.mahony(raw[sen][1], raw[sen][2], raw[sen][3], raw[sen][0], kp=kp, ki=ki), T)
         for sen in L.SENSORS}
    tb, sb = L.opt_bodies(leg if leg in ('L', 'R') else 'R')
    ang_o = L.knee_angle(o[tb], o[sb])
    po = peaks_t(ang_o, o['t'])
    # IMU-derived knee angle on the same leg, same detector -> like-for-like events
    th_s, sh_s = ('Lthigh', 'Lshin') if (leg != 'R') else ('Rthigh', 'Rshin')
    ang_i = L.knee_angle(Q[th_s], Q[sh_s])
    pi = peaks_t(ang_i, T)
    lag, sd, nm = event_offset(po, pi)
    lag0 = lag
    if not np.isnan(lag):
        best = (-9, lag)
        for dl in np.arange(-0.30, 0.301, 0.01):
            tq = T + lag + dl
            mm = (tq >= o['t'][0] + 0.5) & (tq <= o['t'][-1] - 0.5)
            if mm.sum() < 300:
                continue
            ao = L.knee_angle(interp_q(o['t'], o[tb], tq[mm]), interp_q(o['t'], o[sb], tq[mm]))
            cc = np.corrcoef(ang_i[mm], ao)[0, 1]
            if cc > best[0]:
                best = (cc, lag + dl)
        lag = best[1]
    # independent inertial detector for the agreement test
    pg = gyro_peaks(raw[SHIN_OF.get(leg, 'Lshin')][1], raw[SHIN_OF.get(leg, 'Lshin')][0])
    seg = dict(name=s, subject=row['subject'], exercise=row['exercise'], leg=leg,
               n_opt=len(po), n_imu=len(pi), n_matched=nm, lag=lag, match_sd=sd,
               n_gyro=len(pg), lag_coarse=lag0, refine=lag - lag0,
               dur_opt=float(o['t'][-1] - o['t'][0]), dur_imu=float(T[-1]))
    orows, krows = [], []
    if not np.isnan(lag):
        tq = T + lag
        m = (tq >= o['t'][0] + 0.5) & (tq <= o['t'][-1] - 0.5)
        if m.sum() > 300:
            # --- repetition agreement inside the overlap: one gyro event per optical repetition ---
            lo, hi = tq[m][0], tq[m][-1]
            bounds = np.r_[lo, po[(po > lo) & (po < hi)], hi]
            reps = len(bounds) - 1
            pg_opt = pg + lag
            ge = pg_opt[(pg_opt > lo) & (pg_opt < hi)]
            counts = np.histogram(ge, bins=bounds)[0]
            seg.update(rep_overlap=reps, gyro_in_overlap=len(ge),
                       rep_with_one=int((counts == 1).sum()),
                       rep_with_zero=int((counts == 0).sum()),
                       rep_with_many=int((counts > 1).sum()),
                       gyro_outside=int(len(ge) - counts.sum()))
            for sen in L.SENSORS:
                b = BODY_OF[sen]
                if b not in o:
                    continue
                qo = interp_q(o['t'], o[b], tq[m]); Qi = Q[sen][m]
                spo = L.ang_speed(o[b], o['t'])
                glitch = np.interp(tq[m], o['t'], spo) > 600
                good = ~glitch
                if good.sum() < 300:
                    continue
                qo = qo[good]; Qi = Qi[good]
                sp_raw = np.interp(tq[m], o['t'], spo)[good]
                kq = max(1, int(1.0 / 0.0099))
                cq = np.convolve(sp_raw, np.ones(kq) / kq, mode='valid')
                r0 = int(np.argmin(cq))
                ei = excursion_ref(Qi, r0, kq); eo = excursion_ref(qo, r0, kq)
                d = ei - eo
                a = L.qrot(L.qconj(Qi), np.tile([0.0, 0.0, 1.0], (len(Qi), 1)))
                a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
                gw = L.qrot(qo[r0:r0 + kq], a[r0:r0 + kq]).mean(0)
                gw = gw / np.linalg.norm(gw)
                g_body = L.qrot(L.qconj(qo), np.tile(gw, (len(qo), 1)))
                g_ref = g_body[r0:r0 + kq].mean(0); g_ref /= np.linalg.norm(g_ref)
                a_ref = a[r0:r0 + kq].mean(0); a_ref /= np.linalg.norm(a_ref)
                tilt_o = np.degrees(np.arccos(np.clip(g_body @ g_ref, -1, 1)))
                tilt_i = np.degrees(np.arccos(np.clip(a @ a_ref, -1, 1)))
                dt_ = tilt_i - tilt_o
                sl = slice(r0, min(r0 + kq, len(d)))
                orows.append(dict(name=s, subject=row['subject'], exercise=row['exercise'], leg=leg,
                                  sensor=sen, body=b, same_leg=(LEG_OF[sen] == leg or leg == 'NA'),
                                  n=int(good.sum()),
                                  exc_rmse=float(np.sqrt(np.mean(d**2))),
                                  exc_med=float(np.median(np.abs(d))),
                                  exc_p95=float(np.percentile(np.abs(d), 95)),
                                  tilt_rmse=float(np.sqrt(np.mean(dt_**2))),
                                  tilt_med=float(np.median(np.abs(dt_))),
                                  exc_static=float(np.sqrt(np.mean(d[sl]**2))),
                                  range_imu=float(ei.max() - ei.min()),
                                  range_opt=float(eo.max() - eo.min())))
            for lg in (['L', 'R'] if leg not in ('L', 'R') else [leg]):
                th2, sh2 = ('Lthigh', 'Lshin') if lg == 'L' else ('Rthigh', 'Rshin')
                otb, osb = L.opt_bodies(lg)
                if otb not in o:
                    continue
                ao = L.knee_angle(interp_q(o['t'], o[otb], tq[m]), interp_q(o['t'], o[osb], tq[m]))
                ai = L.knee_angle(Q[th2], Q[sh2])[m]
                off = np.median(ai - ao)
                r = ai - off - ao
                krows.append(dict(name=s, subject=row['subject'], exercise=row['exercise'], leg_side=lg,
                                  n=int(m.sum()), knee_rmse=float(np.sqrt(np.mean(r**2))),
                                  knee_med=float(np.median(np.abs(r))),
                                  knee_p95=float(np.percentile(np.abs(r), 95)),
                                  knee_off=float(off), knee_corr=float(np.corrcoef(ai, ao)[0, 1]),
                                  opt_rom=float(ao.max()-ao.min()), imu_rom=float(ai.max()-ai.min())))
    return seg, orows, krows


def main():
    outdir = sys.argv[1]
    nslice = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    islice = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    kp = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    ki = float(sys.argv[5]) if len(sys.argv) > 5 else 0.05
    os.makedirs(outdir, exist_ok=True)
    seg_f = os.path.join(outdir, 'seg.csv'); ori_f = os.path.join(outdir, 'orient.csv')
    kne_f = os.path.join(outdir, 'knee.csv')
    d = L.series_list().iloc[islice::nslice]
    done = set(pd.read_csv(seg_f)['name']) if os.path.exists(seg_f) else set()
    t0 = time.time()
    for row in d.to_dict('records'):
        if row['name'] in done:
            continue
        if time.time() - t0 > 1400:
            print('budget reached'); break
        try:
            seg, orows, krows = process(row, kp, ki)
        except Exception as ex:
            print('FAIL', row['name'], repr(ex)[:160], flush=True); continue
        pd.DataFrame([seg]).to_csv(seg_f, mode='a', header=not os.path.exists(seg_f), index=False)
        if orows: pd.DataFrame(orows).to_csv(ori_f, mode='a', header=not os.path.exists(ori_f), index=False)
        if krows: pd.DataFrame(krows).to_csv(kne_f, mode='a', header=not os.path.exists(kne_f), index=False)
        th = [r for r in orows if r['sensor'] == 'Lthigh']
        print('%-12s %-3s %-2s lag %7.2f sd %5.3f rep %2d one %2d zero %2d many %2d | thigh exc %5.1f tilt %5.1f | knee %5.1f corr %5.2f' %
              (row['name'], row['exercise'], row['leg'], seg['lag'], seg['match_sd'], seg.get('rep_overlap', -1),
               seg.get('rep_with_one', -1), seg.get('rep_with_zero', -1), seg.get('rep_with_many', -1),
               th[0]['exc_rmse'] if th else np.nan, th[0]['tilt_rmse'] if th else np.nan,
               krows[0]['knee_rmse'] if krows else np.nan, krows[0]['knee_corr'] if krows else np.nan), flush=True)


if __name__ == '__main__':
    main()
