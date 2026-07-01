"""Calcul PARTAGÉ des signatures de mouvement (vrai foot ET IA).

Le but est une comparaison strictement honnête : robot, humain et réel passent
par EXACTEMENT le même pipeline — dérivée de la position, même lissage
(Savitzky-Golay sur ~0.5 s), mêmes bins. Toute différence observée vient alors
du mouvement, pas de la méthode de mesure.
"""
import numpy as np
from scipy.signal import savgol_filter

PACE_BINS = [0.0, 2.0, 4.0, 5.5, 7.0, np.inf]
PACE_LABELS = ["marche", "jogging", "course", "course_rapide", "sprint"]
TURN_BINS = [(0, 2, "v0_2"), (2, 4, "v2_4"), (4, 6, "v4_6"), (6, np.inf, "v6plus")]


def _savgol_nan(a, win, poly=2):
    """Savitzky-Golay robuste aux NaN (interpole les trous courts, les restaure)."""
    a = a.copy()
    good = np.isfinite(a)
    if good.sum() < win:
        return a
    idx = np.arange(len(a))
    sm = savgol_filter(np.interp(idx, idx[good], a[good]), win, poly)
    sm[~good] = np.nan
    return sm


def smoothed_velocity(x, y, dt, smooth_sec=0.5, maxspeed=None):
    """Positions (x, y) -> vitesses (vx, vy) lissées, dans la même unité que x/dt."""
    vx = np.gradient(x) / dt
    vy = np.gradient(y) / dt
    if maxspeed is not None:                       # bruit de tracking -> écarté
        bad = ~np.isfinite(vx) | ~np.isfinite(vy) | (np.hypot(vx, vy) > maxspeed)
        vx[bad] = np.nan
        vy[bad] = np.nan
    win = max(5, int(round(smooth_sec / dt)))
    win += (win + 1) % 2                            # impair (exigé par savgol)
    if np.isfinite(vx).sum() > win:
        vx, vy = _savgol_nan(vx, win), _savgol_nan(vy, win)
    return vx, vy


def trajectory_signals(x, y, dt, smooth_sec=0.5, maxspeed=None):
    """Une trajectoire -> tableaux (speed, accel, turn, turn_speed) tous finis."""
    vx, vy = smoothed_velocity(np.asarray(x, float), np.asarray(y, float),
                               dt, smooth_sec, maxspeed)
    sp = np.hypot(vx, vy)
    acc = np.abs(np.gradient(sp)) / dt
    head = np.unwrap(np.arctan2(vy, vx))
    turn = np.abs(np.diff(head)) / dt * 180.0 / np.pi       # deg/s (longueur T-1)
    tr_ok = np.isfinite(turn) & np.isfinite(sp[1:])
    return {
        "speed": sp[np.isfinite(sp)],
        "accel": acc[np.isfinite(acc)],
        "turn": turn[tr_ok],
        "turn_speed": sp[1:][tr_ok],
    }


def aggregate(signals_list, distances_km=None):
    """Liste de trajectory_signals -> indicateurs agrégés (schéma commun)."""
    speed = np.concatenate([s["speed"] for s in signals_list])
    accel = np.concatenate([s["accel"] for s in signals_list])
    turn = np.concatenate([s["turn"] for s in signals_list])
    tspeed = np.concatenate([s["turn_speed"] for s in signals_list])

    counts, _ = np.histogram(speed, bins=PACE_BINS)
    pace = {lab: round(100 * c / counts.sum(), 1)
            for lab, c in zip(PACE_LABELS, counts)}
    turn_p95 = {}
    for lo, hi, lab in TURN_BINS:
        m = (tspeed >= lo) & (tspeed < hi)
        turn_p95[lab] = round(float(np.percentile(turn[m], 95)), 1) if m.any() else None

    out = {
        "top_speed_p999_ms": round(float(np.percentile(speed, 99.9)), 2),
        "pace_share_pct": pace,
        "accel_p95_ms2": round(float(np.percentile(accel, 95)), 2),
        "accel_p999_ms2": round(float(np.percentile(accel, 99.9)), 2),
        "turn_rate_p95_deg_per_s": turn_p95,
    }
    if distances_km:
        out["distance_km"] = {
            "mean_per_player": round(float(np.mean(distances_km)), 2),
            "max_per_player": round(float(np.max(distances_km)), 2),
        }
    return out
