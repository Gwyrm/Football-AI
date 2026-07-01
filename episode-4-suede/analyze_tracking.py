"""Extraction des "signatures de mouvement" d'un vrai match (tracking Metrica).

Mesure COMMENT un footballeur pro se déplace réellement, pour recalibrer nos IA
(ep1/ep2) qui bougent "comme des robots" (virages instantanés, sprint permanent).

Le calcul lui-même (lissage, vitesses, virage par vitesse) vit dans movement.py
et est PARTAGÉ avec measure_ai_movement.py : réel et IA passent par le même
pipeline → comparaison honnête.

Source : Metrica Sports sample-data (3 matchs anonymisés, 25 fps, terrain 105x68).
Format "LaurieOnTracking" : 3 lignes d'en-tête, positions normalisées [0,1].
"""
import csv
import json
from pathlib import Path

import numpy as np

import movement as M

PITCH_X, PITCH_Y = 105.0, 68.0   # m
MAXSPEED = 12.0                  # m/s : au-delà = bruit de tracking
DATA_DIR = Path(__file__).parent / "raw-tracking" / "metrica" / "data"


def read_metrica_tracking(path: Path, teamname: str):
    with open(path) as f:
        reader = csv.reader(f)
        next(reader)                                    # ligne 0 : Home/Away
        jerseys = [x for x in next(reader) if x != ""]  # ligne 1 : numéros
        columns = next(reader)                          # ligne 2 : noms
    for i, jersey in enumerate(jerseys):
        columns[i * 2 + 3] = f"{teamname}_{jersey}_x"
        columns[i * 2 + 4] = f"{teamname}_{jersey}_y"
    columns[-2], columns[-1] = "ball_x", "ball_y"
    import pandas as pd
    return pd.read_csv(path, names=columns, skiprows=3)


def player_columns(df, teamname):
    return [c[:-2] for c in df.columns
            if c.startswith(teamname) and c.endswith("_x")]


def analyse_match(game_dir: Path) -> dict:
    name = game_dir.name
    home = read_metrica_tracking(game_dir / f"{name}_RawTrackingData_Home_Team.csv", "Home")
    away = read_metrica_tracking(game_dir / f"{name}_RawTrackingData_Away_Team.csv", "Away")

    t = home["Time [s]"].to_numpy(dtype=float)
    diffs = np.diff(t)
    dt = float(np.median(diffs[(diffs > 0) & (diffs < 0.1)]))
    fps = 1.0 / dt

    sigs, dist = [], []
    for df, team in ((home, "Home"), (away, "Away")):
        for p in player_columns(df, team):
            x = df[f"{p}_x"].to_numpy(dtype=float) * PITCH_X
            y = df[f"{p}_y"].to_numpy(dtype=float) * PITCH_Y
            if np.isfinite(x).sum() < fps * 60:         # <1 min de présence -> skip
                continue
            s = M.trajectory_signals(x, y, dt, smooth_sec=0.5, maxspeed=MAXSPEED)
            sigs.append(s)
            dist.append(float(np.nansum(s["speed"])) * dt / 1000.0)

    out = M.aggregate(sigs, distances_km=dist)
    out.update({"match": name, "fps": round(fps, 1), "n_players_analysed": len(dist)})
    return out


def main():
    results = []
    for g in ("Sample_Game_1", "Sample_Game_2"):       # CSV (le 3 est en EPTS)
        gdir = DATA_DIR / g
        if not gdir.exists():
            continue
        print(f"\n=== Analyse {g} ===")
        res = analyse_match(gdir)
        results.append(res)
        print(json.dumps(res, indent=2, ensure_ascii=False))

    out = Path(__file__).parent / "real_movement_signature.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\n[OK] Signatures écrites -> {out}")


if __name__ == "__main__":
    main()
