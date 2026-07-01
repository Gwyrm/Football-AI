"""POC imitation — Étape 2 : dataset (obs_57, action_2) pour le behavioral cloning.

On NOURRIT team_env avec les VRAIES positions Metrica et on récupère SON
observation ego-centrée (`_obs_field`) → zéro décalage train↔déploiement, et on
réutilise telle quelle la vision à 57 dims (K_T=4 / K_O=5, les plus proches).

Cible (action) = direction + intensité RELATIVE du déplacement réel (vitesse réelle
normalisée par le sprint), PAS la vitesse absolue : team_env est un jeu arcade
~10x plus rapide que le foot réel en unités normalisées. On imite le STYLE de
déplacement, pas la vitesse physique.

    python build_imitation_dataset.py   ->  imitation_dataset.npz
"""
from __future__ import annotations

import numpy as np
from pathlib import Path

from analyze_tracking import read_metrica_tracking, DATA_DIR
from team_env import TeamEnv
from env import L, W

FPS = 25
DT = 1.0 / FPS
GAME = "Sample_Game_1"
START, NFRAMES = 10_000, 20_000      # ~13 min dans la 1re mi-temps (orientation constante)


def cols_xy(df, team):
    pref = [c[:-2] for c in df.columns if c.startswith(team) and c.endswith("_x")]
    X = np.stack([df[f"{p}_x"].to_numpy(float) for p in pref], 1)
    Y = np.stack([df[f"{p}_y"].to_numpy(float) for p in pref], 1)
    return X, Y


def starters(X, k=11):
    """Les k joueurs les plus présents (titulaires) = colonnes avec le moins de NaN."""
    return np.argsort(np.isfinite(X).sum(0))[-k:]


def assign(mean_pos, anchors):
    """Bijection slot->joueur (greedy : à chaque ancrage, le joueur libre le plus proche)."""
    free, order = list(range(len(anchors))), []
    for a in anchors:
        j = min(free, key=lambda k: (mean_pos[k, 0] - a[0]) ** 2 + (mean_pos[k, 1] - a[1]) ** 2)
        order.append(j); free.remove(j)
    return order


def main():
    g = DATA_DIR / GAME
    dh = read_metrica_tracking(g / f"{GAME}_RawTrackingData_Home_Team.csv", "Home")
    da = read_metrica_tracking(g / f"{GAME}_RawTrackingData_Away_Team.csv", "Away")
    HX, HY = cols_xy(dh, "Home")
    AX, AY = cols_xy(da, "Away")
    BX = dh["ball_x"].to_numpy(float)
    BY = dh["ball_y"].to_numpy(float)

    sl = slice(START, START + NFRAMES)
    HX, HY, AX, AY, BX, BY = HX[sl], HY[sl], AX[sl], AY[sl], BX[sl], BY[sl]

    hs, as_ = starters(HX), starters(AX)
    HX, HY, AX, AY = HX[:, hs], HY[:, hs], AX[:, as_], AY[:, as_]

    # orientation : Home doit attaquer +x. gk = joueur le plus statique en x.
    gk_h = int(np.nanargmin(np.nanstd(HX, 0)))
    if np.nanmean(HX[:, gk_h]) > 0.5:        # Home défend le but x=1 -> on retourne le terrain
        HX, AX, BX = 1 - HX, 1 - AX, 1 - BX
        print("orientation : terrain retourné (Home attaquait -x)")

    # -> repère env (x*L, y*W) ; L=1 donc x inchangé, y comprimé sur [0, 0.62]
    HX, HY, AX, AY, BXe, BYe = HX * L, HY * W, AX * L, AY * W, BX * L, BY * W

    env = TeamEnv(formation="11v11")
    anchors = np.array([b for _, b in env.form], float)
    roles = env.roles

    # assignment slot->joueur, en repère CANONIQUE de chaque équipe (attaque +x)
    home_mean = np.column_stack([np.nanmean(HX, 0), np.nanmean(HY, 0)])
    away_mean = np.column_stack([L - np.nanmean(AX, 0), np.nanmean(AY, 0)])
    ho, ao = assign(home_mean, anchors), assign(away_mean, anchors)
    HX, HY, AX, AY = HX[:, ho], HY[:, ho], AX[:, ao], AY[:, ao]

    # vitesses (différences centrées) en unités env/s ; trous de tracking -> 0
    g_ = lambda a, ax=0: np.nan_to_num(np.gradient(a, axis=ax) / DT)
    VHX, VHY, VAX, VAY = g_(HX), g_(HY), g_(AX), g_(AY)
    VBX, VBY = np.nan_to_num(np.gradient(BXe) / DT), np.nan_to_num(np.gradient(BYe) / DT)

    spd = np.hypot(np.concatenate([VHX[:, 1:], VAX[:, 1:]], 1),
                   np.concatenate([VHY[:, 1:], VAY[:, 1:]], 1))
    vsprint = float(np.nanpercentile(spd, 95))
    print(f"v_sprint (p95) = {vsprint:.4f} unités env/s")

    T = HX.shape[0]
    field = [i for i in range(env.n) if roles[i] != "gk"]
    Xs, Ys = [], []
    for t in range(1, T - 1):
        cols = (HX[t], HY[t], AX[t], AY[t])
        if not np.isfinite(BXe[t]) or not all(np.isfinite(c).all() for c in cols):
            continue
        env.pos = [[np.array([HX[t, i], HY[t, i]]) for i in range(env.n)],
                   [np.array([AX[t, i], AY[t, i]]) for i in range(env.n)]]
        env.vel = [[np.array([VHX[t, i], VHY[t, i]]) for i in range(env.n)],
                   [np.array([VAX[t, i], VAY[t, i]]) for i in range(env.n)]]
        env.ball = np.array([BXe[t], BYe[t]])
        env.vball = np.array([VBX[t], VBY[t]])
        dh_ = float(np.min(np.hypot(HX[t] - BXe[t], HY[t] - BYe[t])))
        da_ = float(np.min(np.hypot(AX[t] - BXe[t], AY[t] - BYe[t])))
        env.last_side = 0 if dh_ <= da_ else 1
        for side in (0, 1):
            for i in field:
                Xs.append(env._obs_field(side, i))
                v = env._canon_v(side, env.vel[side][i])
                Ys.append(np.clip(v / vsprint, -1, 1).astype(np.float32))
        if t % 2000 == 0:
            print(f"  {t}/{T}  ({len(Xs)} samples)")

    X, Y = np.asarray(Xs, np.float32), np.asarray(Ys, np.float32)
    out = str(Path(__file__).parent / "imitation_dataset.npz")
    np.savez_compressed(out, X=X, Y=Y, vsprint=vsprint)
    print(f"[OK] {X.shape[0]} samples -> {out}  (X{X.shape}, Y{Y.shape})")


if __name__ == "__main__":
    main()
