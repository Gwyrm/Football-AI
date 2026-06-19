"""Fait jouer les QUATRE cerveaux ensemble et mesure le profil du match.

Sert à (1) vérifier que le match est CONTESTÉ (buts ET arrêts, ni 0-0 ni écrasant)
et (2) écrire le hook de la vidéo à partir de chiffres RÉELS (règle playbook).

    python analyze.py --episodes 300
    python analyze.py --seeds          # liste des seeds par type (pour le montage)
"""
from __future__ import annotations

import argparse
import os

import numpy as np
from stable_baselines3 import PPO

import env as E

RUNS = os.path.join(os.path.dirname(__file__), "runs")
MB, AH = E.ATTACKERS["Mbappé"], E.ATTACKERS["Al Hamadi"]
MA, HA = E.KEEPERS["Maignan"], E.KEEPERS["Hassan"]


def load():
    return (PPO.load(os.path.join(RUNS, f"ppo_{n}"), device="cpu")
            for n in ("att_fr", "att_iq", "gk_fr", "gk_iq"))


def make_env():
    """Match réel : France (côté 0) vs Irak (côté 1), 4 cerveaux branchés."""
    A_fr, A_iq, G_fr, G_iq = load()
    env = E.MatchEnv(learn="att", learn_side=0, seed=7, att_stats=[MB, AH], gk_stats=[MA, HA])
    env.set_policy("att", 1, A_iq)
    env.set_policy("gk", 0, G_fr)
    env.set_policy("gk", 1, G_iq)
    return env, A_fr


def play(env, A_fr, seed):
    """Joue un épisode, renvoie (issue, n_saves_par_gardien, possession, vmax)."""
    obs, _ = env.reset(seed=seed)
    done = False
    poss = [0, 0]
    vmax = [0.0, 0.0]
    saves = [[0, 0], [0, 0]]    # [side][captured?] ; side 0=Maignan, 1=Hassan
    outcome, steps = "timeout", 0
    while not done:
        a, _ = A_fr.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(a)
        st = env.state()
        steps += 1
        d0 = np.linalg.norm(st["ball"] - st["p0"]); d1 = np.linalg.norm(st["ball"] - st["p1"])
        poss[0 if d0 <= d1 else 1] += 1
        vmax[0] = max(vmax[0], float(np.linalg.norm(st["v0"])))
        vmax[1] = max(vmax[1], float(np.linalg.norm(st["v1"])))
        if "save" in info:
            saves[info["save"]][1 if info["captured"] else 0] += 1
        if "goal" in info:
            outcome = "FRA" if info["goal"] == "top" else "IRQ"
        done = term or trunc
    return outcome, saves, poss, vmax, steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--seeds", action="store_true")
    args = ap.parse_args()
    env, A_fr = make_env()

    score = {"FRA": 0, "IRQ": 0, "timeout": 0}
    saves = [[0, 0], [0, 0]]
    poss = [0, 0]
    vmax = [0.0, 0.0]
    by_type = {"FRA": [], "IRQ": [], "save_HA": [], "save_MA": []}

    for s in range(args.episodes):
        outcome, sv, ps, vm, steps = play(env, A_fr, 1000 + s)
        score[outcome] += 1
        for side in (0, 1):
            for c in (0, 1):
                saves[side][c] += sv[side][c]
        poss[0] += ps[0]; poss[1] += ps[1]
        vmax[0] = max(vmax[0], vm[0]); vmax[1] = max(vmax[1], vm[1])
        # collecte de seeds "montables" (épisodes courts et nets)
        if 20 <= steps <= 110:
            if outcome == "FRA" and len(by_type["FRA"]) < 30:
                by_type["FRA"].append(1000 + s)
            elif outcome == "IRQ" and len(by_type["IRQ"]) < 30:
                by_type["IRQ"].append(1000 + s)
            if sv[1][0] + sv[1][1] >= 1 and len(by_type["save_HA"]) < 30:
                by_type["save_HA"].append(1000 + s)   # arrêt de Hassan (héroïque)
            if sv[0][0] + sv[0][1] >= 1 and len(by_type["save_MA"]) < 30:
                by_type["save_MA"].append(1000 + s)

    n = args.episodes
    tp = (poss[0] + poss[1]) or 1
    print(f"\n=== {n} épisodes — France vs Irak ===")
    print(f"BUTS     France {score['FRA']:3d}   |   Irak {score['IRQ']:3d}   |   nuls/timeout {score['timeout']}")
    print(f"  ratio buts        {100*score['FRA']/n:.0f}% FRA / {100*score['IRQ']/n:.0f}% IRQ")
    print(f"ARRÊTS   Maignan {sum(saves[0]):3d} (capt {saves[0][1]}, relâchés {saves[0][0]})")
    print(f"         Hassan  {sum(saves[1]):3d} (capt {saves[1][1]}, relâchés {saves[1][0]})")
    print(f"POSSESSION  France {100*poss[0]/tp:.0f}%  /  Irak {100*poss[1]/tp:.0f}%")
    print(f"VITESSE pointe  Mbappé {vmax[0]*44:.0f} km/h  /  Al Hamadi {vmax[1]*44:.0f} km/h")
    if args.seeds:
        print("\n=== seeds montables ===")
        for k, v in by_type.items():
            print(f"  {k:8s} {v[:14]}")


if __name__ == "__main__":
    main()
