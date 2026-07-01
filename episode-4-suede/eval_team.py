"""Évalue un match NvN joué par les 3 cerveaux (ATT/DEF/GK) des deux côtés.

Critères de santé : des buts (pas 0-0), pas une équipe qui écrase, et surtout
PAS DE BOUCHON (dispersion des joueurs de champ > 0).

    python eval_team.py --formation 3v3 --episodes 200
"""
from __future__ import annotations

import argparse
import os

import numpy as np
from stable_baselines3 import PPO

from team_env import TeamEnv

RUNS = os.path.join(os.path.dirname(__file__), "runs_team")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--formation", default="3v3")
    ap.add_argument("--episodes", type=int, default=200)
    args = ap.parse_args()

    FIELD = PPO.load(os.path.join(RUNS, "ppo_field"), device="cpu")
    GK = PPO.load(os.path.join(RUNS, "ppo_gk"), device="cpu")
    env = TeamEnv(formation=args.formation, learn=("field", 0), learn_side=0, seed=7)
    env.set_policy("field", FIELD)
    env.set_policy("gk", GK)

    goals, timeouts, poss, spreads = [0, 0], 0, [0, 0], []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=1000 + ep)
        done = scored = False
        while not done:
            a, _ = FIELD.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(a)
            d = [min(np.linalg.norm(env.ball - env.pos[s][k])
                     for k in range(env.n) if env.roles[k] != "gk") for s in (0, 1)]
            poss[0 if d[0] <= d[1] else 1] += 1
            fp = [env.pos[0][k] for k in range(env.n) if env.roles[k] != "gk"]
            spreads.append(float(np.mean([np.linalg.norm(x - y) for x in fp for y in fp])))
            if "goal" in info:
                goals[info["goal"]] += 1
                scored = True
            done = term or trunc
        timeouts += 0 if scored else 1

    n = args.episodes
    tp = sum(poss) or 1
    print(f"=== {n} matchs {args.formation} (3 cerveaux des 2 côtés) ===")
    print(f"BUTS  équipe0 {goals[0]:3d}  |  équipe1 {goals[1]:3d}  |  timeouts {timeouts}")
    print(f"      ({100*(n-timeouts)/n:.0f}% des matchs avec but)")
    print(f"DISPERSION champ moy {np.mean(spreads):.3f}  (bouchon si ~0, sain si > ~0.1)")
    print(f"POSSESSION  {100*poss[0]/tp:.0f}% / {100*poss[1]/tp:.0f}%")


if __name__ == "__main__":
    main()
