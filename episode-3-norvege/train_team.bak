"""Curriculum pour TeamEnv — 2 cerveaux : FIELD (tous les joueurs de champ) + GK.

Changement clé (Sprint 2) : UN SEUL cerveau partagé "field" pilote les 4 joueurs
de champ des DEUX équipes, entraîné en SELF-PLAY (les coéquipiers ET adversaires
suivent la même policy, vivante) — c'est ce qui permet l'émergence de la passe et
de la coordination (les anciens att/def figés l'empêchaient).

  Phase 1  FIELD : self-play, gardiens scriptés (apprend à attaquer/coordonner).
  Phase 2  GK    : se placer/parer face au FIELD entraîné.
  Phase 3  co-entraînement alterné FIELD (gk figé) / GK (field figé).

    python train_team.py --formation 5v5
    python train_team.py --formation 5v5 --smoke
"""
from __future__ import annotations

import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from team_env import TeamEnv

RUNS = os.path.join(os.path.dirname(__file__), "runs_team")


def make(formation, role, seed=0):
    env = TeamEnv(formation=formation, learn=(role, 0), learn_side=0, seed=seed)
    return env, VecMonitor(DummyVecEnv([lambda: env]))


def ppo(env, seed):
    return PPO("MlpPolicy", env, verbose=0, seed=seed, n_steps=2048, batch_size=256,
               n_epochs=10, gamma=0.995, gae_lambda=0.95, ent_coef=0.01,
               learning_rate=3e-4, clip_range=0.2,
               policy_kwargs=dict(net_arch=[128, 128]), device="cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--formation", default="5v5")
    ap.add_argument("--att", type=int, default=70_000)      # repris pour le budget FIELD (att+deff)
    ap.add_argument("--deff", type=int, default=70_000)
    ap.add_argument("--gk", type=int, default=45_000)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--round", type=int, default=45_000)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.att = args.deff = args.gk = args.round = 4_000
        args.rounds = 1
    os.makedirs(RUNS, exist_ok=True)
    F = args.formation

    e_field, ve_field = make(F, "field", seed=0)
    e_gk, ve_gk = make(F, "gk", seed=2)
    FIELD, GK = ppo(ve_field, 10), ppo(ve_gk, 12)

    # ---- Phase 1 : FIELD en self-play (coéquipiers + adversaires = FIELD vivant) ----
    print(f"=== phase 1 : champ self-play ({args.att + args.deff:,}) ===")
    e_field.set_policy("field", FIELD)        # self-play : les autres joueurs de champ suivent FIELD
    e_field.set_policy("gk", "track")         # gardiens scriptés (suivent le ballon)
    FIELD.learn(args.att + args.deff)

    # ---- Phase 2 : GK face au FIELD entraîné ----
    print(f"=== phase 2 : gardiens ({args.gk:,}) ===")
    e_gk.set_policy("field", FIELD)           # joueurs de champ figés
    e_gk.set_policy("gk", GK)                  # l'autre gardien suit GK (vivant)
    GK.learn(args.gk)

    # ---- Phase 3 : co-entraînement alterné ----
    for r in range(args.rounds):
        print(f"=== phase 3 round {r + 1}/{args.rounds} ===")
        e_field.set_policy("field", FIELD); e_field.set_policy("gk", GK)
        FIELD.learn(args.round, reset_num_timesteps=False)
        e_gk.set_policy("field", FIELD); e_gk.set_policy("gk", GK)
        GK.learn(args.round, reset_num_timesteps=False)

    FIELD.save(os.path.join(RUNS, "ppo_field"))
    GK.save(os.path.join(RUNS, "ppo_gk"))
    print("Saved runs_team/ppo_field|gk.zip")


if __name__ == "__main__":
    main()
