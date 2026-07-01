"""E3 — entraînement HYBRIDE : déplacement = BC figé (imitation) + résidu RL, frappe = RL.
Self-play en CINÉMATIQUE, action 4D [résidu_move(2), frappe(2)]. Le BC garantit un
mouvement crédible ; le RL apprend le démarquage (résidu) + passes/tirs (frappe) via
les récompenses (passe, but, possession, −perte de balle).

    python train_hybrid.py            # entraînement complet
    python train_hybrid.py --smoke    # 4k steps de vérif
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from team_env import TeamEnv
from train_imitation import MLP, BCPolicy

HERE = os.path.dirname(__file__)
RUNS = os.path.join(HERE, "runs_team")


def make_env(formation, seed):
    bc = MLP()
    bc.load_state_dict(torch.load(os.path.join(HERE, "bc_policy.pt")))
    vsprint = float(np.load(os.path.join(HERE, "imitation_dataset.npz"))["vsprint"])
    env = TeamEnv(formation=formation, learn=("field", 0), learn_side=0, seed=seed, rl_kick=True)
    env.kinematic = True
    env.kin_vscale = vsprint
    env.move_policy = BCPolicy(bc)          # déplacement de base figé (imitation)
    env.resid_scale = 0.15                   # résidu RL bridé : le BC garde la formation dispersée (anti-bouchon)
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--formation", default="11v11")
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.steps = 4_000
    os.makedirs(RUNS, exist_ok=True)

    env = make_env(args.formation, seed=0)
    venv = VecMonitor(DummyVecEnv([lambda: env]))
    FIELD = PPO("MlpPolicy", venv, verbose=0, seed=10, n_steps=2048, batch_size=256,
                n_epochs=10, gamma=0.995, gae_lambda=0.95, ent_coef=0.01,
                learning_rate=3e-4, clip_range=0.2,
                policy_kwargs=dict(net_arch=[128, 128]), device="cpu")
    env.set_policy("field", FIELD)          # self-play : tous les joueurs de champ suivent FIELD (résidu+frappe)
    env.set_policy("gk", "track")           # gardiens scriptés (suivent le ballon)
    print(f"=== hybride {args.formation} : champ self-play ({args.steps:,} steps) ===")
    FIELD.learn(args.steps)
    FIELD.save(os.path.join(RUNS, "ppo_field_hybrid"))
    print("Saved runs_team/ppo_field_hybrid.zip")


if __name__ == "__main__":
    main()
