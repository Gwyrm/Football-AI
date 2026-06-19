"""Entraînement PPO du 2v2 (politique partagée, self-play).

Curriculum :
  1. `static` → le joueur apprend d'abord à amener la balle au but (partenaires
     et adversaires immobiles) ;
  2. `self`   → les 4 ronds sont pilotés par la politique en cours (vrai 2v2).

    python train2v2.py                 # ~600k pas, CPU
"""
from __future__ import annotations

import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from env2v2 import Foot2v2Env

RUNS = os.path.join(os.path.dirname(__file__), "runs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600_000)
    ap.add_argument("--mode", default="curriculum", help="curriculum | static | self")
    ap.add_argument("--out", default=os.path.join(RUNS, "ppo_2v2"))
    args = ap.parse_args()
    os.makedirs(RUNS, exist_ok=True)

    raw = DummyVecEnv([lambda: Foot2v2Env(mode="static", seed=0)])
    env = VecMonitor(raw)
    set_mode = lambda m, pol=None: raw.envs[0].set_policy(m, pol)

    model = PPO(
        "MlpPolicy", env, verbose=1,
        n_steps=2048, batch_size=256, n_epochs=10,
        gamma=0.995, gae_lambda=0.95, ent_coef=0.005,
        learning_rate=3e-4, clip_range=0.2,
        policy_kwargs=dict(net_arch=[128, 128]), device="cpu",
    )

    if args.mode == "curriculum":
        phases = [("static", 0.30), ("self", 0.70)]
    else:
        phases = [(args.mode, 1.0)]

    for mode, frac in phases:
        set_mode(mode, model if mode == "self" else None)
        steps = max(1, int(args.steps * frac))
        print(f"\n=== phase: mode={mode}  steps={steps:,} ===")
        model.learn(total_timesteps=steps, reset_num_timesteps=False, progress_bar=False)
        model.save(args.out)

    print(f"\nSaved {args.out}.zip")


if __name__ == "__main__":
    main()
