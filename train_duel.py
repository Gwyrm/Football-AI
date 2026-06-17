"""Entraîne DEUX IA distinctes pour le duel 1v1 (ex. Mbappé vs Mané).

Chaque cerveau apprend avec le CORPS (stats EA) de son joueur et s'entraîne
CONTRE l'autre cerveau (self-play croisé, alterné) :
  - warmup : chacune apprend à marquer face à un adversaire statique ;
  - rounds : on entraîne A (vs B figée), puis B (vs A figée), en alternance.
Résultat : deux politiques réellement différentes → "deux IA".

    python train_duel.py            # ~90k warmup + 4×50k par cerveau (CPU)

Sortie : runs/ppo_mbappe.zip (côté 0) + runs/ppo_mane.zip (côté 1).
"""
from __future__ import annotations

import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from env import Foot1v1Env, PLAYERS

RUNS = os.path.join(os.path.dirname(__file__), "runs")


def make(stats, seed):
    raw = DummyVecEnv([lambda: Foot1v1Env(opp_mode="static", seed=seed, stats=stats)])
    return raw, VecMonitor(raw)


def ppo(env):
    return PPO("MlpPolicy", env, verbose=0, n_steps=2048, batch_size=256, n_epochs=10,
               gamma=0.995, gae_lambda=0.95, ent_coef=0.005, learning_rate=3e-4,
               clip_range=0.2, policy_kwargs=dict(net_arch=[128, 128]), device="cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=90_000)
    ap.add_argument("--round", type=int, default=50_000)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--a", default="Mbappé")
    ap.add_argument("--b", default="Mané")
    args = ap.parse_args()
    os.makedirs(RUNS, exist_ok=True)

    # A joue le côté 0 avec son corps ; son adversaire (côté 1) a le corps de B.
    rawA, envA = make([PLAYERS[args.a], PLAYERS[args.b]], 0)
    rawB, envB = make([PLAYERS[args.b], PLAYERS[args.a]], 1)
    A, B = ppo(envA), ppo(envB)

    print(f"=== warmup vs statique ({args.warmup:,} pas/cerveau) ===")
    A.learn(args.warmup); B.learn(args.warmup)

    rawA.envs[0].set_opponent("self", B)   # A s'entraîne contre B
    rawB.envs[0].set_opponent("self", A)   # B s'entraîne contre A
    for r in range(args.rounds):
        print(f"=== round {r + 1}/{args.rounds} ({args.round:,} pas/cerveau) ===")
        A.learn(args.round, reset_num_timesteps=False)
        B.learn(args.round, reset_num_timesteps=False)

    A.save(os.path.join(RUNS, "ppo_mbappe"))
    B.save(os.path.join(RUNS, "ppo_mane"))
    print("Saved runs/ppo_mbappe.zip + runs/ppo_mane.zip")


if __name__ == "__main__":
    main()
