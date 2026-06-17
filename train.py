"""Entraînement PPO du mini-foot 1v1.

Curriculum par défaut pour fiabiliser l'apprentissage :
  1. adversaire `static`   → l'agent apprend d'abord à pousser la balle au but
  2. adversaire `scripted` → il apprend à contourner un défenseur
  3. `self`-play           → il joue contre une copie de lui-même (vrai 1v1 appris)

Lancer :
    python train.py                       # curriculum complet (~400k pas, CPU)
    python train.py --opp static --steps 120000   # une seule phase
"""
from __future__ import annotations

import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from env import Foot1v1Env

RUNS = os.path.join(os.path.dirname(__file__), "runs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400_000)
    ap.add_argument("--opp", default="curriculum",
                    help="curriculum | static | scripted | self")
    ap.add_argument("--out", default=os.path.join(RUNS, "ppo_foot"))
    args = ap.parse_args()
    os.makedirs(RUNS, exist_ok=True)

    # randomize_stats=True : le cerveau apprend à jouer avec n'importe quel "corps"
    # (vitesse/frappe/agilité variables) → équitable pour un duel à stats réelles.
    raw = DummyVecEnv([lambda: Foot1v1Env(opp_mode="static", seed=0, randomize_stats=True)])
    env = VecMonitor(raw)
    set_opp = lambda mode, pol=None: raw.envs[0].set_opponent(mode, pol)

    model = PPO(
        "MlpPolicy", env, verbose=1,
        n_steps=2048, batch_size=256, n_epochs=10,
        gamma=0.995, gae_lambda=0.95, ent_coef=0.005,
        learning_rate=3e-4, clip_range=0.2,
        policy_kwargs=dict(net_arch=[128, 128]), device="cpu",
    )

    if args.opp == "curriculum":
        phases = [("static", 0.25), ("scripted", 0.45), ("self", 0.30)]
    elif args.opp == "attack":            # attaquant only (pas de self-play)
        phases = [("static", 0.30), ("scripted", 0.70)]
    else:
        phases = [(args.opp, 1.0)]

    for mode, frac in phases:
        set_opp(mode, model if mode == "self" else None)
        steps = max(1, int(args.steps * frac))
        print(f"\n=== phase: opp={mode}  steps={steps:,} ===")
        model.learn(total_timesteps=steps, reset_num_timesteps=False,
                    progress_bar=False)
        model.save(args.out)

    print(f"\nSaved {args.out}.zip")


if __name__ == "__main__":
    main()
