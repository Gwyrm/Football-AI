"""Entraîne les QUATRE cerveaux du match 2v2 à rôles (PPO, stable-baselines3).

  - att_fr (Mbappé)   + att_iq (Haaland)    : attaquants, action 2D ;
  - gk_fr  (Maignan)  + gk_iq  (Nyland)     : gardiens, action 1D.
  (suffixe « iq » hérité d'ep2 = simplement l'adversaire — ici la Norvège.)

Chaque cerveau apprend TOUJOURS côté 0 (repère canonique, son équipe en bas) avec
le CORPS de son joueur (stats EA) ; le miroir interne lui fait piloter son côté
réel. Curriculum pensé pour la stabilité (le multi-cerveau symétrique divergeait
en v1) — ici les rôles sont asymétriques, ce qui aide :

  Phase 1  warmup attaquants : but ouvert puis gardien qui suit (track).
  Phase 2  warmup gardiens    : face à l'attaquant adverse déjà entraîné.
  Phase 3  co-entraînement    : attaquants vs gardiens FIGÉS, puis gardiens vs
                                attaquants FIGÉS, en alternance (pas de cible
                                mouvante simultanée → pas d'arms-race).

    python train.py            # entraînement complet (~quelques min, CPU)
    python train.py --smoke    # version courte, juste pour valider le pipeline
"""
from __future__ import annotations

import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from env import MatchEnv, ATTACKERS, KEEPERS

RUNS = os.path.join(os.path.dirname(__file__), "runs")
MB, AH = ATTACKERS["Mbappé"], ATTACKERS["Haaland"]   # AH = adversaire (Norvège)
MA, HA = KEEPERS["Maignan"], KEEPERS["Nyland"]


def make(learn, att_stats, gk_stats, seed):
    """Env (learner côté 0) + sa ref brute (pour reconfigurer les policies)."""
    env = MatchEnv(learn=learn, learn_side=0, seed=seed,
                   att_stats=att_stats, gk_stats=gk_stats)
    raw = DummyVecEnv([lambda: env])
    return env, VecMonitor(raw)


def ppo(env, seed):
    return PPO("MlpPolicy", env, verbose=0, seed=seed, n_steps=2048, batch_size=256,
               n_epochs=10, gamma=0.995, gae_lambda=0.95, ent_coef=0.005,
               learning_rate=3e-4, clip_range=0.2,
               policy_kwargs=dict(net_arch=[128, 128]), device="cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--open", type=int, default=40_000, help="warmup attaquant but ouvert")
    ap.add_argument("--warmup", type=int, default=80_000, help="warmup vs gardien/attaquant")
    ap.add_argument("--round", type=int, default=50_000)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.open, args.warmup, args.round, args.rounds = 5_000, 8_000, 5_000, 2
    gk_warmup = int(args.warmup * 0.6)  # gardiens VOLONTAIREMENT sous-entraînés (battables → des buts)
    os.makedirs(RUNS, exist_ok=True)

    # côté 0 = l'équipe du learner ; côté 1 = l'adversaire (corps inversés)
    e_afr, ve_afr = make("att", [MB, AH], [MA, HA], 0)
    e_aiq, ve_aiq = make("att", [AH, MB], [HA, MA], 1)
    e_gfr, ve_gfr = make("gk",  [MB, AH], [MA, HA], 2)
    e_giq, ve_giq = make("gk",  [AH, MB], [HA, MA], 3)
    A_fr, A_iq = ppo(ve_afr, 10), ppo(ve_aiq, 11)
    G_fr, G_iq = ppo(ve_gfr, 12), ppo(ve_giq, 13)

    # ---- Phase 1 : warmup attaquants (but ouvert -> gardien qui suit) ----
    print(f"=== phase 1 : warmup attaquants (open {args.open:,} + track {args.warmup:,}) ===")
    for e, m in ((e_afr, A_fr), (e_aiq, A_iq)):
        e.set_policy("att", 1, None)            # attaquant adverse immobile
        e.set_policy("gk", 0, "track"); e.set_policy("gk", 1, None)   # but adverse ouvert
        m.learn(args.open)
        e.set_policy("gk", 1, "track")          # puis gardien adverse qui suit
        m.learn(args.warmup, reset_num_timesteps=False)

    # ---- Phase 2 : warmup gardiens (vs attaquant adverse entraîné) ----
    print(f"=== phase 2 : warmup gardiens ({gk_warmup:,}) ===")
    e_gfr.set_policy("att", 1, A_iq); e_gfr.set_policy("att", 0, A_fr); e_gfr.set_policy("gk", 1, "track")
    G_fr.learn(gk_warmup)
    e_giq.set_policy("att", 1, A_fr); e_giq.set_policy("att", 0, A_iq); e_giq.set_policy("gk", 1, "track")
    G_iq.learn(gk_warmup)

    # ---- Phase 3 : seuls les ATTAQUANTS progressent ; gardiens FIGÉS au niveau warmup ----
    # (défendre étant structurellement plus facile qu'attaquer, entraîner les gardiens
    #  jusqu'au bout les rend imbattables → 0-0. On les laisse battables, exprès.)
    for r in range(args.rounds):
        print(f"=== phase 3 : round {r + 1}/{args.rounds} — attaquants vs gardiens figés ===")
        e_afr.set_policy("gk", 1, G_iq); e_afr.set_policy("att", 1, A_iq); e_afr.set_policy("gk", 0, G_fr)
        A_fr.learn(args.round, reset_num_timesteps=False)
        e_aiq.set_policy("gk", 1, G_fr); e_aiq.set_policy("att", 1, A_fr); e_aiq.set_policy("gk", 0, G_iq)
        A_iq.learn(args.round, reset_num_timesteps=False)

    for m, name in ((A_fr, "ppo_att_fr"), (A_iq, "ppo_att_iq"),
                    (G_fr, "ppo_gk_fr"), (G_iq, "ppo_gk_iq")):
        m.save(os.path.join(RUNS, name))
    print("Saved runs/ppo_att_fr|att_iq|gk_fr|gk_iq.zip")


if __name__ == "__main__":
    main()
