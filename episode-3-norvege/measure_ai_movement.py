"""Mesure les signatures de mouvement des IA EN JEU, et les compare au vrai foot.

Preuve "avant/après" de l'épisode :
  - ROBOT  = IA d'ep2 (entraînées SANS inertie) jouées inertie OFF ;
  - HUMAIN = IA d'ep3 (entraînées AVEC inertie) jouées inertie ON ;
  - RÉEL   = signatures Metrica (real_movement_signature.json).

On enregistre la POSITION des deux attaquants à chaque frame d'un vrai match
France-Norvège, puis on passe ces trajectoires par le MÊME pipeline que le réel
(movement.py) → comparaison strictement cohérente, surtout le virage-par-vitesse
(la signature d'inertie).

    python measure_ai_movement.py                 # robot / humain / réel
    python measure_ai_movement.py --episodes 200
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from stable_baselines3 import PPO

import env as E
import movement as M

MS_PER_ENV = 44.0 / 3.6        # 1.0 vitesse env ≈ 44 km/h (cf. analyze.py) → m/s
DT = E.DT

HERE = os.path.dirname(__file__)
EP2_RUNS = os.path.join(HERE, "..", "episode-2-irak", "runs")
EP3_RUNS = os.path.join(HERE, "runs")


def load(models_dir):
    return [PPO.load(os.path.join(models_dir, f"ppo_{n}"), device="cpu")
            for n in ("att_fr", "att_iq", "gk_fr", "gk_iq")]


def run(models_dir, inertia, episodes):
    A_fr, A_iq, G_fr, G_iq = load(models_dir)
    env = E.MatchEnv(learn="att", learn_side=0, seed=7,
                     att_stats=[E.ATTACKERS["Mbappé"], E.ATTACKERS["Haaland"]],
                     gk_stats=[E.KEEPERS["Maignan"], E.KEEPERS["Nyland"]])
    env.inertia = inertia
    env.set_policy("att", 1, A_iq)
    env.set_policy("gk", 0, G_fr)
    env.set_policy("gk", 1, G_iq)

    sigs = []
    for s in range(episodes):
        obs, _ = env.reset(seed=1000 + s)
        traj = {0: [], 1: []}
        done = False
        while not done:
            a, _ = A_fr.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = env.step(a)
            st = env.state()
            traj[0].append(st["p0"].copy())
            traj[1].append(st["p1"].copy())
            done = term or trunc
        for side in (0, 1):                    # les deux attaquants
            P = np.asarray(traj[side], float)
            if len(P) < 5:
                continue
            # positions env -> "mètres" cohérents avec l'échelle de vitesse (×MS_PER_ENV)
            sigs.append(M.trajectory_signals(P[:, 0] * MS_PER_ENV,
                                             P[:, 1] * MS_PER_ENV, DT, smooth_sec=0.5))
    return M.aggregate(sigs)


def real_ref():
    data = json.load(open(os.path.join(HERE, "real_movement_signature.json")))
    avg = lambda f: round(float(np.mean([f(d) for d in data])), 2)
    pace = {k: round(float(np.mean([d["pace_share_pct"][k] for d in data])), 1)
            for k in M.PACE_LABELS}
    turn = {lab: round(float(np.mean([d["turn_rate_p95_deg_per_s"][lab] for d in data])), 1)
            for *_, lab in M.TURN_BINS}
    return {
        "top_speed_p999_ms": avg(lambda d: d["top_speed_p999_ms"]),
        "pace_share_pct": pace,
        "accel_p95_ms2": avg(lambda d: d["accel_p95_ms2"]),
        "accel_p999_ms2": avg(lambda d: d["accel_p999_ms2"]),
        "turn_rate_p95_deg_per_s": turn,
    }


def col(v):
    return "   —  " if v is None else f"{v:>6}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=150)
    args = ap.parse_args()

    print(f"… simulation ROBOT  (ep2, inertie OFF) — {args.episodes} matchs")
    robot = run(EP2_RUNS, inertia=False, episodes=args.episodes)
    print(f"… simulation HUMAIN (ep3, inertie ON)  — {args.episodes} matchs")
    human = run(EP3_RUNS, inertia=True, episodes=args.episodes)
    real = real_ref()

    json.dump({"robot_ep2": robot, "humain_ep3": human, "reel_metrica": real},
              open(os.path.join(HERE, "ai_movement_signature.json"), "w"),
              indent=2, ensure_ascii=False)

    print("\n===== SIGNATURE DE MOUVEMENT — robot / humain / réel (même pipeline) =====")
    print(f"{'':26}{'ROBOT':>7}{'HUMAIN':>7}{'RÉEL':>7}")
    print("VIRAGE p95 (deg/s) par vitesse — la signature d'inertie :")
    for *_, lab in M.TURN_BINS:
        print(f"  {lab:<22}{col(robot['turn_rate_p95_deg_per_s'][lab])}"
              f"{col(human['turn_rate_p95_deg_per_s'][lab])}{col(real['turn_rate_p95_deg_per_s'][lab])}")
    print("Répartition d'allure (%) :")
    for lab in M.PACE_LABELS:
        print(f"  {lab:<22}{robot['pace_share_pct'][lab]:>7}"
              f"{human['pace_share_pct'][lab]:>7}{real['pace_share_pct'][lab]:>7}")
    print(f"  {'accel p95 (m/s²)':<22}{robot['accel_p95_ms2']:>7}"
          f"{human['accel_p95_ms2']:>7}{real['accel_p95_ms2']:>7}")
    print(f"  {'accel p99.9 (m/s²)':<22}{robot['accel_p999_ms2']:>7}"
          f"{human['accel_p999_ms2']:>7}{real['accel_p999_ms2']:>7}")
    print(f"  {'vitesse pointe (m/s)':<22}{robot['top_speed_p999_ms']:>7}"
          f"{human['top_speed_p999_ms']:>7}{real['top_speed_p999_ms']:>7}")
    print("\n[OK] -> ai_movement_signature.json")


if __name__ == "__main__":
    main()
