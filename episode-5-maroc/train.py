"""Entraîne les attaquants par neuroévolution et sauvegarde le champion de
chaque génération (pour l'arc vidéo chaos → maîtrise).

    python train.py                 # défauts (pop 48, 60 gen)
    python train.py --gen 80
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time

import evo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", type=int, default=48)
    ap.add_argument("--gen", type=int, default=60)
    ap.add_argument("--eps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cfg = evo.Cfg(pop=args.pop, n_gen=args.gen, eval_eps=args.eps)
    t0 = time.time()
    champs, hist = evo.evolve(cfg, seed=args.seed)
    with open(os.path.join(args.out, "champions.pkl"), "wb") as f:
        pickle.dump([g.pack() for g in champs], f)
    with open(os.path.join(args.out, "history.json"), "w") as f:
        json.dump(hist, f, indent=2)
    print(f"OK — {len(champs)} champions sauvés en {time.time() - t0:.0f}s "
          f"(best final {hist[-1]['best']:.1f})")


if __name__ == "__main__":
    main()
