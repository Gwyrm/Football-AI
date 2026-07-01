"""E3 — rendu de la politique HYBRIDE entraînée (déplacement BC + résidu/frappe RL).

    python render_hybrid.py   ->  sim_hybrid.mp4
"""
from __future__ import annotations

import os
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pygame
import torch
from stable_baselines3 import PPO

from team_env import TeamEnv
from train_imitation import MLP, BCPolicy
from render_sim_11v11 import to_screen, draw_field, W_PX, H_PX, FPS, HOME, AWAY, BALL, NF

HERE = Path(__file__).parent


def main():
    bc = MLP()
    bc.load_state_dict(torch.load(HERE / "bc_policy.pt"))
    vsprint = float(np.load(HERE / "imitation_dataset.npz")["vsprint"])
    FIELD = PPO.load(HERE / "runs_team" / "ppo_field_hybrid")

    env = TeamEnv(formation="11v11", learn=("field", 0), rl_kick=True)
    env.kinematic = True
    env.kin_vscale = vsprint
    env.move_policy = BCPolicy(bc)
    env.resid_scale = 0.15                   # test anti-bouchon : brider le résidu RL, le BC (dispersé) domine
    env.set_policy("field", FIELD)          # tous les joueurs de champ = politique hybride apprise
    env.set_policy("gk", "track")
    env.reset(seed=0)

    pygame.font.init()
    f_title = pygame.font.SysFont("Arial Black,Arial", 40, bold=True)
    title = f_title.render("IA — hybride : imitation + apprentissage par renforcement (11v11)", True, (255, 255, 255))
    surf = pygame.Surface((W_PX, H_PX))
    tmp = tempfile.mkdtemp()

    ballmove, prev, goals, spreads = 0.0, env.ball.copy(), 0, []
    for k in range(NF):
        obs = env._obs(env.learn_side, env.learn_idx)
        a, _ = FIELD.predict(obs, deterministic=True)
        _, _, term, trunc, info = env.step(a)
        goals += 1 if "goal" in info else 0
        ballmove += float(np.linalg.norm(env.ball - prev)); prev = env.ball.copy()
        fp = [env.pos[0][i] for i in range(env.n) if env.roles[i] != "gk"]
        spreads.append(float(np.mean([np.linalg.norm(x - y) for x in fp for y in fp])))
        surf.fill((15, 18, 22))
        surf.blit(title, ((W_PX - title.get_width()) // 2, 30))
        draw_field(surf)
        for s, col in ((0, HOME), (1, AWAY)):
            for i in range(env.n):
                sx, sy = to_screen(env.pos[s][i])
                r = 10 if env.roles[i] == "gk" else 13
                pygame.draw.circle(surf, col, (int(sx), int(sy)), r)
                pygame.draw.circle(surf, (255, 255, 255), (int(sx), int(sy)), r, 2)
        sx, sy = to_screen(env.ball)
        pygame.draw.circle(surf, BALL, (int(sx), int(sy)), 8)
        pygame.image.save(surf, os.path.join(tmp, f"f{k:04d}.png"))
        if term or trunc:
            env.reset()

    out = str(HERE / "sim_hybrid.mp4")
    subprocess.run(["ffmpeg", "-y", "-framerate", str(FPS), "-i", os.path.join(tmp, "f%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out],
                   check=True, capture_output=True)
    print(f"dispersion {np.mean(spreads):.3f} (réel ~0.30, bouchon si ~0)  |  ballon parcouru {ballmove:.1f}  |  buts {goals}")
    print(f"[OK] -> {out}")


if __name__ == "__main__":
    main()
