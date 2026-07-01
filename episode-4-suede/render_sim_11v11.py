"""POC imitation — Étape 4 : boucle fermée. Le BC pilote les 22 joueurs en 11v11,
team_env gère le ballon et les règles. Sort une vidéo + des métriques (le moment
de vérité : est-ce que le mouvement appris TIENT en boucle fermée ?).

    python render_sim_11v11.py   ->  sim_11v11.mp4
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

from team_env import TeamEnv, MAX_STEPS
from env import L, W, GOAL_H
from train_imitation import MLP, BCPolicy

HERE = Path(__file__).parent
W_PX, H_PX, FPS = 1280, 900, 30
MARGIN, TOP = 40, 110
FW = W_PX - 2 * MARGIN
FH = int(FW * W / L)
HOME, AWAY, BALL = (60, 115, 230), (220, 60, 65), (245, 245, 245)
GRASS, GRASS2, LINE = (28, 115, 52), (33, 125, 58), (225, 230, 225)
NF = 750                                    # 25 s à 30 fps


def to_screen(p):
    return (MARGIN + float(p[0]) / L * FW, TOP + float(p[1]) / W * FH)


def draw_field(surf):
    for i in range(12):
        pygame.draw.rect(surf, GRASS if i % 2 == 0 else GRASS2,
                         (MARGIN + i * FW // 12, TOP, FW // 12 + 1, FH))
    pygame.draw.rect(surf, LINE, (MARGIN, TOP, FW, FH), 3)
    pygame.draw.line(surf, LINE, (MARGIN + FW // 2, TOP), (MARGIN + FW // 2, TOP + FH), 2)
    pygame.draw.circle(surf, LINE, (MARGIN + FW // 2, TOP + FH // 2), 70, 2)
    gy0, gy1 = to_screen((0, W / 2 - GOAL_H / 2))[1], to_screen((0, W / 2 + GOAL_H / 2))[1]
    for gx in (MARGIN, MARGIN + FW):
        pygame.draw.line(surf, (255, 230, 120), (gx, gy0), (gx, gy1), 5)


def main():
    model = MLP()
    model.load_state_dict(torch.load(HERE / "bc_policy.pt"))
    pol = BCPolicy(model)
    env = TeamEnv(formation="11v11")
    env.set_policy("field", pol)
    env.set_policy("gk", "script")
    vsprint = float(np.load(HERE / "imitation_dataset.npz")["vsprint"])
    env.kinematic = True            # imitation : on applique la VITESSE prédite (cinématique), pas une accélération
    env.kin_vscale = vsprint        # sortie BC ∈[-1,1] × vsprint (échelle réelle)
    env.kin_smooth = 0.6            # lissage temporel (anti-saccade) — trajectoires plus humaines
    env.reset(seed=0)

    pygame.font.init()
    f_title = pygame.font.SysFont("Arial Black,Arial", 40, bold=True)
    title = f_title.render("IA — mouvement appris par imitation (11v11)", True, (255, 255, 255))
    surf = pygame.Surface((W_PX, H_PX))
    tmp = tempfile.mkdtemp()

    spreads, ballmove, prev_ball, goals = [], 0.0, env.ball.copy(), 0
    for k in range(NF):
        obs = env._obs(env.learn_side, env.learn_idx)
        a, _ = pol.predict(obs)
        _, _, term, trunc, info = env.step(a)
        goals += 1 if "goal" in info else 0
        ballmove += float(np.linalg.norm(env.ball - prev_ball)); prev_ball = env.ball.copy()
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

    out = str(HERE / "sim_11v11.mp4")
    subprocess.run(["ffmpeg", "-y", "-framerate", str(FPS), "-i", os.path.join(tmp, "f%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out],
                   check=True, capture_output=True)
    print(f"dispersion champ moy {np.mean(spreads):.3f} (bouchon si ~0 ; réel ~0.30)")
    print(f"ballon parcouru {ballmove:.1f}  |  buts {goals}")
    print(f"[OK] -> {out}")


if __name__ == "__main__":
    main()
