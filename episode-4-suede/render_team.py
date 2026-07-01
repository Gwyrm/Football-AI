"""Rendu d'un match NvN joué par les 3 cerveaux (ATT/DEF/GK) — pour voir.

    python render_team.py --formation 5v5
-> team_5v5.mp4
"""
from __future__ import annotations

import os
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import argparse
import subprocess
import tempfile

import numpy as np
import pygame
from stable_baselines3 import PPO

from env import L, W, GOAL_H
from team_env import TeamEnv

W_PX, H_PX, FPS = 1280, 900, 30
MARGIN, TOP = 40, 120
FW = W_PX - 2 * MARGIN
FH = int(FW * W / L)
TRAIL = 16
GRASS, GRASS2 = (28, 115, 52), (33, 125, 58)
LINE = (225, 230, 225)
T0, T1, BALL = (60, 115, 230), (220, 60, 65), (245, 245, 245)
HERE = os.path.dirname(__file__)
RUNS = os.path.join(HERE, "runs_team")


def to_screen(p):
    return (MARGIN + float(p[0]) / L * FW, TOP + float(p[1]) / W * FH)


def draw_field(surf):
    for i in range(12):
        pygame.draw.rect(surf, GRASS if i % 2 == 0 else GRASS2,
                         (MARGIN + i * FW // 12, TOP, FW // 12 + 1, FH))
    pygame.draw.rect(surf, LINE, (MARGIN, TOP, FW, FH), 3)
    pygame.draw.line(surf, LINE, (MARGIN + FW // 2, TOP), (MARGIN + FW // 2, TOP + FH), 2)
    pygame.draw.circle(surf, LINE, (MARGIN + FW // 2, TOP + FH // 2), 62, 2)
    gy0 = TOP + (W / 2 - GOAL_H / 2) / W * FH
    gy1 = TOP + (W / 2 + GOAL_H / 2) / W * FH
    for gx in (MARGIN, MARGIN + FW):
        pygame.draw.line(surf, LINE, (gx, gy0), (gx, gy1), 7)


def rollout(env, ATT, seed):
    obs, _ = env.reset(seed=seed)
    frames, goal, done = [], None, False
    while not done:
        a, _ = ATT.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(a)
        frames.append(({s: [env.pos[s][i].copy() for i in range(env.n)] for s in (0, 1)},
                       env.ball.copy()))
        if "goal" in info:
            goal = info["goal"]
        done = term or trunc
    return frames, goal


def trail(surf, frames, s, i, color):
    pts = [to_screen(f[0][s][i]) for f in frames]
    for k in range(1, len(pts)):
        pygame.draw.line(surf, color, pts[k - 1], pts[k], max(1, int(5 * k / len(pts))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--formation", default="5v5")
    args = ap.parse_args()
    FIELD = PPO.load(os.path.join(RUNS, "ppo_field"), device="cpu")
    GK = PPO.load(os.path.join(RUNS, "ppo_gk"), device="cpu")
    env = TeamEnv(formation=args.formation, learn=("field", 0), learn_side=0, seed=7)
    env.set_policy("field", FIELD)
    env.set_policy("gk", GK)

    best = None
    for s in range(60):
        fr, g = rollout(env, FIELD, 3000 + s)
        score = len(fr) + (300 if g is not None else 0)
        if best is None or score > best[0]:
            best = (score, fr, g)
    _, frames, g = best
    n = min(len(frames), 260)
    print(f"{args.formation} — {n} frames, but={g}")

    pygame.font.init()
    f_t = pygame.font.SysFont("Arial Black,Arial", 44, bold=True)
    f_s = pygame.font.SysFont("Arial", 26)
    title = f_t.render(f"{args.formation.upper()} — DES IA QUI JOUENT EN ÉQUIPE", True, (255, 255, 255))
    sub = f_s.render("cerveaux partagés Attaquant / Défenseur / Gardien · inertie calibrée sur le vrai foot",
                     True, (210, 220, 225))

    tmp = tempfile.mkdtemp()
    surf = pygame.Surface((W_PX, H_PX))
    for k in range(n):
        fr, ball = frames[k]
        surf.fill((15, 18, 22))
        surf.blit(title, ((W_PX - title.get_width()) // 2, 26))
        surf.blit(sub, ((W_PX - sub.get_width()) // 2, 78))
        draw_field(surf)
        hist = frames[max(0, k - TRAIL):k + 1]
        for s, color in ((0, T0), (1, T1)):
            for i in range(env.n):
                if env.roles[i] != "gk":
                    trail(surf, hist, s, i, color)
                x, y = to_screen(fr[s][i])
                r = 14 if env.roles[i] != "gk" else 12
                pygame.draw.circle(surf, color, (int(x), int(y)), r)
                ring = (255, 255, 255) if env.roles[i] != "gk" else (240, 205, 70)
                pygame.draw.circle(surf, ring, (int(x), int(y)), r, 3)
        bx, by = to_screen(ball)
        pygame.draw.circle(surf, BALL, (int(bx), int(by)), 8)
        pygame.image.save(surf, os.path.join(tmp, f"f{k:04d}.png"))

    out = os.path.join(HERE, f"team_{args.formation}.mp4")
    subprocess.run(["ffmpeg", "-y", "-framerate", str(FPS), "-i",
                    os.path.join(tmp, "f%04d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "20", out],
                   check=True, capture_output=True)
    print(f"[OK] -> {out}")


if __name__ == "__main__":
    main()
