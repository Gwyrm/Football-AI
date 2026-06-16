"""Rendu vidéo d'un match 1v1 — terrain vertical 9:16, deux ronds + balle.

Charge une politique PPO entraînée et la fait jouer (contre static/scripted/self),
enregistre N épisodes enchaînés dans runs/match.mp4 avec le score à l'écran.

    python render.py                          # modèle runs/ppo_foot, 4 épisodes
    python render.py --opp self --episodes 6
    python render.py --random                 # agents aléatoires (test de l'env)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import tempfile

import numpy as np
import pygame

import env as E

W_PX, H_PX, FPS = 1080, 1920, 30
GRASS, LINE = (28, 130, 70), (235, 245, 238)
TEAM_A, TEAM_B, BALLC = (245, 140, 0), (40, 120, 240), (250, 250, 250)

# zone de jeu (terrain vertical : longueur L en hauteur, largeur W en horizontal)
MX = 90
FIELD_W = W_PX - 2 * MX
FIELD_H = int(FIELD_W * (E.L / E.W))
Y0 = (H_PX - FIELD_H) // 2
X0 = MX


def to_screen(px, py):
    sx = X0 + (py / E.W) * FIELD_W
    sy = Y0 + (1 - px / E.L) * FIELD_H        # px=L (attaque agent) → en haut
    return int(sx), int(sy)


def draw(surf, st, score, fonts, caption):
    surf.fill((12, 30, 18))
    pygame.draw.rect(surf, GRASS, (X0, Y0, FIELD_W, FIELD_H))
    pygame.draw.rect(surf, LINE, (X0, Y0, FIELD_W, FIELD_H), 4)
    pygame.draw.line(surf, LINE, (X0, Y0 + FIELD_H // 2),
                     (X0 + FIELD_W, Y0 + FIELD_H // 2), 3)
    pygame.draw.circle(surf, LINE, (X0 + FIELD_W // 2, Y0 + FIELD_H // 2), 70, 3)
    # buts (haut = agent attaque, bas = adversaire)
    gw = int(E.GOAL_H / E.W * FIELD_W)
    gx = X0 + FIELD_W // 2 - gw // 2
    pygame.draw.rect(surf, TEAM_A, (gx, Y0 - 10, gw, 14))
    pygame.draw.rect(surf, TEAM_B, (gx, Y0 + FIELD_H - 4, gw, 14))
    # entités
    pr = int(E.PR / E.W * FIELD_W)
    br = int(E.BR / E.W * FIELD_W)
    pygame.draw.circle(surf, TEAM_A, to_screen(*st["p0"]), pr)
    pygame.draw.circle(surf, TEAM_B, to_screen(*st["p1"]), pr)
    pygame.draw.circle(surf, BALLC, to_screen(*st["ball"]), max(br, 9))
    # textes
    s = fonts["score"].render(f"{score[0]}  -  {score[1]}", True, LINE)
    surf.blit(s, (W_PX // 2 - s.get_width() // 2, 70))
    if caption:
        c = fonts["cap"].render(caption, True, LINE)
        surf.blit(c, (W_PX // 2 - c.get_width() // 2, H_PX - 150))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(E.__file__, "..", "runs", "ppo_foot"))
    ap.add_argument("--opp", default="scripted", help="static|scripted|self")
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--caption", default="")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--out", default=os.path.join(E.__file__, "..", "runs", "match.mp4"))
    args = ap.parse_args()

    model = None
    if not args.random:
        from stable_baselines3 import PPO
        model = PPO.load(os.path.abspath(args.model), device="cpu")

    environment = E.Foot1v1Env(opp_mode=args.opp, seed=7)
    if args.opp == "self" and model is not None:
        environment.set_opponent("self", model)

    pygame.init()
    surf = pygame.Surface((W_PX, H_PX))
    fonts = {"score": pygame.font.SysFont("Arial", 96, bold=True),
             "cap": pygame.font.SysFont("Arial", 52, bold=True)}
    score = [0, 0]

    with tempfile.TemporaryDirectory() as tmp:
        n = 0
        for ep in range(args.episodes):
            obs, _ = environment.reset(seed=10 + ep)
            done = False
            while not done:
                if args.random:
                    act = environment.action_space.sample()
                else:
                    act, _ = model.predict(obs, deterministic=True)
                obs, _, term, trunc, _ = environment.step(act)
                draw(surf, environment.state(), score, fonts, args.caption)
                pygame.image.save(surf, os.path.join(tmp, f"{n:05d}.png"))
                n += 1
                if term:
                    # but : qui a marqué ? ballon sorti côté haut (agent) ou bas
                    if environment.ball[0] > E.L - E.BR - 1e-3:
                        score[0] += 1
                    else:
                        score[1] += 1
                done = term or trunc
        out = os.path.abspath(args.out)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS),
                        "-i", os.path.join(tmp, "%05d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", out], check=True)
        print(f"Saved {out}  ({n} frames ≈ {n / FPS:.0f}s)  score {score}")


if __name__ == "__main__":
    main()
