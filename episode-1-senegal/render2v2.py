"""Rendu vidéo d'un match 2v2 — terrain vertical 9:16, 4 ronds + balle.

    python render2v2.py                 # modèle runs/ppo_2v2, self-play, 6 épisodes
    python render2v2.py --random        # agents aléatoires (test de l'env)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import tempfile

import pygame

import env2v2 as E

W_PX, H_PX, FPS = 1080, 1920, 30
GRASS, LINE = (28, 130, 70), (235, 245, 238)
# team0 = oranges, team1 = bleus (2 nuances chacun)
COLORS = [(245, 140, 0), (255, 190, 90), (40, 120, 240), (120, 180, 255)]
BALLC = (250, 250, 250)

MX = 90
FIELD_W = W_PX - 2 * MX
FIELD_H = int(FIELD_W * (E.L / E.W))
Y0 = (H_PX - FIELD_H) // 2
X0 = MX


def to_screen(px, py):
    return int(X0 + (py / E.W) * FIELD_W), int(Y0 + (1 - px / E.L) * FIELD_H)


def draw(surf, st, score, fonts, caption):
    surf.fill((12, 30, 18))
    pygame.draw.rect(surf, GRASS, (X0, Y0, FIELD_W, FIELD_H))
    pygame.draw.rect(surf, LINE, (X0, Y0, FIELD_W, FIELD_H), 4)
    pygame.draw.line(surf, LINE, (X0, Y0 + FIELD_H // 2), (X0 + FIELD_W, Y0 + FIELD_H // 2), 3)
    pygame.draw.circle(surf, LINE, (X0 + FIELD_W // 2, Y0 + FIELD_H // 2), 70, 3)
    gw = int(E.GOAL_H / E.W * FIELD_W)
    gx = X0 + FIELD_W // 2 - gw // 2
    pygame.draw.rect(surf, COLORS[0], (gx, Y0 - 10, gw, 14))       # but team0 (haut)
    pygame.draw.rect(surf, COLORS[2], (gx, Y0 + FIELD_H - 4, gw, 14))  # but team1 (bas)
    pr = int(E.PR / E.W * FIELD_W)
    br = int(E.BR / E.W * FIELD_W)
    for i, p in enumerate(st["P"]):
        pygame.draw.circle(surf, COLORS[i], to_screen(*p), pr)
    pygame.draw.circle(surf, BALLC, to_screen(*st["ball"]), max(br, 9))
    s = fonts["score"].render(f"{score[0]}  -  {score[1]}", True, LINE)
    surf.blit(s, (W_PX // 2 - s.get_width() // 2, 70))
    if caption:
        c = fonts["cap"].render(caption, True, LINE)
        surf.blit(c, (W_PX // 2 - c.get_width() // 2, H_PX - 150))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(os.path.dirname(__file__), "runs", "ppo_2v2"))
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--caption", default="2v2 self-play")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "runs", "match2v2.mp4"))
    args = ap.parse_args()

    model = None
    if not args.random:
        from stable_baselines3 import PPO
        model = PPO.load(os.path.abspath(args.model), device="cpu")

    env = E.Foot2v2Env(mode="self" if model else "static", policy=model, seed=7)

    pygame.init()
    surf = pygame.Surface((W_PX, H_PX))
    fonts = {"score": pygame.font.SysFont("Arial", 96, bold=True),
             "cap": pygame.font.SysFont("Arial", 50, bold=True)}
    score = [0, 0]

    with tempfile.TemporaryDirectory() as tmp:
        n = 0
        for ep in range(args.episodes):
            obs, _ = env.reset(seed=10 + ep)
            done = False
            while not done:
                act = env.action_space.sample() if args.random else model.predict(obs, deterministic=True)[0]
                obs, _, term, trunc, _ = env.step(act)
                draw(surf, env.state(), score, fonts, args.caption)
                pygame.image.save(surf, os.path.join(tmp, f"{n:05d}.png"))
                n += 1
                if term:
                    score[0 if env.ball[0] > E.L - E.BR - 1e-3 else 1] += 1
                done = term or trunc
        out = os.path.abspath(args.out)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS),
                        "-i", os.path.join(tmp, "%05d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", out], check=True)
        print(f"Saved {out}  ({n} frames ≈ {n / FPS:.0f}s)  score {score}")


if __name__ == "__main__":
    main()
