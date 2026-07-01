"""Rendu split-screen ROBOT (ep2) vs HUMAIN (ep3) — premier jet "pour voir".

Même coup d'envoi rejoué des deux côtés (mêmes seeds), empilé en 9:16 :
  - HAUT  : IA d'ep2, inertie OFF  → virages instantanés (zigzag).
  - BAS   : IA d'ep3, inertie ON   → courbes amples (mouvement humain).
La TRAÎNÉE de course de chaque attaquant rend le contraste lisible d'un coup d'œil.

    python split_render.py
-> split_robot_humain.mp4
"""
from __future__ import annotations

import os
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import subprocess
import tempfile

import numpy as np
import pygame
from stable_baselines3 import PPO

import env as E

W_PX, H_PX, FPS = 1080, 1920, 30
FIELD_W, MARGIN = 1000, 40
FIELD_H = int(FIELD_W * E.W / E.L)              # respecte le ratio terrain (1 x 0.62)
ROBOT_TOP, HUMAN_TOP = 230, 1075                # y du coin haut-gauche de chaque terrain
TRAIL = 24

GRASS = (28, 115, 52)
GRASS2 = (33, 125, 58)
LINE = (225, 230, 225)
FRA = (50, 110, 225)        # Mbappé (France)
NOR = (210, 55, 60)         # Haaland (Norvège)
GK_C = (240, 205, 70)
BALL = (245, 245, 245)
HERE = os.path.dirname(__file__)


def load(d):
    return [PPO.load(os.path.join(d, f"ppo_{n}"), device="cpu")
            for n in ("att_fr", "att_iq", "gk_fr", "gk_iq")]


def make(models_dir, inertia):
    A_fr, A_iq, G_fr, G_iq = load(models_dir)
    e = E.MatchEnv("att", 0, seed=0,
                   att_stats=[E.ATTACKERS["Mbappé"], E.ATTACKERS["Haaland"]],
                   gk_stats=[E.KEEPERS["Maignan"], E.KEEPERS["Nyland"]])
    e.inertia = inertia
    e.set_policy("att", 1, A_iq)
    e.set_policy("gk", 0, G_fr)
    e.set_policy("gk", 1, G_iq)
    return e, A_fr


def rollout(e, A_fr, seed, max_frames=300):
    obs, _ = e.reset(seed=seed)
    frames, goal = [], None
    for _ in range(max_frames):
        a, _ = A_fr.predict(obs, deterministic=True)
        obs, _, term, trunc, info = e.step(a)
        frames.append({"p0": e.p[0].copy(), "p1": e.p[1].copy(),
                       "g0": e.gk[0].copy(), "g1": e.gk[1].copy(),
                       "ball": e.ball.copy()})
        if "goal" in info:
            goal = info["goal"]
        if term or trunc:
            break
    return frames, goal


def to_screen(p, oy):
    return (MARGIN + p[0] / E.L * FIELD_W, oy + p[1] / E.W * FIELD_H)


def draw_field(surf, oy):
    rect = pygame.Rect(MARGIN, oy, FIELD_W, FIELD_H)
    for i in range(10):                                   # bandes de tonte
        c = GRASS if i % 2 == 0 else GRASS2
        pygame.draw.rect(surf, c, (MARGIN + i * FIELD_W // 10, oy, FIELD_W // 10 + 1, FIELD_H))
    pygame.draw.rect(surf, LINE, rect, 3)
    pygame.draw.line(surf, LINE, (MARGIN + FIELD_W // 2, oy),
                     (MARGIN + FIELD_W // 2, oy + FIELD_H), 2)
    pygame.draw.circle(surf, LINE, (MARGIN + FIELD_W // 2, oy + FIELD_H // 2), 60, 2)
    # buts (gauche = France/Maignan, droite = Norvège/Nyland)
    gy0 = oy + (E.W / 2 - E.GOAL_H / 2) / E.W * FIELD_H
    gy1 = oy + (E.W / 2 + E.GOAL_H / 2) / E.W * FIELD_H
    for gx in (MARGIN, MARGIN + FIELD_W):
        pygame.draw.line(surf, LINE, (gx, gy0), (gx, gy1), 7)


def draw_trail(surf, frames, key, color, oy):
    pts = [to_screen(f[key], oy) for f in frames]
    if len(pts) < 2:
        return
    n = len(pts)
    for i in range(1, n):
        w = max(1, int(7 * i / n))                        # récent = plus épais
        pygame.draw.line(surf, color, pts[i - 1], pts[i], w)


def token(surf, p, oy, color, r=17, ring=None):
    x, y = to_screen(p, oy)
    pygame.draw.circle(surf, (0, 0, 0, 60), (int(x), int(y + 3)), r)   # ombre
    pygame.draw.circle(surf, color, (int(x), int(y)), r)
    if ring:
        pygame.draw.circle(surf, ring, (int(x), int(y)), r, 3)


def draw_panel(surf, frame, trail, oy, fonts, tag, sub, tagcol):
    draw_field(surf, oy)
    draw_trail(surf, trail, "ball", (255, 255, 255), oy)
    draw_trail(surf, trail, "p0", FRA, oy)
    draw_trail(surf, trail, "p1", NOR, oy)
    token(surf, frame["g0"], oy, FRA, 15, GK_C)
    token(surf, frame["g1"], oy, NOR, 15, GK_C)
    token(surf, frame["p0"], oy, FRA, 18, (255, 255, 255))
    token(surf, frame["p1"], oy, NOR, 18, (255, 255, 255))
    token(surf, frame["ball"], oy, BALL, 9)
    lab = fonts["tag"].render(tag, True, tagcol)
    surf.blit(lab, (MARGIN, oy - 46))
    s = fonts["sub"].render(sub, True, (210, 220, 225))
    surf.blit(s, (MARGIN + lab.get_width() + 16, oy - 38))


def main():
    pygame.font.init()
    fonts = {
        "title": pygame.font.SysFont("Arial Black,Arial", 52, bold=True),
        "tag": pygame.font.SysFont("Arial Black,Arial", 40, bold=True),
        "sub": pygame.font.SysFont("Arial", 27),
        "foot": pygame.font.SysFont("Arial", 28, bold=True),
    }

    print("… chargement modèles + recherche d'une belle séquence")
    rob_e, rob_a = make(os.path.join(HERE, "..", "episode-2-irak", "runs"), False)
    hum_e, hum_a = make(os.path.join(HERE, "runs"), True)

    best = None
    for s in range(50):
        rf, _ = rollout(rob_e, rob_a, 2000 + s)
        hf, hg = rollout(hum_e, hum_a, 2000 + s)
        n = min(len(rf), len(hf))
        score = n + (250 if hg == "top" else 0)           # bonus si la France marque (côté humain)
        if best is None or score > best[0]:
            best = (score, s, rf, hf, hg)
    _, seed, rf, hf, hg = best
    n = min(len(rf), len(hf), 285)
    print(f"seed {2000+seed} — {n} frames ({n/FPS:.1f}s), but France(humain)={hg=='top'}")

    tmp = tempfile.mkdtemp()
    surf = pygame.Surface((W_PX, H_PX))
    title = fonts["title"].render("MÊME IA, AUTRE MOUVEMENT", True, (255, 255, 255))
    foot = fonts["foot"].render("Virage à pleine vitesse — ROBOT 173°/s   HUMAIN 44°/s   VRAI FOOT 34°/s",
                                True, (255, 235, 120))
    for i in range(n):
        surf.fill((15, 18, 22))
        surf.blit(title, ((W_PX - title.get_width()) // 2, 70))
        draw_panel(surf, rf[i], rf[max(0, i - TRAIL):i + 1], ROBOT_TOP, fonts,
                   "ROBOT", "ép.2 — virages instantanés", (255, 120, 120))
        draw_panel(surf, hf[i], hf[max(0, i - TRAIL):i + 1], HUMAN_TOP, fonts,
                   "HUMAIN", "ép.3 — inertie d'un vrai joueur", (120, 230, 150))
        surf.blit(foot, ((W_PX - foot.get_width()) // 2, 1840))
        pygame.image.save(surf, os.path.join(tmp, f"f{i:04d}.png"))

    out = os.path.join(HERE, "split_robot_humain.mp4")
    subprocess.run(["ffmpeg", "-y", "-framerate", str(FPS), "-i",
                    os.path.join(tmp, "f%04d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "20", out],
                   check=True, capture_output=True)
    print(f"[OK] -> {out}")


if __name__ == "__main__":
    main()
