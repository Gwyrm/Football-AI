"""Rejoue un extrait d'un VRAI match 11v11 (tracking Metrica) — pour voir.

Ce ne sont PAS des IA : ce sont les vraies positions GPS de 22 joueurs réels
(match anonymisé Metrica, 25 fps). Sert de RÉFÉRENCE « vrai foot » à côté de
l'IA 2v2. On choisit automatiquement une phase de jeu active (ballon qui bouge).

    python render_real_11v11.py
-> real_11v11.mp4
"""
from __future__ import annotations

import os
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import subprocess
import tempfile

import numpy as np
import pygame

from analyze_tracking import read_metrica_tracking, player_columns, DATA_DIR

W_PX, H_PX, FPS = 1280, 900, 25
MARGIN, TOP = 40, 110
FW = W_PX - 2 * MARGIN
FH = int(FW * 68 / 105)                 # ratio terrain réel 105 x 68
TRAIL = 12

GRASS, GRASS2 = (28, 115, 52), (33, 125, 58)
LINE = (225, 230, 225)
HOME, AWAY, BALL = (60, 115, 230), (220, 60, 65), (245, 245, 245)
HERE = os.path.dirname(__file__)


def to_screen(x, y):
    return (MARGIN + float(x) * FW, TOP + float(y) * FH)


def draw_field(surf):
    for i in range(12):
        c = GRASS if i % 2 == 0 else GRASS2
        pygame.draw.rect(surf, c, (MARGIN + i * FW // 12, TOP, FW // 12 + 1, FH))
    pygame.draw.rect(surf, LINE, (MARGIN, TOP, FW, FH), 3)
    pygame.draw.line(surf, LINE, (MARGIN + FW // 2, TOP), (MARGIN + FW // 2, TOP + FH), 2)
    pygame.draw.circle(surf, LINE, (MARGIN + FW // 2, TOP + FH // 2), 70, 2)


def trail(surf, xs, ys, color, w0):
    pts = [to_screen(x, y) for x, y in zip(xs, ys) if np.isfinite(x) and np.isfinite(y)]
    for i in range(1, len(pts)):
        pygame.draw.line(surf, color, pts[i - 1], pts[i], max(1, int(w0 * i / len(pts))))


def main():
    g = DATA_DIR / "Sample_Game_1"
    home = read_metrica_tracking(g / "Sample_Game_1_RawTrackingData_Home_Team.csv", "Home")
    away = read_metrica_tracking(g / "Sample_Game_1_RawTrackingData_Away_Team.csv", "Away")
    hp, ap = player_columns(home, "Home"), player_columns(away, "Away")

    bx = home["ball_x"].to_numpy(float)
    by = home["ball_y"].to_numpy(float)
    # fenêtre de 250 frames (10 s) la plus "active" (ballon qui bouge, sans NaN)
    win = 250
    speed = np.hypot(np.diff(bx, prepend=bx[0]) * 105, np.diff(by, prepend=by[0]) * 68)
    best, bi = -1, 1000
    for i in range(1000, len(bx) - win, 50):
        seg = speed[i:i + win]
        if not np.isfinite(bx[i:i + win]).all():
            continue
        m = float(np.nanmean(seg))
        if m > best:
            best, bi = m, i
    print(f"extrait : frames {bi}..{bi+win} (vrai 11v11, {win/FPS:.0f}s)")

    pygame.font.init()
    f_title = pygame.font.SysFont("Arial Black,Arial", 46, bold=True)
    f_sub = pygame.font.SysFont("Arial", 26)
    title = f_title.render("LE VRAI FOOT — 22 joueurs, vraies données GPS", True, (255, 255, 255))
    sub = f_sub.render("tracking Metrica · 25 images/s · match réel (anonymisé)", True, (210, 220, 225))

    tmp = tempfile.mkdtemp()
    surf = pygame.Surface((W_PX, H_PX))
    for k in range(win):
        fr = bi + k
        surf.fill((15, 18, 22))
        surf.blit(title, ((W_PX - title.get_width()) // 2, 28))
        surf.blit(sub, ((W_PX - sub.get_width()) // 2, 78))
        draw_field(surf)
        a = max(0, k - TRAIL)
        for df, players, color in ((home, hp, HOME), (away, ap, AWAY)):
            for p in players:
                xs = df[f"{p}_x"].to_numpy(float)[bi + a:fr + 1]
                ys = df[f"{p}_y"].to_numpy(float)[bi + a:fr + 1]
                trail(surf, xs, ys, color, 4)
                x, y = df[f"{p}_x"].to_numpy(float)[fr], df[f"{p}_y"].to_numpy(float)[fr]
                if np.isfinite(x) and np.isfinite(y):
                    sx, sy = to_screen(x, y)
                    pygame.draw.circle(surf, color, (int(sx), int(sy)), 13)
                    pygame.draw.circle(surf, (255, 255, 255), (int(sx), int(sy)), 13, 2)
        trail(surf, bx[bi + a:fr + 1], by[bi + a:fr + 1], (255, 255, 255), 5)
        if np.isfinite(bx[fr]):
            sx, sy = to_screen(bx[fr], by[fr])
            pygame.draw.circle(surf, BALL, (int(sx), int(sy)), 8)
        pygame.image.save(surf, os.path.join(tmp, f"f{k:04d}.png"))

    out = os.path.join(HERE, "real_11v11.mp4")
    subprocess.run(["ffmpeg", "-y", "-framerate", str(FPS), "-i",
                    os.path.join(tmp, "f%04d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "20", out],
                   check=True, capture_output=True)
    print(f"[OK] -> {out}")


if __name__ == "__main__":
    main()
