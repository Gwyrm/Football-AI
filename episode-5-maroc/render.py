"""Rendu pygame du 2v2 France-Maroc (terrain vertical 9:16). Réutilisé par la
capture de matchs et par le montage. `draw(surf, st, ...)` dessine une frame."""
from __future__ import annotations

import math

import pygame

import env as E

W_PX, H_PX, FPS = 1080, 1920, 30
LINE = (235, 245, 238)
BALLC = (250, 250, 250)
FRANCE = [(0, 35, 149), (255, 255, 255), (206, 17, 38)]
MAROC = [(193, 39, 45)]                 # rouge plein + étoile verte
MAROC_STAR = (0, 122, 61)
FRANCE_C, MAROC_C = (95, 145, 255), (60, 200, 120)
GK_RING = (250, 220, 90)
CARRY = (255, 235, 90)                   # halo du porteur

MX = 90
FIELD_W = W_PX - 2 * MX
FIELD_H = int(FIELD_W * (E.L / E.W))
Y0 = (H_PX - FIELD_H) // 2
X0 = MX


def _star(cx, cy, ro, ri, n=5, rot=-math.pi / 2):
    pts = []
    for i in range(2 * n):
        ang = rot + i * math.pi / n
        rr = ro if i % 2 == 0 else ri
        pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    return pts


def flag_circle(surf, center, r, stripes, star=None):
    d = 2 * r
    tmp = pygame.Surface((d, d), pygame.SRCALPHA)
    w = d / len(stripes)
    for i, c in enumerate(stripes):
        pygame.draw.rect(tmp, c, (int(i * w), 0, int(w) + 1, d))
    mask = pygame.Surface((d, d), pygame.SRCALPHA)
    pygame.draw.circle(mask, (255, 255, 255, 255), (r, r), r)
    tmp.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
    if star is not None:
        pygame.draw.polygon(tmp, star, _star(r, r, r * 0.5, r * 0.2))
    surf.blit(tmp, (center[0] - r, center[1] - r))
    pygame.draw.circle(surf, (255, 255, 255), center, r, 2)


def to_screen(px, py):
    sx = X0 + (py / E.W) * FIELD_W
    sy = Y0 + (1 - px / E.L) * FIELD_H        # px=L (but attaqué par FR) = en haut
    return int(sx), int(sy)


def _field(surf):
    surf.fill((8, 22, 14))
    nb = 10
    bh = FIELD_H / nb
    for i in range(nb):
        c = (34, 146, 80) if i % 2 == 0 else (26, 120, 64)
        pygame.draw.rect(surf, c, (X0, int(Y0 + i * bh), FIELD_W, int(bh) + 1))
    for col, oy in ((MAROC_C, Y0), (FRANCE_C, Y0 + FIELD_H // 2)):
        t = pygame.Surface((FIELD_W, FIELD_H // 2), pygame.SRCALPHA)
        t.fill((*col, 30))
        surf.blit(t, (X0, oy))
    pygame.draw.rect(surf, LINE, (X0, Y0, FIELD_W, FIELD_H), 4)
    pygame.draw.line(surf, LINE, (X0, Y0 + FIELD_H // 2),
                     (X0 + FIELD_W, Y0 + FIELD_H // 2), 3)
    pygame.draw.circle(surf, LINE, (X0 + FIELD_W // 2, Y0 + FIELD_H // 2), 70, 3)
    pygame.draw.circle(surf, LINE, (X0 + FIELD_W // 2, Y0 + FIELD_H // 2), 8)
    bw, bz = int(FIELD_W * 0.52), int(FIELD_H * 0.11)
    pygame.draw.rect(surf, LINE, (X0 + FIELD_W // 2 - bw // 2, Y0, bw, bz), 3)
    pygame.draw.rect(surf, LINE, (X0 + FIELD_W // 2 - bw // 2, Y0 + FIELD_H - bz, bw, bz), 3)
    gw = int(E.GOAL_H / E.W * FIELD_W)
    gx = X0 + FIELD_W // 2 - gw // 2
    pygame.draw.rect(surf, MAROC_C, (gx, Y0 - 10, gw, 14))       # but attaqué par FR
    pygame.draw.rect(surf, FRANCE_C, (gx, Y0 + FIELD_H - 4, gw, 14))


def draw(surf, st, fonts=None, caption="", score=None, names=("FRANCE", "MAROC")):
    _field(surf)
    pr = int(E.PR / E.W * FIELD_W)
    gr = int(pr * 0.85)
    br = max(int(E.BR / E.W * FIELD_W), 9)
    # gardiens (anneau jaune)
    for gk, stripes, star in ((st["gk0"], FRANCE, None), (st["gk1"], MAROC, MAROC_STAR)):
        c = to_screen(*gk)
        flag_circle(surf, c, gr, stripes, star)
        pygame.draw.circle(surf, GK_RING, c, gr + 3, 3)
    # halo du porteur
    if st.get("carrier", -1) >= 0:
        pc = to_screen(*(st["p0"] if st["carrier"] == 0 else st["p1"]))
        pygame.draw.circle(surf, CARRY, pc, pr + 8, 4)
    flag_circle(surf, to_screen(*st["p0"]), pr, FRANCE)
    flag_circle(surf, to_screen(*st["p1"]), pr, MAROC, MAROC_STAR)
    pygame.draw.circle(surf, BALLC, to_screen(*st["ball"]), br)
    pygame.draw.circle(surf, (30, 30, 30), to_screen(*st["ball"]), br, 2)
    if fonts is None:
        return
    if score is not None:
        s = fonts["score"].render(f"{score[0]}  -  {score[1]}", True, LINE)
        surf.blit(s, (W_PX // 2 - s.get_width() // 2, 95))
    surf.blit(fonts["name"].render(names[0], True, FRANCE_C), (X0, 50))
    n1 = fonts["name"].render(names[1], True, MAROC_C)
    surf.blit(n1, (X0 + FIELD_W - n1.get_width(), 50))
    if caption:
        s = fonts["cap"].render(caption, True, LINE)
        surf.blit(s, (W_PX // 2 - s.get_width() // 2, H_PX - 150))


def make_fonts():
    pygame.font.init()
    return {"score": pygame.font.SysFont("Arial", 96, bold=True),
            "cap": pygame.font.SysFont("Arial", 52, bold=True),
            "name": pygame.font.SysFont("Arial", 48, bold=True),
            "big": pygame.font.SysFont("Arial", 150, bold=True),
            "huge": pygame.font.SysFont("Arial", 140, bold=True)}
