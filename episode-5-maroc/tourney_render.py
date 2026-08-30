"""Rendu d'un match dans un rectangle quelconque (une case de la grille 2×2, ou
plein écran pour la finale). Équipes = pastille couleur nation + code 3 lettres.
"""
from __future__ import annotations

import pygame

import env as E

LINE = (235, 245, 238)
BALLC = (250, 250, 250)
GK_RING = (250, 220, 90)
CARRY = (255, 235, 90)

# équipe -> (code, couleur pastille)
META = {
    "France": ("FRA", (40, 90, 230)), "Morocco": ("MAR", (200, 30, 45)),
    "Spain": ("ESP", (190, 40, 50)), "Belgium": ("BEL", (240, 190, 40)),
    "Norway": ("NOR", (150, 45, 80)), "England": ("ENG", (225, 225, 235)),
    "Argentina": ("ARG", (110, 180, 230)), "Egypt": ("EGY", (225, 90, 55)),
    "Switzerland": ("SUI", (220, 55, 55)), "Colombia": ("COL", (245, 210, 50)),
}


def _flag_france(fs, d):
    w = d // 3
    fs.fill((0, 35, 149), (0, 0, w, d))
    fs.fill((255, 255, 255), (w, 0, d - 2 * w, d))
    fs.fill((206, 17, 38), (2 * w, 0, w, d))


def _flag_argentina(fs, d):
    h = d // 3
    fs.fill((104, 171, 224), (0, 0, d, h))
    fs.fill((255, 255, 255), (0, h, d, d - 2 * h))
    fs.fill((104, 171, 224), (0, d - h, d, h))
    r = max(2, int(d * 0.11))
    pygame.draw.circle(fs, (247, 199, 45), (d // 2, d // 2), r)
    pygame.draw.circle(fs, (133, 90, 20), (d // 2, d // 2), r, max(1, r // 5))


FLAG_DRAW = {"France": _flag_france, "Argentina": _flag_argentina}


def draw_token(surf, team, center, r, ring=None):
    """Jeton joueur : drapeau réel si dispo (France/Argentine), pastille sinon."""
    draw_fn = FLAG_DRAW.get(team)
    if draw_fn:
        d = 2 * r
        tmp = pygame.Surface((d, d), pygame.SRCALPHA)
        draw_fn(tmp, d)
        mask = pygame.Surface((d, d), pygame.SRCALPHA)
        pygame.draw.circle(mask, (255, 255, 255, 255), (r, r), r)
        tmp.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        surf.blit(tmp, (center[0] - r, center[1] - r))
    else:
        pygame.draw.circle(surf, META[team][1], center, r)
    pygame.draw.circle(surf, ring or (250, 250, 252), center, r, max(2, r // 8))


def flag_icon(surf, team, topleft, size):
    """Petit rectangle drapeau (pour les cartes texte hors terrain)."""
    w, h = size
    tmp = pygame.Surface((w, h), pygame.SRCALPHA)
    if team == "France":
        bw = w // 3
        tmp.fill((0, 35, 149), (0, 0, bw, h))
        tmp.fill((255, 255, 255), (bw, 0, w - 2 * bw, h))
        tmp.fill((206, 17, 38), (2 * bw, 0, bw, h))
    elif team == "Argentina":
        bh = h // 3
        tmp.fill((104, 171, 224), (0, 0, w, bh))
        tmp.fill((255, 255, 255), (0, bh, w, h - 2 * bh))
        tmp.fill((104, 171, 224), (0, h - bh, w, bh))
        r = max(2, int(min(w, h) * 0.16))
        pygame.draw.circle(tmp, (247, 199, 45), (w // 2, h // 2), r)
        pygame.draw.circle(tmp, (133, 90, 20), (w // 2, h // 2), r, max(1, r // 5))
    else:
        tmp.fill(META.get(team, ("", (120, 120, 120)))[1])
    pygame.draw.rect(tmp, (250, 250, 252), (0, 0, w, h), 2)
    surf.blit(tmp, topleft)


def _mapper(rect):
    x, y, w, h = rect
    def to(px, py):
        sx = x + (py / E.W) * w
        sy = y + (1 - px / E.L) * h            # px=L (attaque équipe A) = en haut
        return int(sx), int(sy)
    return to


def pitch(surf, rect, st, teamA, teamB, score, fonts, big=False, title=None, duel=None):
    x, y, w, h = rect
    to = _mapper(rect)
    codeA, colA = META[teamA]
    codeB, colB = META[teamB]
    # pelouse rayée
    nb = 8
    bh = h / nb
    for i in range(nb):
        c = (34, 146, 80) if i % 2 == 0 else (28, 126, 66)
        pygame.draw.rect(surf, c, (x, int(y + i * bh), w, int(bh) + 1))
    lw = 3 if big else 2
    pygame.draw.rect(surf, LINE, (x, y, w, h), lw)
    pygame.draw.line(surf, LINE, (x, y + h // 2), (x + w, y + h // 2), lw)
    pygame.draw.circle(surf, LINE, (x + w // 2, y + h // 2), int(h * 0.07), lw)
    # buts (haut = équipe B défend, bas = équipe A défend)
    gw = int(E.GOAL_H / E.W * w)
    gx = x + w // 2 - gw // 2
    pygame.draw.rect(surf, colB, (gx, y - 4, gw, 8))
    pygame.draw.rect(surf, colA, (gx, y + h - 4, gw, 8))
    # entités
    pr = int(w * (0.075 if big else 0.055))
    gr = int(pr * 0.85)
    br = max(int(w * 0.028), 4)
    for gk, team in ((st["gk0"], teamA), (st["gk1"], teamB)):
        draw_token(surf, team, to(*gk), gr, ring=GK_RING)
    if st.get("carrier", -1) >= 0:
        pc = to(*(st["p0"] if st["carrier"] == 0 else st["p1"]))
        pygame.draw.circle(surf, CARRY, pc, pr + max(3, pr // 3), max(3, pr // 4))
    for p, team in ((st["p0"], teamA), (st["p1"], teamB)):
        draw_token(surf, team, to(*p), pr)
    pygame.draw.circle(surf, BALLC, to(*st["ball"]), br)
    pygame.draw.circle(surf, (30, 30, 30), to(*st["ball"]), br, max(1, br // 3))
    if duel is not None:
        bpos = to(*st["ball"])
        ring_r = br + max(6, int(w * 0.045))
        pygame.draw.circle(surf, duel, bpos, ring_r, max(2, int(w * 0.014)))
        pygame.draw.circle(surf, duel, bpos, ring_r + max(3, int(w * 0.02)), 2)
    # ligne de score au-dessus de la case
    f = fonts["cell_big"] if big else fonts["cell"]
    sc = f.render(f"{codeA} {score[0]}-{score[1]} {codeB}", True, LINE)
    surf.blit(sc, (x + w // 2 - sc.get_width() // 2, y - sc.get_height() - 6))
    if title:
        t = fonts["cell"].render(title, True, (255, 210, 70))
        surf.blit(t, (x + w // 2 - t.get_width() // 2, y + h + 6))


def make_fonts():
    pygame.font.init()
    mk = lambda s: pygame.font.SysFont("Arial", s, bold=True)
    return {"cell": mk(30), "cell_big": mk(54), "title": mk(66),
            "name": mk(46), "huge": mk(130), "small": mk(26)}
