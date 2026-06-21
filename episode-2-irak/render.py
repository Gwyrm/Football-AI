"""Rendu vidéo du match 2v2 à rôles — style BROADCAST TV / HUD FIFA (9:16).

Identité visuelle volontairement DIFFÉRENTE de l'épisode 1 (qui montrait une
pelouse verte rayée + ronds-drapeaux). Ici : pelouse cinématique sombre avec
vignette, joueurs = PASTILLES couleur d'équipe (numéro + étiquette de nom),
scorebug type retransmission, lower-thirds de chaîne sport, cartes graphiques.

    python render.py --smoke           # agents scriptés (valide la physique)
    python render.py --random          # agents aléatoires (test brut de l'env)
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import tempfile

import numpy as np
import pygame
import pygame.gfxdraw as gfx

import env as E

W_PX, H_PX, FPS = 1080, 1920, 30

# --- palette broadcast (nuit, contrastée) ---
BG = (8, 11, 15)
TURF_A, TURF_B = (26, 78, 50), (22, 70, 45)      # bandes de tonte subtiles
LINE = (228, 238, 232)
BALLC = (252, 252, 250)
FRANCE_FILL, IRAQ_FILL = (38, 86, 214), (206, 42, 54)   # pastilles pleines
FRANCE_C, IRAQ_C = (120, 170, 255), (245, 110, 110)     # textes lisibles
GOLD = (250, 210, 70)
PANEL = (12, 16, 22)
# drapeaux (pour les petits écussons du scorebug uniquement)
FR_STRIPES = [(0, 35, 149), (255, 255, 255), (206, 17, 38)]
IQ_STRIPES = [(206, 17, 38), (255, 255, 255), (20, 20, 20)]
IRAQ_GREEN = (0, 122, 61)

# numéros + libellés des 4 joueurs
NUM = {"p0": "10", "p1": "9", "gk0": "16", "gk1": "1"}

MX = 70
FIELD_W = W_PX - 2 * MX
FIELD_H = int(FIELD_W * (E.L / E.W))
Y0 = (H_PX - FIELD_H) // 2 + 40                  # un peu plus bas (place au scorebug)
X0 = MX

IMPACT = "/System/Library/Fonts/Supplemental/Impact.ttf"
ARIALB = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


def make_fonts():
    imp = lambda s: pygame.font.Font(IMPACT, s)
    ari = lambda s: pygame.font.Font(ARIALB, s)
    return {"score": imp(86), "cap": ari(50), "name": ari(30), "num": imp(40),
            "huge": imp(150), "title": imp(130), "title_vs": imp(74),
            "small": ari(38), "tiny": ari(30), "stat": imp(62), "label": ari(34),
            "chip": ari(28)}


def to_screen(px, py):
    sx = X0 + (py / E.W) * FIELD_W
    sy = Y0 + (1 - px / E.L) * FIELD_H        # px=L (attaque France) → en haut
    return int(sx), int(sy)


def _round_rect(surf, rect, color, radius=18, width=0):
    pygame.draw.rect(surf, color, rect, width, border_radius=radius)


def _blurred(src, factor=3):
    """Flou bon marché : down-scale puis up-scale (gaussian_blur absent de pygame 2.6)."""
    w, h = src.get_size()
    small = pygame.transform.smoothscale(src, (max(1, w // factor), max(1, h // factor)))
    return pygame.transform.smoothscale(small, (w, h))


_SHADOW = {}


def _soft_shadow(r):
    """Ombre de contact douce (cache par rayon) : ellipse aplatie floutée."""
    if r not in _SHADOW:
        pad = r
        s = pygame.Surface((2 * r + 2 * pad, 2 * r + 2 * pad), pygame.SRCALPHA)
        pygame.draw.ellipse(s, (0, 0, 0, 95),
                            (pad, pad + int(r * 0.55), 2 * r, int(r * 0.95)))
        _SHADOW[r] = _blurred(s, 3)
    return _SHADOW[r]


def _text_shadow(surf, font, txt, color, cx, cy, off=2, a=150, blur=3):
    """Texte avec ombre portée douce, centré sur (cx, cy)."""
    sh = font.render(txt, True, (0, 0, 0))
    pad = blur * 4
    s = pygame.Surface((sh.get_width() + 2 * pad, sh.get_height() + 2 * pad), pygame.SRCALPHA)
    s.blit(sh, (pad, pad))
    s = _blurred(s, blur)
    s.set_alpha(a)
    surf.blit(s, (cx - sh.get_width() // 2 - pad + off, cy - sh.get_height() // 2 - pad + off))
    g = font.render(txt, True, color)
    surf.blit(g, (cx - g.get_width() // 2, cy - g.get_height() // 2))


def _aa_disc(surf, cx, cy, r, fill, accent, ring=3):
    """Pastille nette anti-aliasée : disque plein + liseré accent, bords AA."""
    gfx.filled_circle(surf, cx, cy, r, accent)
    gfx.filled_circle(surf, cx, cy, r - ring, fill)
    gfx.aacircle(surf, cx, cy, r, accent)
    gfx.aacircle(surf, cx, cy, r - ring, fill)


# ---------------------------------------------------------------- écussons drapeaux
def flag_circle(surf, center, r, stripes, orient="v", takbir=False, ring=GOLD):
    d = 2 * r
    tmp = pygame.Surface((d, d), pygame.SRCALPHA)
    w = d / len(stripes)
    for i, c in enumerate(stripes):
        if orient == "v":
            pygame.draw.rect(tmp, c, (int(i * w), 0, int(w) + 1, d))
        else:
            pygame.draw.rect(tmp, c, (0, int(i * w), d, int(w) + 1))
    if takbir:
        for k in range(3):
            x = int(d * (0.30 + 0.20 * k))
            pygame.draw.line(tmp, IRAQ_GREEN, (x, int(d * 0.46)), (x, int(d * 0.54)), 2)
    mask = pygame.Surface((d, d), pygame.SRCALPHA)
    pygame.draw.circle(mask, (255, 255, 255, 255), (r, r), r)
    tmp.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
    surf.blit(tmp, (center[0] - r, center[1] - r))
    pygame.draw.circle(surf, ring or LINE, center, r, 3)


# ---------------------------------------------------------------- pelouse cinématique
_VIGNETTE = None
_LIGHT = None
_GRAIN = None
_TICK = [0]


def _radial(cx_f, cy_f):
    """Champ radial lisse [0..1] (1 au centre donné, 0 aux coins)."""
    ys, xs = np.mgrid[0:H_PX, 0:W_PX]
    d = np.sqrt((xs - W_PX * cx_f) ** 2 + (ys - H_PX * cy_f) ** 2)
    return d / d.max()


def _vignette():
    """Vignette froide lisse (numpy, sans banding)."""
    global _VIGNETTE
    if _VIGNETTE is None:
        t = _radial(0.5, 0.5)
        a = (np.clip(t, 0, 1) ** 2 * 165).astype(np.uint8)
        v = pygame.Surface((W_PX, H_PX), pygame.SRCALPHA)
        rgb = pygame.surfarray.pixels3d(v)
        rgb[:] = np.array([4, 7, 11])[None, None, :]          # noir légèrement froid
        del rgb
        pygame.surfarray.pixels_alpha(v)[:] = a.T
        _VIGNETTE = v
    return _VIGNETTE


def _lighting():
    """Spot chaud doux décentré vers le haut (projecteurs), additif premultiplié."""
    global _LIGHT
    if _LIGHT is None:
        t = _radial(0.5, 0.40)
        inten = np.clip(1 - t / 0.85, 0, 1) ** 2                  # 0..1
        warm = np.array([255, 240, 205]) * (20 / 255.0)
        rgb = (inten[:, :, None] * warm[None, None, :]).astype(np.uint8)
        _LIGHT = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
    return _LIGHT


def _grain():
    """Grain monochrome très subtil STATIQUE (anti-banding), additif, compressible."""
    global _GRAIN
    if _GRAIN is None:
        g = np.random.default_rng(0).integers(0, 14, (H_PX, W_PX, 1), dtype=np.uint8).repeat(3, axis=2)
        _GRAIN = [pygame.surfarray.make_surface(np.transpose(g, (1, 0, 2)))]
    return _GRAIN


def draw_pitch(surf):
    surf.fill(BG)
    nb = 10
    bh = FIELD_H / nb
    for i in range(nb):
        c = TURF_A if i % 2 == 0 else TURF_B
        pygame.draw.rect(surf, c, (X0, int(Y0 + i * bh), FIELD_W, int(bh) + 1))
    # teinte d'appartenance très légère (haut Irak / bas France)
    for col, oy in ((IRAQ_FILL, Y0), (FRANCE_FILL, Y0 + FIELD_H // 2)):
        t = pygame.Surface((FIELD_W, FIELD_H // 2), pygame.SRCALPHA)
        t.fill((*col, 22)); surf.blit(t, (X0, oy))
    # lignes fines translucides
    ln = pygame.Surface((W_PX, H_PX), pygame.SRCALPHA)
    LL = (*LINE, 150)
    pygame.draw.rect(ln, LL, (X0, Y0, FIELD_W, FIELD_H), 3, border_radius=6)
    pygame.draw.line(ln, LL, (X0, Y0 + FIELD_H // 2), (X0 + FIELD_W, Y0 + FIELD_H // 2), 2)
    pygame.draw.circle(ln, LL, (X0 + FIELD_W // 2, Y0 + FIELD_H // 2), 78, 2)
    pygame.draw.circle(ln, LL, (X0 + FIELD_W // 2, Y0 + FIELD_H // 2), 6)
    bw, bz = int(FIELD_W * 0.54), int(FIELD_H * 0.12)
    pygame.draw.rect(ln, LL, (X0 + FIELD_W // 2 - bw // 2, Y0, bw, bz), 2)
    pygame.draw.rect(ln, LL, (X0 + FIELD_W // 2 - bw // 2, Y0 + FIELD_H - bz, bw, bz), 2)
    surf.blit(ln, (0, 0))
    # buts colorés
    gw = int(E.GOAL_H / E.W * FIELD_W)
    gx = X0 + FIELD_W // 2 - gw // 2
    pygame.draw.rect(surf, IRAQ_C, (gx, Y0 - 9, gw, 12), border_radius=4)
    pygame.draw.rect(surf, FRANCE_C, (gx, Y0 + FIELD_H - 3, gw, 12), border_radius=4)
    surf.blit(_lighting(), (0, 0), special_flags=pygame.BLEND_RGB_ADD)   # projecteurs chauds
    surf.blit(_vignette(), (0, 0))                                       # bord froid
    surf.blit(_grain()[0], (0, 0), special_flags=pygame.BLEND_RGB_ADD)   # grain STATIQUE (compressible)


# ---------------------------------------------------------------- pastille joueur
def draw_token(surf, center, r, fill, accent, num, fonts, label=None, top=False):
    cx, cy = center
    sh = _soft_shadow(r)                                              # ombre de contact douce
    surf.blit(sh, (cx - sh.get_width() // 2, cy - sh.get_height() // 2 + int(r * 0.30)))
    _aa_disc(surf, cx, cy, r, fill, accent)                           # pastille nette anti-aliasée
    hi = pygame.Surface((2 * r, 2 * r), pygame.SRCALPHA)              # petit glint discret
    pygame.draw.circle(hi, (255, 255, 255, 26), (r, int(r * 0.55)), int(r * 0.5))
    surf.blit(hi, (cx - r, cy - r), special_flags=pygame.BLEND_RGBA_ADD)
    _text_shadow(surf, fonts["num"], str(num), (255, 255, 255), cx, cy - 2, off=2, a=140)
    if label:                                                         # étiquette nom
        lt = fonts["name"].render(label, True, (255, 255, 255))
        pw, ph = lt.get_width() + 22, lt.get_height() + 8
        ly = cy - r - ph - 6 if top else cy + r + 6
        pill = pygame.Surface((pw, ph), pygame.SRCALPHA)
        _round_rect(pill, (0, 0, pw, ph), (*accent, 235), radius=ph // 2)
        surf.blit(pill, (cx - pw // 2, ly))
        surf.blit(lt, (cx - lt.get_width() // 2, ly + 4))


# ---------------------------------------------------------------- scorebug broadcast
def draw_scorebug(surf, fonts, score, clock=None, minute=None, goals=None, phase=None):
    bw, bh = 560, 96
    bx, by = W_PX // 2 - bw // 2, 36
    panel = pygame.Surface((bw, bh), pygame.SRCALPHA)
    _round_rect(panel, (0, 0, bw, bh), (*PANEL, 235), radius=16)
    _round_rect(panel, (0, 0, bw, bh), (*GOLD, 120), radius=16, width=2)
    surf.blit(panel, (bx, by))
    cy = by + bh // 2
    flag_circle(surf, (bx + 52, cy), 30, FR_STRIPES, "v", ring=(255, 255, 255))
    flag_circle(surf, (bx + bw - 52, cy), 30, IQ_STRIPES, "h", takbir=True, ring=(255, 255, 255))
    fa = fonts["label"].render("FRA", True, FRANCE_C)
    surf.blit(fa, (bx + 92, cy - fa.get_height() // 2))
    ia = fonts["label"].render("IRQ", True, IRAQ_C)
    surf.blit(ia, (bx + bw - 92 - ia.get_width(), cy - ia.get_height() // 2))
    _text_shadow(surf, fonts["score"], f"{score[0]} - {score[1]}", LINE, W_PX // 2, cy - 4, off=2, a=120)
    # ligne de chips : phase (RÉSUMÉ) + horloge
    y1 = by + bh + 6
    items = [("phase", phase)] if phase else []
    if clock:
        items.append(("clock", clock))
    if items:
        rends = [(k, fonts["tiny"].render(t, True, (10, 12, 16) if k == "phase" else (200, 212, 222)))
                 for k, t in items]
        gap = 10
        total = sum(t.get_width() + 24 for _, t in rends) + gap * (len(rends) - 1)
        x = W_PX // 2 - total // 2
        for k, t in rends:
            cw = t.get_width() + 24
            if k == "phase":
                _round_rect(surf, (x, y1, cw, 34), GOLD, radius=8)
            else:
                chip = pygame.Surface((cw, 34), pygame.SRCALPHA)
                _round_rect(chip, (0, 0, cw, 34), (0, 0, 0, 160), radius=8)
                surf.blit(chip, (x, y1))
            surf.blit(t, (x + 12, y1 + (34 - t.get_height()) // 2))
            x += cw + gap
    # timeline 0'->90' + marqueurs de buts (accumulation 0-0 -> final)
    if minute is not None:
        rail_w = 360
        rx = W_PX // 2 - rail_w // 2
        ry = y1 + (46 if items else 8)
        track = pygame.Surface((rail_w, 6), pygame.SRCALPHA)
        _round_rect(track, (0, 0, rail_w, 6), (255, 255, 255, 55), radius=3)
        surf.blit(track, (rx, ry))
        fillw = max(2, int(rail_w * max(0.0, min(1.0, minute / 90.0))))
        _round_rect(surf, (rx, ry, fillw, 6), GOLD, radius=3)
        for m, side in (goals or []):
            gx = rx + int(rail_w * min(m, 90) / 90.0)
            gfx.filled_circle(surf, gx, ry + 3, 7, FRANCE_FILL if side == 0 else IRAQ_FILL)
            gfx.aacircle(surf, gx, ry + 3, 7, (255, 255, 255))
        gfx.filled_circle(surf, rx + fillw, ry + 3, 5, (255, 255, 255))
        gfx.aacircle(surf, rx + fillw, ry + 3, 5, (255, 255, 255))


# ---------------------------------------------------------------- lower third
def draw_lower_third(surf, fonts, text, accent=GOLD):
    if not text:
        return
    t = fonts["cap"].render(text, True, LINE)
    if t.get_width() > W_PX - 200:
        sz = max(30, int(50 * (W_PX - 200) / t.get_width()))
        t = pygame.font.Font(ARIALB, sz).render(text, True, LINE)
    bw = t.get_width() + 150
    bh = 84
    bx, by = W_PX // 2 - bw // 2, H_PX - 200
    bar = pygame.Surface((bw, bh), pygame.SRCALPHA)
    _round_rect(bar, (0, 0, bw, bh), (*PANEL, 230), radius=14)
    pygame.draw.rect(bar, accent, (0, 0, 12, bh), border_top_left_radius=14, border_bottom_left_radius=14)
    surf.blit(bar, (bx, by))
    surf.blit(t, (W_PX // 2 - t.get_width() // 2 + 6, by + bh // 2 - t.get_height() // 2))
    pygame.draw.line(surf, (*accent, 255), (bx + 24, by + bh - 3), (bx + bw - 24, by + bh - 3), 3)


def draw_subtitle(surf, fonts, text, accent=GOLD):
    """Sous-titre burné (jusqu'à 2 lignes) ancré en bas, au-dessus du safe-area TikTok."""
    if not text:
        return
    font = fonts["cap"]
    maxw = W_PX - 200
    lines, cur = [], ""
    for w in text.split():
        cand = (cur + " " + w).strip()
        if not cur or font.size(cand)[0] <= maxw:
            cur = cand
        else:
            lines.append(cur); cur = w
    if cur:
        lines.append(cur)
    lines = lines[:2]
    rends = [font.render(l, True, LINE) for l in lines]
    bw = max(r.get_width() for r in rends) + 80
    lh = rends[0].get_height() + 4
    bh = lh * len(rends) + 26
    bx, by = W_PX // 2 - bw // 2, H_PX - 150 - bh
    bar = pygame.Surface((bw, bh), pygame.SRCALPHA)
    _round_rect(bar, (0, 0, bw, bh), (*PANEL, 238), radius=14)
    pygame.draw.rect(bar, accent, (0, 0, 12, bh),
                     border_top_left_radius=14, border_bottom_left_radius=14)
    surf.blit(bar, (bx, by))
    y = by + 13
    for r in rends:
        surf.blit(r, (W_PX // 2 - r.get_width() // 2, y)); y += lh


# ---------------------------------------------------------------- le terrain + tout
def draw(surf, st, score, fonts, caption="", names=("", ""), flash=None, banner=None,
         ghosts=None, clock=None, accent=GOLD, phase=None, minute=None, goals=None):
    draw_pitch(surf)
    # allonge des gardiens (arcs ténus dorés)
    for side, who in ((0, "Maignan"), (1, "Hassan")):
        _, reach, _, _ = E.gk_stats_to_physics(*E.KEEPERS[who])
        rr = int(reach / E.W * FIELD_W)
        gp = to_screen(*st[f"gk{side}"])
        ring = pygame.Surface((rr * 2 + 4, rr * 2 + 4), pygame.SRCALPHA)
        pygame.draw.circle(ring, (*GOLD, 38), (rr + 2, rr + 2), rr)
        surf.blit(ring, (gp[0] - rr - 2, gp[1] - rr - 2))
    # traînée de balle
    br = int(E.BR / E.W * FIELD_W)
    if ghosts:
        for i, gb in enumerate(ghosts):
            a = int(135 * (i + 1) / (len(ghosts) + 1))
            rr = max(int(br * (0.5 + 0.5 * (i + 1) / len(ghosts))), 5)
            g = pygame.Surface((rr * 2, rr * 2), pygame.SRCALPHA)
            pygame.draw.circle(g, (255, 255, 255, a), (rr, rr), rr)
            cx, cy = to_screen(*gb)
            surf.blit(g, (cx - rr, cy - rr))
    # joueurs (pastilles)
    pr = int(E.PR / E.W * FIELD_W) + 14
    gr = int(pr * 0.82)
    draw_token(surf, to_screen(*st["p1"]), pr, IRAQ_FILL, IRAQ_C, NUM["p1"], fonts,
               label=names[1] or None, top=True)
    draw_token(surf, to_screen(*st["gk1"]), gr, IRAQ_FILL, GOLD, NUM["gk1"], fonts)
    draw_token(surf, to_screen(*st["gk0"]), gr, FRANCE_FILL, GOLD, NUM["gk0"], fonts)
    draw_token(surf, to_screen(*st["p0"]), pr, FRANCE_FILL, FRANCE_C, NUM["p0"], fonts,
               label=names[0] or None, top=False)
    # balle : halo dégonflé + micro-ombre de contact + cœur anti-aliasé
    bc = to_screen(*st["ball"])
    brr = max(br, 10)
    gr = int(brr * 1.4)
    glow = pygame.Surface((gr * 2, gr * 2), pygame.SRCALPHA)
    pygame.draw.circle(glow, (255, 255, 255, 35), (gr, gr), gr)
    surf.blit(glow, (bc[0] - gr, bc[1] - gr))
    bsh = _soft_shadow(brr)
    surf.blit(bsh, (bc[0] - bsh.get_width() // 2, bc[1] - bsh.get_height() // 2 + int(brr * 0.3)))
    gfx.filled_circle(surf, bc[0], bc[1], brr, BALLC)
    gfx.aacircle(surf, bc[0], bc[1], brr, BALLC)
    # HUD broadcast
    if score is not None:
        draw_scorebug(surf, fonts, score, clock, minute, goals, phase)
    if flash:
        fl = pygame.Surface((W_PX, H_PX), pygame.SRCALPHA); fl.fill(flash); surf.blit(fl, (0, 0))
    if banner:
        draw_banner(surf, fonts, *banner)
    draw_subtitle(surf, fonts, caption, accent)


def draw_banner(surf, fonts, txt, col):
    """Bandeau de but/arrêt type incrustation TV (bloc couleur qui barre l'écran)."""
    b = fonts["huge"].render(txt, True, (255, 255, 255))
    bh = b.get_height() + 30
    by = int(0.36 * H_PX)
    strip = pygame.Surface((W_PX, bh), pygame.SRCALPHA)
    strip.fill((*col, 235))
    surf.blit(strip, (0, by))
    pygame.draw.line(surf, GOLD, (0, by), (W_PX, by), 4)
    pygame.draw.line(surf, GOLD, (0, by + bh), (W_PX, by + bh), 4)
    surf.blit(b, (W_PX // 2 - b.get_width() // 2, by + 15))


# ---------------------------------------------------------------- effet plongeon gardien
def draw_keeper_dive(surf, gk_center, ball_center, r, fill, accent, prog=0.0):
    for i in range(4):
        f = (i + 1) / 5
        x = int(gk_center[0] + (ball_center[0] - gk_center[0]) * f)
        y = int(gk_center[1] + (ball_center[1] - gk_center[1]) * f)
        ghost = pygame.Surface((2 * r + 2, 2 * r + 2), pygame.SRCALPHA)
        pygame.draw.circle(ghost, (*fill, 70), (r + 1, r + 1), int(r * (0.6 + 0.4 * f)))
        surf.blit(ghost, (x - r, y - r))
    pygame.draw.circle(surf, fill, ball_center, int(r * 1.05))
    pygame.draw.circle(surf, GOLD, ball_center, int(r * 1.05), 3)
    rr = int(r * (1.6 + prog * 2.2))
    burst = pygame.Surface((2 * rr + 4, 2 * rr + 4), pygame.SRCALPHA)
    pygame.draw.circle(burst, (*GOLD, max(0, int(170 * (1 - prog)))), (rr + 2, rr + 2), rr, 5)
    surf.blit(burst, (ball_center[0] - rr - 2, ball_center[1] - rr - 2))


# ============================================================ CARTES GRAPHIQUES
def _veil(surf, alpha=170):
    """Assombrit le gameplay derrière une carte (playbook : jamais d'écran noir fixe)."""
    v = pygame.Surface((W_PX, H_PX), pygame.SRCALPHA); v.fill((6, 9, 13, alpha))
    surf.blit(v, (0, 0))


def _kicker(surf, fonts, x, y, text, color):
    """Petit sur-titre type rubrique d'émission."""
    t = fonts["chip"].render(text, True, (10, 12, 16))
    pw = t.get_width() + 28
    _round_rect(surf, (x, y, pw, 40), color, radius=8)
    surf.blit(t, (x + 14, y + 6))
    return pw


def draw_pred_card(surf, fonts, p_fra=80, prog=1.0):
    """IA Nº1 — la calculatrice : barre de probabilité qui se remplit 0 -> p_fra%."""
    _veil(surf)
    prog = max(0.0, min(1.0, prog))
    cx = W_PX // 2
    _kicker(surf, fonts, cx - 250, 360, "IA Nº1 · LA CALCULATRICE", GOLD)
    h1 = fonts["title_vs"].render("ELLE SIMULE LE TOURNOI", True, LINE)
    surf.blit(h1, (cx - h1.get_width() // 2, 430))
    sub = fonts["small"].render("classement Elo + modèle de Poisson", True, (175, 195, 210))
    surf.blit(sub, (cx - sub.get_width() // 2, 520))
    # barre de proba (France grandit avec prog)
    bw, bh, by = 760, 96, 700
    bx = cx - bw // 2
    shown = p_fra * prog
    fw = max(2, int(bw * shown / 100))
    _round_rect(surf, (bx, by, bw, bh), IRAQ_FILL, radius=16)
    _round_rect(surf, (bx, by, fw, bh), FRANCE_FILL, radius=16)
    pygame.draw.rect(surf, BG, (bx + fw - 2, by, 4, bh))
    _round_rect(surf, (bx, by, bw, bh), (*LINE, 160), radius=16, width=3)
    pf = fonts["stat"].render(f"{int(round(shown))}%", True, (255, 255, 255))
    surf.blit(pf, (bx + 24, by + bh // 2 - pf.get_height() // 2))
    if prog > 0.85:
        pi = fonts["stat"].render(f"{100 - p_fra}%", True, (255, 255, 255))
        surf.blit(pi, (bx + bw - 24 - pi.get_width(), by + bh // 2 - pi.get_height() // 2))
    lf = fonts["label"].render("FRANCE", True, FRANCE_C)
    surf.blit(lf, (bx, by - 48))
    li = fonts["label"].render("IRAK", True, IRAQ_C)
    surf.blit(li, (bx + bw - li.get_width(), by - 48))
    verdict = fonts["small"].render("verdict : la France gagne", True, (210, 220, 230))
    surf.blit(verdict, (cx - verdict.get_width() // 2, by + bh + 40))


def _stat_chip(surf, fonts, x, y, label, value, accent, w=150, alpha=255, dy=0):
    h = 108
    chip = pygame.Surface((w, h), pygame.SRCALPHA)
    _round_rect(chip, (0, 0, w, h), (*PANEL, 245), radius=12)
    _round_rect(chip, (0, 0, w, h), (*accent, 150), radius=12, width=2)
    v = fonts["num"].render(str(value), True, (255, 255, 255))
    chip.blit(v, (w // 2 - v.get_width() // 2, 14))
    l = fonts["chip"].render(label, True, (180, 198, 212))
    if l.get_width() > w - 14:
        sz = max(20, int(28 * (w - 14) / l.get_width()))
        l = pygame.font.Font(ARIALB, sz).render(label, True, (180, 198, 212))
    chip.blit(l, (w // 2 - l.get_width() // 2, h - 38))
    if alpha < 255:
        chip.set_alpha(alpha)
    surf.blit(chip, (x, y + dy))


def draw_lineup_card(surf, fonts, reveal=1.0):
    """IA Nº2 — la joueuse : feuille de match, vraies stats EA (révélation en cascade)."""
    _veil(surf)
    reveal = max(0.0, min(1.0, reveal))
    cx = W_PX // 2
    _kicker(surf, fonts, cx - 210, 250, "IA Nº2 · LA JOUEUSE", GOLD)
    h1 = fonts["title_vs"].render("ELLE JOUE LE MATCH", True, LINE)
    surf.blit(h1, (cx - h1.get_width() // 2, 320))
    sub = fonts["small"].render("quatre réseaux, vraies notes EA FC 26", True, (175, 195, 210))
    surf.blit(sub, (cx - sub.get_width() // 2, 410))
    rows = [  # (y, fill, accent, num, nom, gk, [(label,val)..], fenêtre de reveal)
        (520, FRANCE_FILL, FRANCE_C, "10", "MBAPPÉ", "MAIGNAN (G)",
         [("PAC", 97), ("TIR", 90), ("DRI", 92)], 0.0),
        (680, IRAQ_FILL, IRAQ_C, "9", "AL HAMADI", "HASSAN (G)",
         [("PAC", 79), ("TIR", 63), ("DRI", 64)], 0.45),
    ]
    for y, fill, accent, num, nom, gk, chips, t0 in rows:
        rp = max(0.0, min(1.0, (reveal - t0) / 0.5))
        if 0.04 < rp < 0.98:                              # halo doré sur la ligne en cours
            hl = pygame.Surface((720, 120), pygame.SRCALPHA)
            _round_rect(hl, (0, 0, 720, 120), (*GOLD, 28), radius=16)
            surf.blit(hl, (cx - 380, y - 6))
        draw_token(surf, (cx - 360, y + 46), 50, fill, accent, num, fonts)
        nm = fonts["name"].render(nom, True, accent)
        surf.blit(nm, (cx - 300, y + 24))
        gkt = fonts["tiny"].render(gk, True, (175, 195, 210))
        surf.blit(gkt, (cx - 300, y + 60))
        x = cx - 30
        for label, val in chips:                           # chips qui glissent + apparaissent
            _stat_chip(surf, fonts, x, y, label, val, accent,
                       alpha=int(255 * rp), dy=int((1 - rp) * 22))
            x += 162


def draw_data_card(surf, fonts, irak_goals=0, poss_irak=69, pred=80, prog=1.0):
    """TWIST — paradoxe : le ballon pour l'Irak (barre qui gonfle) mais ZÉRO but (fixe)."""
    _veil(surf, alpha=150)
    prog = max(0.0, min(1.0, prog))
    cx = W_PX // 2
    pw, px = 820, (W_PX - 820) // 2
    py, ph = 300, 900
    panel = pygame.Surface((pw, ph), pygame.SRCALPHA)
    _round_rect(panel, (0, 0, pw, ph), (*PANEL, 232), radius=24)
    _round_rect(panel, (0, 0, pw, ph), (*GOLD, 110), radius=24, width=2)
    surf.blit(panel, (px, py))
    _kicker(surf, fonts, cx - 165, py + 36, "LE VERDICT · 300 MATCHS", GOLD)
    # le ZÉRO reste fixe et net dès la première frame (son immobilité fait le contraste)
    big = fonts["huge"].render(str(irak_goals), True, IRAQ_C)
    surf.blit(big, (cx - big.get_width() // 2, py + 100))
    lab = fonts["small"].render("but pour l'Irak en 300 matchs", True, (215, 225, 235))
    surf.blit(lab, (cx - lab.get_width() // 2, py + 290))
    # barre « ballon pour l'Irak » qui se remplit 0 -> 69%
    bw, bh, by = 720, 70, py + 400
    bx = cx - bw // 2
    pl = fonts["label"].render("BALLON POUR L'IRAK", True, IRAQ_C)
    surf.blit(pl, (bx, by - 48))
    shown = poss_irak * prog
    fw = max(2, int(bw * shown / 100))
    _round_rect(surf, (bx, by, bw, bh), (*PANEL, 255), radius=12)
    _round_rect(surf, (bx, by, fw, bh), IRAQ_FILL, radius=12)
    _round_rect(surf, (bx, by, bw, bh), (*LINE, 130), radius=12, width=2)
    pv = fonts["stat"].render(f"{int(round(shown))}%", True, (255, 255, 255))
    surf.blit(pv, (bx + 18, by + bh // 2 - pv.get_height() // 2))
    pr = fonts["small"].render("prédiction du modèle : 80% pour la France", True, (185, 200, 215))
    surf.blit(pr, (cx - pr.get_width() // 2, by + bh + 36))
    cc = fonts["title_vs"].render("AVOIR LE BALLON NE SUFFIT PAS", True, LINE)
    if cc.get_width() > pw - 60:
        cc = pygame.font.Font(IMPACT, 60).render("AVOIR LE BALLON NE SUFFIT PAS", True, LINE)
    surf.blit(cc, (cx - cc.get_width() // 2, by + bh + 120))
    foot = fonts["small"].render("les deux intelligences sont d'accord", True, GOLD)
    surf.blit(foot, (cx - foot.get_width() // 2, by + bh + 210))


def draw_end_card(surf, fonts, score, names, poss, vmax, prog=1.0):
    """Carton de fin qui SE CONSTRUIT (prog) : score -> stats -> question clivante.
    poss = (possession France %, possession Irak %)."""
    surf.fill(BG)
    surf.blit(_vignette(), (0, 0))
    prog = max(0.0, min(1.0, prog))
    cx = W_PX // 2
    _kicker(surf, fonts, cx - 95, 200, "TEMPS RÉGLEMENTAIRE", GOLD)
    # bandeau score (apparaît en premier)
    bw, bh, by = 720, 210, 280
    _round_rect(surf, (cx - bw // 2, by, bw, bh), (*PANEL, 255), radius=20)
    _round_rect(surf, (cx - bw // 2, by, bw, bh), (*GOLD, 110), radius=20, width=2)
    flag_circle(surf, (cx - bw // 2 + 90, by + bh // 2), 46, FR_STRIPES, "v", ring=(255, 255, 255))
    flag_circle(surf, (cx + bw // 2 - 90, by + bh // 2), 46, IQ_STRIPES, "h", takbir=True, ring=(255, 255, 255))
    sc = fonts["huge"].render(f"{score[0]} - {score[1]}", True, LINE)
    surf.blit(sc, (cx - sc.get_width() // 2, by + bh // 2 - sc.get_height() // 2))
    if score[0] != score[1]:
        i = 0 if score[0] > score[1] else 1
        w = fonts["cap"].render(f"{names[i].upper()} S'IMPOSE", True, (FRANCE_C, IRAQ_C)[i])
    else:
        w = fonts["cap"].render("MATCH FERMÉ, IRAK MUET", True, LINE)
    surf.blit(w, (cx - w.get_width() // 2, by + bh + 24))
    # stats (2e temps)
    if prog > 0.40:
        rows = [("POSSESSION", f"{poss[0]}%   -   {poss[1]}%"),
                ("VITESSE DE POINTE", f"{round(vmax[0] * 44)} km/h   -   {round(vmax[1] * 44)} km/h")]
        yy = 640
        for label, val in rows:
            l = fonts["small"].render(label, True, (175, 195, 210))
            surf.blit(l, (cx - l.get_width() // 2, yy))
            v = fonts["stat"].render(val, True, LINE)
            surf.blit(v, (cx - v.get_width() // 2, yy + 46)); yy += 160
    # question clivante à deux camps (3e temps)
    if prog > 0.70:
        q = fonts["title_vs"].render("QUELLE IA A RAISON ?", True, GOLD)
        surf.blit(q, (cx - q.get_width() // 2, 1000))
        camps = [("CELLE QUI CALCULE", FRANCE_FILL, FRANCE_C),
                 ("CELLE QUI JOUE", IRAQ_FILL, IRAQ_C)]
        cw, gap = 420, 30
        x0 = cx - (cw * 2 + gap) // 2
        for k, (lbl, fill, acc) in enumerate(camps):
            rx = x0 + k * (cw + gap)
            _round_rect(surf, (rx, 1110, cw, 96), (*fill, 235), radius=16)
            _round_rect(surf, (rx, 1110, cw, 96), (*acc, 220), radius=16, width=3)
            t = fonts["label"].render(lbl, True, (255, 255, 255))
            if t.get_width() > cw - 24:
                sz = max(24, int(34 * (cw - 24) / t.get_width()))
                t = pygame.font.Font(ARIALB, sz).render(lbl, True, (255, 255, 255))
            surf.blit(t, (rx + cw // 2 - t.get_width() // 2, 1110 + 48 - t.get_height() // 2))


def draw_zero_overlay(surf, fonts, pulse=1.0):
    """Overlay choc « 0 BUT EN 300 MATCHS » sur le gameplay (hook + boucle CTA).
    Suppose que le gameplay est déjà dessiné ; ajoute un voile + le 0 géant pulsé."""
    _veil(surf, alpha=165)
    pulse = max(0.0, min(1.0, pulse))
    cx = W_PX // 2
    kick = fonts["label"].render("VERDICT DE DEUX INTELLIGENCES · 300 MATCHS", True, GOLD)
    if kick.get_width() > W_PX - 80:
        kick = pygame.font.Font(ARIALB, 30).render("VERDICT DE DEUX INTELLIGENCES · 300 MATCHS", True, GOLD)
    surf.blit(kick, (cx - kick.get_width() // 2, int(0.20 * H_PX)))
    # 0 géant rouge avec halo + léger scale-in
    base = fonts["huge"]
    z = base.render("0", True, IRAQ_C)
    scale = 1.6 + 0.18 * pulse
    z = pygame.transform.smoothscale(z, (int(z.get_width() * scale), int(z.get_height() * scale)))
    zy = int(0.30 * H_PX)
    gr = int(z.get_height() * 0.72)                    # halo circulaire doux
    glow = pygame.Surface((gr * 2, gr * 2), pygame.SRCALPHA)
    for i in range(6):
        a = int(70 * pulse * (1 - i / 6))
        pygame.draw.circle(glow, (*IRAQ_FILL, a), (gr, gr), int(gr * (1 - i / 8)))
    surf.blit(glow, (cx - gr, zy + z.get_height() // 2 - gr))
    surf.blit(z, (cx - z.get_width() // 2, zy))
    sub = fonts["title_vs"].render("BUT POUR L'IRAK", True, LINE)
    surf.blit(sub, (cx - sub.get_width() // 2, zy + z.get_height() + 10))
    draw_lower_third(surf, fonts, "L'IRAK N'A JAMAIS MARQUÉ CONTRE LA FRANCE", accent=IRAQ_FILL)


def draw_kickoff_overlay(surf, fonts, pulse=1.0):
    """Coup d'envoi : cercle d'engagement qui pulse + bandeau COUP D'ENVOI.
    Sans veil (le scorebug 0-0 / 0' reste net dessous)."""
    pulse = max(0.0, min(1.0, pulse))
    ccx, ccy = X0 + FIELD_W // 2, Y0 + FIELD_H // 2
    rr = int(70 + 30 * pulse)
    ring = pygame.Surface((rr * 2 + 8, rr * 2 + 8), pygame.SRCALPHA)
    pygame.draw.circle(ring, (*GOLD, int(170 * (1 - 0.65 * pulse))), (rr + 4, rr + 4), rr, 4)
    surf.blit(ring, (ccx - rr - 4, ccy - rr - 4))
    _text_shadow(surf, fonts["title_vs"], "COUP D'ENVOI", GOLD, W_PX // 2, int(0.30 * H_PX))


def draw_fulltime_overlay(surf, fonts, score, goals=None):
    """Coup de sifflet final : 90' + score + timeline pleine (bookend du coup d'envoi)."""
    _veil(surf, alpha=150)
    cx = W_PX // 2
    _text_shadow(surf, fonts["huge"], "90'", GOLD, cx, int(0.27 * H_PX))
    _text_shadow(surf, fonts["title_vs"], "COUP DE SIFFLET FINAL", LINE, cx, int(0.40 * H_PX))
    sub = fonts["cap"].render(f"FRANCE  {score[0]} - {score[1]}  IRAK", True, LINE)
    surf.blit(sub, (cx - sub.get_width() // 2, int(0.45 * H_PX)))
    rail_w = 440
    rx = cx - rail_w // 2
    ry = int(0.53 * H_PX)
    track = pygame.Surface((rail_w, 8), pygame.SRCALPHA)
    _round_rect(track, (0, 0, rail_w, 8), (255, 255, 255, 70), radius=4)
    surf.blit(track, (rx, ry))
    _round_rect(surf, (rx, ry, rail_w, 8), GOLD, radius=4)
    for m, side in (goals or []):
        gx = rx + int(rail_w * min(m, 90) / 90.0)
        gfx.filled_circle(surf, gx, ry + 4, 8, FRANCE_FILL if side == 0 else IRAQ_FILL)
        gfx.aacircle(surf, gx, ry + 4, 8, (255, 255, 255))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "runs", "smoke_match.mp4"))
    args = ap.parse_args()

    A = [E.ATTACKERS["Mbappé"], E.ATTACKERS["Al Hamadi"]]
    K = [E.KEEPERS["Maignan"], E.KEEPERS["Hassan"]]
    env = E.MatchEnv(learn="att", learn_side=0, seed=7, att_stats=A, gk_stats=K)
    for sd in (0, 1):
        env.set_policy("gk", sd, "track")
    env.set_policy("att", 1, "chase")

    pygame.init()
    surf = pygame.Surface((W_PX, H_PX))
    fonts = make_fonts()
    names = ("MBAPPÉ", "AL HAMADI")
    score = [0, 0]

    def chase(side):
        tb = E._unit(env.ball - env.p[side]); tg = E._unit(env._goal_center(side) - env.ball)
        return E._unit(0.7 * tb + 0.3 * tg)

    with tempfile.TemporaryDirectory() as tmp:
        n = 0
        def save():
            nonlocal n
            pygame.image.save(surf, os.path.join(tmp, f"{n:05d}.png")); n += 1

        for ep in range(args.episodes):
            obs, _ = env.reset(seed=20 + ep); done = False; guard = 0
            while not done and guard < E.MAX_STEPS:
                guard += 1
                a = env.action_space.sample() if args.random else chase(0)
                obs, r, term, trunc, _ = env.step(a)
                draw(surf, env.state(), score, fonts, "SMOKE TEST · FRANCE vs IRAK", names,
                     clock="0'")
                save()
                if term or trunc:
                    if env.ball[0] > E.L - E.BR - 1e-3:
                        score[0] += 1; banner = ("BUT", FRANCE_FILL); flash = (255, 255, 255, 150)
                    elif env.ball[0] < E.BR + 1e-3:
                        score[1] += 1; banner = ("BUT", IRAQ_FILL); flash = (255, 255, 255, 150)
                    elif trunc:
                        banner = None; flash = None
                    else:
                        banner = ("ARRÊT", GOLD); flash = (250, 210, 70, 90)
                    for f in range(14):
                        draw(surf, env.state(), score, fonts, "SMOKE TEST · FRANCE vs IRAK",
                             names, flash=flash if f < 5 else None, banner=banner, clock="0'")
                        save()
                    done = True
        out = os.path.abspath(args.out)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS),
                        "-i", os.path.join(tmp, "%05d.png"),
                        "-vf", "scale=in_range=full:out_range=tv,format=yuv420p",
                        "-c:v", "libx264", "-crf", "20", "-preset", "slow",
                        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                        "-movflags", "+faststart", out], check=True)
        print(f"Saved {out}  ({n} frames ≈ {n / FPS:.0f}s)  score {score}")


if __name__ == "__main__":
    main()
