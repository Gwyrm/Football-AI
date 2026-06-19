"""Rendu vidéo du match 2v2 à rôles — terrain vertical 9:16, 4 joueurs + balle.

Dessine deux attaquants (gros ronds-drapeaux) et deux gardiens (ronds-drapeaux à
anneau doré, scotchés à leur ligne) + la balle, avec score, noms, BUT ! / ARRÊT !.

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

import env as E

W_PX, H_PX, FPS = 1080, 1920, 30
LINE = (235, 245, 238)
BALLC = (250, 250, 250)
# drapeaux : France bandes VERTICALES bleu/blanc/rouge ; Irak bandes HORIZONTALES
# rouge/blanc/noir (+ takbir vert stylisé). Couleurs de nom lisibles sur pelouse.
FRANCE = [(0, 35, 149), (255, 255, 255), (206, 17, 38)]
IRAQ = [(206, 17, 38), (255, 255, 255), (20, 20, 20)]
IRAQ_GREEN = (0, 122, 61)
FRANCE_C, IRAQ_C = (95, 145, 255), (240, 95, 95)
GOLD = (250, 210, 70)

MX = 90
FIELD_W = W_PX - 2 * MX
FIELD_H = int(FIELD_W * (E.L / E.W))
Y0 = (H_PX - FIELD_H) // 2
X0 = MX

IMPACT = "/System/Library/Fonts/Supplemental/Impact.ttf"
ARIALB = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


def make_fonts():
    """Impact (gros titres percutants) + Arial Bold (sous-textes), accents OK."""
    imp = lambda s: pygame.font.Font(IMPACT, s)
    ari = lambda s: pygame.font.Font(ARIALB, s)
    return {"score": imp(120), "cap": ari(52), "name": ari(50), "stat": ari(50),
            "huge": imp(170), "title": imp(150), "title_vs": imp(80), "small": ari(40)}


def to_screen(px, py):
    sx = X0 + (py / E.W) * FIELD_W
    sy = Y0 + (1 - px / E.L) * FIELD_H        # px=L (attaque France) → en haut
    return int(sx), int(sy)


def _star(cx, cy, ro, ri, n=5, rot=-math.pi / 2):
    pts = []
    for i in range(2 * n):
        ang = rot + i * math.pi / n
        rr = ro if i % 2 == 0 else ri
        pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    return pts


def flag_circle(surf, center, r, stripes, orient="v", takbir=False, ring=None):
    """Rond rempli d'un drapeau (bandes verticales 'v' ou horizontales 'h')."""
    d = 2 * r
    tmp = pygame.Surface((d, d), pygame.SRCALPHA)
    w = d / len(stripes)
    for i, c in enumerate(stripes):
        if orient == "v":
            pygame.draw.rect(tmp, c, (int(i * w), 0, int(w) + 1, d))
        else:
            pygame.draw.rect(tmp, c, (0, int(i * w), d, int(w) + 1))
    if takbir:                                 # 3 traits verts ~ "الله أكبر" sur la bande blanche
        for k in range(3):
            x = int(d * (0.30 + 0.20 * k))
            pygame.draw.line(tmp, IRAQ_GREEN, (x, int(d * 0.46)), (x, int(d * 0.54)), 2)
    mask = pygame.Surface((d, d), pygame.SRCALPHA)
    pygame.draw.circle(mask, (255, 255, 255, 255), (r, r), r)
    tmp.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
    surf.blit(tmp, (center[0] - r, center[1] - r))
    pygame.draw.circle(surf, ring or (255, 255, 255), center, r, 4 if ring else 2)


def draw(surf, st, score, fonts, caption="", names=("", ""), flash=None, banner=None,
         ghosts=None):
    surf.fill((8, 22, 14))
    nb = 10
    bh = FIELD_H / nb
    for i in range(nb):
        c = (34, 146, 80) if i % 2 == 0 else (26, 120, 64)
        pygame.draw.rect(surf, c, (X0, int(Y0 + i * bh), FIELD_W, int(bh) + 1))
    for col, oy in ((IRAQ_C, Y0), (FRANCE_C, Y0 + FIELD_H // 2)):   # haut Irak, bas France
        t = pygame.Surface((FIELD_W, FIELD_H // 2), pygame.SRCALPHA)
        t.fill((*col, 30)); surf.blit(t, (X0, oy))
    pygame.draw.rect(surf, LINE, (X0, Y0, FIELD_W, FIELD_H), 4)
    pygame.draw.line(surf, LINE, (X0, Y0 + FIELD_H // 2), (X0 + FIELD_W, Y0 + FIELD_H // 2), 3)
    pygame.draw.circle(surf, LINE, (X0 + FIELD_W // 2, Y0 + FIELD_H // 2), 70, 3)
    pygame.draw.circle(surf, LINE, (X0 + FIELD_W // 2, Y0 + FIELD_H // 2), 8)
    bw, bz = int(FIELD_W * 0.52), int(FIELD_H * 0.11)
    pygame.draw.rect(surf, LINE, (X0 + FIELD_W // 2 - bw // 2, Y0, bw, bz), 3)
    pygame.draw.rect(surf, LINE, (X0 + FIELD_W // 2 - bw // 2, Y0 + FIELD_H - bz, bw, bz), 3)
    gw = int(E.GOAL_H / E.W * FIELD_W)
    gx = X0 + FIELD_W // 2 - gw // 2
    pygame.draw.rect(surf, IRAQ_C, (gx, Y0 - 10, gw, 14))          # but du haut = Irak
    pygame.draw.rect(surf, FRANCE_C, (gx, Y0 + FIELD_H - 4, gw, 14))   # but du bas = France
    pr = int(E.PR / E.W * FIELD_W)
    br = int(E.BR / E.W * FIELD_W)
    # zone d'allonge des gardiens (cercle ténu = ce qu'ils couvrent)
    for side, stats in ((0, "Maignan"), (1, "Hassan")):
        _, reach, _, _ = E.gk_stats_to_physics(*E.KEEPERS[stats])
        rr = int(reach / E.W * FIELD_W)
        gpos = to_screen(*st[f"gk{side}"])
        ring = pygame.Surface((rr * 2 + 4, rr * 2 + 4), pygame.SRCALPHA)
        pygame.draw.circle(ring, (*GOLD, 45), (rr + 2, rr + 2), rr)
        surf.blit(ring, (gpos[0] - rr - 2, gpos[1] - rr - 2))
    # joueurs
    flag_circle(surf, to_screen(*st["p0"]), pr, FRANCE, orient="v")
    flag_circle(surf, to_screen(*st["p1"]), pr, IRAQ, orient="h", takbir=True)
    flag_circle(surf, to_screen(*st["gk0"]), int(pr * 0.70), FRANCE, orient="v", ring=GOLD)
    flag_circle(surf, to_screen(*st["gk1"]), int(pr * 0.70), IRAQ, orient="h", takbir=True, ring=GOLD)
    if ghosts:                                 # traînée de balle (effet vitesse)
        for i, gb in enumerate(ghosts):
            a = int(150 * (i + 1) / (len(ghosts) + 1))
            rr = max(int(br * (0.5 + 0.5 * (i + 1) / len(ghosts))), 5)
            g = pygame.Surface((rr * 2, rr * 2), pygame.SRCALPHA)
            pygame.draw.circle(g, (255, 255, 255, a), (rr, rr), rr)
            cx, cy = to_screen(*gb)
            surf.blit(g, (cx - rr, cy - rr))
    pygame.draw.circle(surf, BALLC, to_screen(*st["ball"]), max(br, 9))
    if score is not None:
        s = fonts["score"].render(f"{score[0]}  -  {score[1]}", True, LINE)
        surf.blit(s, (W_PX // 2 - s.get_width() // 2, 95))
    if names[0]:
        surf.blit(fonts["name"].render(names[0], True, FRANCE_C), (X0, 50))
    if names[1]:
        n1 = fonts["name"].render(names[1], True, IRAQ_C)
        surf.blit(n1, (X0 + FIELD_W - n1.get_width(), 50))
    if flash:                                  # voile blanc bref (but) ou doré (arrêt)
        fl = pygame.Surface((W_PX, H_PX), pygame.SRCALPHA); fl.fill(flash); surf.blit(fl, (0, 0))
    if banner:
        txt, col = banner
        b = fonts["huge"].render(txt, True, col)
        surf.blit(b, (W_PX // 2 - b.get_width() // 2, int(0.40 * H_PX)))
    if caption:
        c = fonts["cap"].render(caption, True, LINE)
        if c.get_width() > W_PX - 80:               # auto-shrink : jamais de débordement
            sz = max(30, int(52 * (W_PX - 80) / c.get_width()))
            c = pygame.font.Font(ARIALB, sz).render(caption, True, LINE)
        surf.blit(c, (W_PX // 2 - c.get_width() // 2, H_PX - 150))


def draw_keeper_dive(surf, gk_center, ball_center, r, stripes, orient="v", takbir=False, prog=0.0):
    """Effet de plongeon : le gardien se jette de sa ligne vers la balle + éclat doré."""
    for i in range(4):                          # traînée du plongeon (ligne → balle)
        f = (i + 1) / 5
        x = int(gk_center[0] + (ball_center[0] - gk_center[0]) * f)
        y = int(gk_center[1] + (ball_center[1] - gk_center[1]) * f)
        ghost = pygame.Surface((2 * r + 2, 2 * r + 2), pygame.SRCALPHA)
        pygame.draw.circle(ghost, (*GOLD, 55), (r + 1, r + 1), int(r * (0.6 + 0.4 * f)))
        surf.blit(ghost, (x - r, y - r))
    flag_circle(surf, ball_center, int(r * 1.15), stripes, orient=orient, takbir=takbir, ring=GOLD)
    rr = int(r * (1.6 + prog * 2.2))            # éclat d'impact qui s'étend
    burst = pygame.Surface((2 * rr + 4, 2 * rr + 4), pygame.SRCALPHA)
    pygame.draw.circle(burst, (*GOLD, max(0, int(170 * (1 - prog)))), (rr + 2, rr + 2), rr, 5)
    surf.blit(burst, (ball_center[0] - rr - 2, ball_center[1] - rr - 2))


def draw_end(surf, fonts, score, names, saves, poss, vmax):
    """Carte finale : score, vainqueur, arrêts par gardien, possession, vitesse."""
    surf.fill((10, 24, 16))
    center = lambda s, y: surf.blit(s, (W_PX // 2 - s.get_width() // 2, y))
    center(fonts["cap"].render("FIN DU MATCH", True, LINE), 250)
    sL = fonts["huge"].render(str(score[0]), True, FRANCE_C)
    sM = fonts["huge"].render("-", True, LINE)
    sR = fonts["huge"].render(str(score[1]), True, IRAQ_C)
    tot = sL.get_width() + sM.get_width() + sR.get_width() + 60
    x, y = W_PX // 2 - tot // 2, 350
    for s in (sL, sM, sR):
        surf.blit(s, (x, y)); x += s.get_width() + 30
    surf.blit(fonts["name"].render(names[0], True, FRANCE_C), (W_PX // 2 - 320, 590))
    nR = fonts["name"].render(names[1], True, IRAQ_C)
    surf.blit(nR, (W_PX // 2 + 320 - nR.get_width(), 590))
    if score[0] != score[1]:
        i = 0 if score[0] > score[1] else 1
        center(fonts["cap"].render(f"{names[i]} S'IMPOSE", True, (FRANCE_C, IRAQ_C)[i]), 720)
    else:
        center(fonts["cap"].render("MATCH NUL", True, LINE), 720)
    rows = [("ARRÊTS", f"{sum(saves[0])}   -   {sum(saves[1])}"),
            ("VITESSE DE POINTE", f"{round(vmax[0]*44)} km/h   -   {round(vmax[1]*44)} km/h")]
    yy = 900
    for label, val in rows:
        center(fonts["small"].render(label, True, (170, 200, 180)), yy)
        center(fonts["stat"].render(val, True, LINE), yy + 55); yy += 170


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="agents scriptés (chase/track)")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "runs", "smoke_match.mp4"))
    args = ap.parse_args()

    A = [E.ATTACKERS["Mbappé"], E.ATTACKERS["Al Hamadi"]]
    K = [E.KEEPERS["Maignan"], E.KEEPERS["Hassan"]]
    env = E.MatchEnv(learn="att", learn_side=0, seed=7, att_stats=A, gk_stats=K)
    for sd in (0, 1):
        env.set_policy("gk", sd, "track")
    env.set_policy("att", 1, "chase")          # l'attaquant adverse joue aussi

    pygame.init()
    surf = pygame.Surface((W_PX, H_PX))
    fonts = make_fonts()
    names = ("Mbappé", "Al Hamadi")
    score = [0, 0]

    def chase(side):                           # attaquant scripté côté `side`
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
                draw(surf, env.state(), score, fonts, "SMOKE TEST  —  FRANCE vs IRAK", names)
                save()
                if term or trunc:
                    # classer l'issue pour l'overlay
                    if env.ball[0] > E.L - E.BR - 1e-3:
                        score[0] += 1; banner = ("BUT !", GOLD); flash = (255, 255, 255, 150)
                    elif env.ball[0] < E.BR + 1e-3:
                        score[1] += 1; banner = ("BUT !", GOLD); flash = (255, 255, 255, 150)
                    elif trunc:
                        banner = None; flash = None
                    else:
                        banner = ("ARRET !", GOLD); flash = (250, 210, 70, 90)
                    for f in range(14):
                        draw(surf, env.state(), score, fonts, "SMOKE TEST  —  FRANCE vs IRAK",
                             names, flash=flash if f < 5 else None, banner=banner)
                        save()
                    done = True
        out = os.path.abspath(args.out)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS),
                        "-i", os.path.join(tmp, "%05d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", out], check=True)
        print(f"Saved {out}  ({n} frames ≈ {n / FPS:.0f}s)  score {score}")


if __name__ == "__main__":
    main()
