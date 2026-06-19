"""Rendu vidéo d'un match 1v1 — terrain vertical 9:16, deux ronds + balle.

Charge une politique PPO entraînée et la fait jouer (contre static/scripted/self),
enregistre N épisodes enchaînés dans runs/match.mp4 avec le score à l'écran.

    python render.py                          # modèle runs/ppo_foot, 4 épisodes
    python render.py --opp self --episodes 6
    python render.py --random                 # agents aléatoires (test de l'env)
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
GRASS, LINE = (28, 130, 70), (235, 245, 238)
BALLC = (250, 250, 250)
# drapeaux (bandes verticales gauche→droite) + couleur de nom lisible
FRANCE = [(0, 35, 149), (255, 255, 255), (206, 17, 38)]
SENEGAL = [(0, 135, 81), (253, 221, 52), (227, 18, 11)]
FRANCE_C, SENEGAL_C = (95, 145, 255), (50, 205, 115)


def _star(cx, cy, ro, ri, n=5, rot=-math.pi / 2):
    pts = []
    for i in range(2 * n):
        ang = rot + i * math.pi / n
        rr = ro if i % 2 == 0 else ri
        pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    return pts


def flag_circle(surf, center, r, stripes, star=False):
    """Dessine un rond rempli du drapeau (bandes verticales masquées en cercle)."""
    d = 2 * r
    tmp = pygame.Surface((d, d), pygame.SRCALPHA)
    w = d / len(stripes)
    for i, c in enumerate(stripes):
        pygame.draw.rect(tmp, c, (int(i * w), 0, int(w) + 1, d))
    mask = pygame.Surface((d, d), pygame.SRCALPHA)
    pygame.draw.circle(mask, (255, 255, 255, 255), (r, r), r)
    tmp.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
    if star:                                   # étoile verte du Sénégal
        pygame.draw.polygon(tmp, (0, 135, 81), _star(r, r, r * 0.42, r * 0.17))
    surf.blit(tmp, (center[0] - r, center[1] - r))
    pygame.draw.circle(surf, (255, 255, 255), center, r, 2)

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


def draw(surf, st, score, fonts, caption, names=("", "")):
    surf.fill((8, 22, 14))
    # pelouse rayée (tonte)
    nb = 10
    bh = FIELD_H / nb
    for i in range(nb):
        c = (34, 146, 80) if i % 2 == 0 else (26, 120, 64)
        pygame.draw.rect(surf, c, (X0, int(Y0 + i * bh), FIELD_W, int(bh) + 1))
    # moitiés teintées aux couleurs des nations (haut Sénégal, bas France)
    for col, oy in ((SENEGAL_C, Y0), (FRANCE_C, Y0 + FIELD_H // 2)):
        t = pygame.Surface((FIELD_W, FIELD_H // 2), pygame.SRCALPHA)
        t.fill((*col, 34))
        surf.blit(t, (X0, oy))
    # lignes
    pygame.draw.rect(surf, LINE, (X0, Y0, FIELD_W, FIELD_H), 4)
    pygame.draw.line(surf, LINE, (X0, Y0 + FIELD_H // 2),
                     (X0 + FIELD_W, Y0 + FIELD_H // 2), 3)
    pygame.draw.circle(surf, LINE, (X0 + FIELD_W // 2, Y0 + FIELD_H // 2), 70, 3)
    pygame.draw.circle(surf, LINE, (X0 + FIELD_W // 2, Y0 + FIELD_H // 2), 8)
    # surfaces de réparation
    bw, bz = int(FIELD_W * 0.52), int(FIELD_H * 0.11)
    pygame.draw.rect(surf, LINE, (X0 + FIELD_W // 2 - bw // 2, Y0, bw, bz), 3)
    pygame.draw.rect(surf, LINE, (X0 + FIELD_W // 2 - bw // 2, Y0 + FIELD_H - bz, bw, bz), 3)
    # buts : haut = celui du Sénégal (France attaque vers le haut), bas = France
    gw = int(E.GOAL_H / E.W * FIELD_W)
    gx = X0 + FIELD_W // 2 - gw // 2
    pygame.draw.rect(surf, SENEGAL_C, (gx, Y0 - 10, gw, 14))
    pygame.draw.rect(surf, FRANCE_C, (gx, Y0 + FIELD_H - 4, gw, 14))
    # joueurs = drapeaux
    pr = int(E.PR / E.W * FIELD_W)
    br = int(E.BR / E.W * FIELD_W)
    flag_circle(surf, to_screen(*st["p0"]), pr, FRANCE)
    flag_circle(surf, to_screen(*st["p1"]), pr, SENEGAL, star=True)
    pygame.draw.circle(surf, BALLC, to_screen(*st["ball"]), max(br, 9))
    # textes : noms colorés (p0 attaque en haut) + score (masquable)
    if score is not None:
        s = fonts["score"].render(f"{score[0]}  -  {score[1]}", True, LINE)
        surf.blit(s, (W_PX // 2 - s.get_width() // 2, 95))
    if names[0]:
        n0 = fonts["name"].render(names[0], True, FRANCE_C)
        surf.blit(n0, (X0, 50))
    if names[1]:
        n1 = fonts["name"].render(names[1], True, SENEGAL_C)
        surf.blit(n1, (X0 + FIELD_W - n1.get_width(), 50))
    if caption:
        f, y = fonts["cap"], H_PX - 150
        low = caption.lower()
        if " vs " in low:
            i = low.index(" vs ")
            parts = [(caption[:i].strip(), FRANCE_C), ("  vs  ", LINE),
                     (caption[i + 4:].strip(), SENEGAL_C)]
        else:
            parts = [(caption, LINE)]
        surfs = [f.render(t, True, c) for t, c in parts if t]
        x = W_PX // 2 - sum(s.get_width() for s in surfs) // 2
        for s in surfs:
            surf.blit(s, (x, y)); x += s.get_width()


def draw_end(surf, fonts, score, names, poss, maxspd):
    """Écran de fin : score, vainqueur, possession, vitesse de pointe."""
    surf.fill((10, 24, 16))
    center = lambda s, y: surf.blit(s, (W_PX // 2 - s.get_width() // 2, y))
    center(fonts["cap"].render("FIN DU MATCH", True, LINE), 300)
    sL = fonts["big"].render(str(score[0]), True, FRANCE_C)
    sM = fonts["big"].render("-", True, LINE)
    sR = fonts["big"].render(str(score[1]), True, SENEGAL_C)
    tot = sL.get_width() + sM.get_width() + sR.get_width() + 60
    x, y = W_PX // 2 - tot // 2, 410
    for s in (sL, sM, sR):
        surf.blit(s, (x, y)); x += s.get_width() + 30
    surf.blit(fonts["name"].render(names[0], True, FRANCE_C),
              (W_PX // 2 - 300, 640))
    nR = fonts["name"].render(names[1], True, SENEGAL_C)
    surf.blit(nR, (W_PX // 2 + 300 - nR.get_width(), 640))
    if score[0] != score[1]:
        i = 0 if score[0] > score[1] else 1
        center(fonts["cap"].render(f"{names[i]} S'IMPOSE", True, (FRANCE_C, SENEGAL_C)[i]), 770)
    else:
        center(fonts["cap"].render("EGALITE", True, LINE), 770)
    tp = (poss[0] + poss[1]) or 1
    p0 = round(100 * poss[0] / tp)
    center(fonts["stat"].render("POSSESSION", True, (170, 200, 180)), 930)
    center(fonts["stat"].render(f"{p0}%   -   {100 - p0}%", True, LINE), 985)
    center(fonts["stat"].render("VITESSE DE POINTE", True, (170, 200, 180)), 1085)
    center(fonts["stat"].render(f"{round(maxspd[0]*44)} km/h   -   {round(maxspd[1]*44)} km/h", True, LINE), 1140)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(E.__file__, "..", "runs", "ppo_foot"))
    ap.add_argument("--model1", default="", help="2e cerveau (côté 1) ; vide = self-play 1 cerveau")
    ap.add_argument("--opp", default="self", help="static|scripted|self")
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--p0", default="Mbappé", help="joueur côté 0 (attaque en haut)")
    ap.add_argument("--p1", default="Mané", help="joueur côté 1 (attaque en bas)")
    ap.add_argument("--caption", default="FRANCE  vs  SENEGAL")
    ap.add_argument("--seed0", type=int, default=10, help="seed de base des épisodes")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--out", default=os.path.join(E.__file__, "..", "runs", "match.mp4"))
    args = ap.parse_args()

    model = model1 = None
    if not args.random:
        from stable_baselines3 import PPO
        model = PPO.load(os.path.abspath(args.model), device="cpu")
        # model1 = 2e cerveau pour le côté 1 (sinon le même → self-play 1 cerveau)
        model1 = PPO.load(os.path.abspath(args.model1), device="cpu") if args.model1 else model

    environment = E.Foot1v1Env(opp_mode=("static" if args.random else args.opp), seed=7)
    if args.opp == "self" and model1 is not None:
        environment.set_opponent("self", model1)
    # stats réelles par joueur (Mbappé vs Mané) si connues
    if args.p0 in E.PLAYERS and args.p1 in E.PLAYERS:
        environment.set_stats([E.PLAYERS[args.p0], E.PLAYERS[args.p1]])

    _ascii = lambda s: (s.replace("é", "e").replace("è", "e").replace("à", "a")
                        .replace("É", "E").upper())
    names = (_ascii(args.p0), _ascii(args.p1))

    pygame.init()
    surf = pygame.Surface((W_PX, H_PX))
    fonts = {"score": pygame.font.SysFont("Arial", 96, bold=True),
             "cap": pygame.font.SysFont("Arial", 52, bold=True),
             "name": pygame.font.SysFont("Arial", 48, bold=True),
             "big": pygame.font.SysFont("Arial", 150, bold=True),
             "stat": pygame.font.SysFont("Arial", 50, bold=True),
             "huge": pygame.font.SysFont("Arial", 140, bold=True)}
    score = [0, 0]
    poss = [0, 0]
    maxspd = [0.0, 0.0]

    def save():
        nonlocal n
        pygame.image.save(surf, os.path.join(tmp, f"{n:05d}.png"))
        n += 1

    with tempfile.TemporaryDirectory() as tmp:
        n = 0
        for ep in range(args.episodes):
            obs, _ = environment.reset(seed=args.seed0 + ep)
            done = False
            while not done:
                if args.random:
                    act = environment.action_space.sample()
                else:
                    act, _ = model.predict(obs, deterministic=True)
                obs, _, term, trunc, _ = environment.step(act)
                st = environment.state()
                # stats : possession (plus proche du ballon) + vitesse de pointe
                d0 = float(np.linalg.norm(st["ball"] - st["p0"]))
                d1 = float(np.linalg.norm(st["ball"] - st["p1"]))
                poss[0 if d0 <= d1 else 1] += 1
                maxspd[0] = max(maxspd[0], float(np.linalg.norm(st["v0"])))
                maxspd[1] = max(maxspd[1], float(np.linalg.norm(st["v1"])))
                draw(surf, st, score, fonts, args.caption, names)
                save()
                if term:
                    if environment.ball[0] > E.L - E.BR - 1e-3:
                        score[0] += 1
                    else:
                        score[1] += 1
                    # arrêt sur but : on tient l'image avec "BUT !" + score à jour
                    for f in range(16):
                        draw(surf, environment.state(), score, fonts, args.caption, names)
                        if f < 5:
                            fl = pygame.Surface((W_PX, H_PX), pygame.SRCALPHA)
                            fl.fill((255, 255, 255, 150 - f * 30))
                            surf.blit(fl, (0, 0))
                        but = fonts["huge"].render("BUT !", True, (250, 220, 60))
                        surf.blit(but, (W_PX // 2 - but.get_width() // 2, int(0.42 * H_PX)))
                        save()
                done = term or trunc
        # écran de fin (score + stats), tenu ~4 s
        for _ in range(120):
            draw_end(surf, fonts, score, names, poss, maxspd)
            save()
        out = os.path.abspath(args.out)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS),
                        "-i", os.path.join(tmp, "%05d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", out], check=True)
        print(f"Saved {out}  ({n} frames ≈ {n / FPS:.0f}s)  score {score}")


if __name__ == "__main__":
    main()
