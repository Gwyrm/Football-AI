"""Montage de l'épisode 5 (aperçu visuel, sans voix off) : l'IA apprend le foot
par neuroévolution, du chaos (gen 1) à la maîtrise (gen finale), avec un clin
d'œil au vrai France-Maroc. Réutilise le rendu `render.py` + la lib `studio`
(overlays, musique).

    python build.py
"""
from __future__ import annotations

import os
import pickle
import subprocess
import sys
import wave

import numpy as np
import pygame

sys.path.insert(0, os.path.expanduser("~/Projets/videos/tiktok-ia-playbook"))
from studio import overlays as ov
from studio import music

import env as E
import render as R
import evo

W, H, FPS = R.W_PX, R.H_PX, R.FPS
WHITE = (245, 248, 252)
ACCENT = (255, 210, 70)
PANEL = (16, 20, 30)
BLEU = (60, 110, 240)
TMP = "build/_ep5_frames"

pygame.init()
surf = pygame.Surface((W, H))
fonts = R.make_fonts()
subf = pygame.font.SysFont("Helvetica Neue,Helvetica,Arial", 52, bold=True)
titf = pygame.font.SysFont("Helvetica Neue,Helvetica,Arial", 72, bold=True)
_n = [0]


def save():
    pygame.image.save(surf, f"{TMP}/{_n[0]:05d}.png")
    _n[0] += 1


def frame(env, sub=None, chip=None, flash=0):
    R.draw(surf, env.state(), fonts, caption="", score=env.score,
           names=("FRANCE", "MAROC"))
    if chip:
        ov.chip(surf, fonts["name"], chip, 90, 178, WHITE, (150, 60, 210),
                radius=10, pad=14)
    if flash > 0:
        fl = pygame.Surface((W, H), pygame.SRCALPHA)
        fl.fill((255, 255, 255, flash))
        surf.blit(fl, (0, 0))
        but = fonts["huge"].render("BUT !", True, ACCENT)
        surf.blit(but, (W // 2 - but.get_width() // 2, int(0.42 * H)))
    if sub:
        ov.subtitle(surf, subf, sub, WHITE, ACCENT, PANEL, bottom_margin=250)
    save()


def act(brain, env, side):
    return evo.act(brain, env, side)


def scout(b0, b1, side, seeds, horizon=150):
    """Trouve un seed où `side` marque en moins de `horizon` pas."""
    for s in seeds:
        env = E.MatchEnv(seed=s)
        env.reset(kickoff=side)
        for t in range(horizon):
            _, info, done = env.step(act(b0, env, 0), act(b1, env, 1))
            gi = info["goal"]
            if gi and gi.get("scorer") == side:
                return s, t
            if done:
                break
    return None


def play_scored(b0, b1, side, seed, goal_t, sub, chip=None):
    env = E.MatchEnv(seed=seed)
    env.reset(kickoff=side)
    for t in range(goal_t + 1):
        _, info, done = env.step(act(b0, env, 0), act(b1, env, 1))
        frame(env, sub=sub, chip=chip)
        if info["goal"] and info["goal"].get("scorer") == side:
            for f in range(16):
                frame(env, sub="BUT !", flash=max(0, 150 - f * 30), chip=chip)
            return


def play(b0, b1, nframes, sub=None, chip=None, seed=7, kickoff=None):
    env = E.MatchEnv(seed=seed)
    env.reset(kickoff=kickoff)
    for t in range(nframes):
        _, info, done = env.step(act(b0, env, 0), act(b1, env, 1))
        gi = info["goal"]
        fl = 120 if (gi and gi.get("scorer") is not None) else 0
        frame(env, sub=sub, chip=chip, flash=fl)


def card(lines, secs=2.2):
    """Carte plein écran (titre / CTA)."""
    for _ in range(int(secs * FPS)):
        surf.fill((10, 16, 24))
        y = H // 2 - 120
        for txt, f, col in lines:
            s = f.render(txt, True, col)
            surf.blit(s, (W // 2 - s.get_width() // 2, y))
            y += s.get_height() + 26
        save()


def main():
    os.makedirs(TMP, exist_ok=True)
    with open("runs/champions.pkl", "rb") as f:
        packed = pickle.load(f)
    champs = [evo.Genome.unpack(d) for d in packed]
    early = champs[min(1, len(champs) - 1)]
    final = champs[-1]
    G = len(champs)

    # 1) HOOK — un but du champion final (France)
    hit = scout(final, final, 0, range(200, 400)) or (7, 120)
    card([("UNE IA APPREND", titf, WHITE),
          ("LE FOOT", titf, ACCENT),
          ("France  -  Maroc", fonts["name"], BLEU)], secs=1.8)
    play_scored(final, final, 0, hit[0], hit[1],
                sub="Voilà où elle en est arrivée.")

    # 2) LES RÈGLES en accéléré (captions tournantes)
    play(final, final, 60, sub="Le porteur dribble, le ballon lui colle au pied.")
    play(final, final, 60, sub="Un duel ? Les stats tranchent — 50-50 à style égal.", seed=11)
    play(final, final, 60, sub="Il tire… le gardien plonge à gauche, à droite.", seed=15)

    # 3) GÉNÉRATION 1 — le chaos
    card([("GÉNÉRATION 1", titf, WHITE), ("le chaos", fonts["name"], ACCENT)], secs=1.4)
    play(early, early, 150, sub="Au début, elle court n'importe où.",
         chip="GÉN 1", seed=3)

    # 4) L'ÉVOLUTION — génération par génération
    card([("ELLE APPREND", titf, WHITE),
          ("génération après génération", fonts["name"], ACCENT)], secs=1.4)
    for g in sorted(set([G // 4, G // 2, 3 * G // 4, G - 1])):
        play(champs[g], champs[g], 45, chip=f"GÉN {g + 1}",
             sub=None, seed=5 + g)

    # 5) GÉNÉRATION finale — la maîtrise
    hit2 = scout(final, final, 0, range(50, 200)) or (7, 120)
    card([(f"GÉNÉRATION {G}", titf, WHITE), ("la maîtrise", fonts["name"], ACCENT)], secs=1.4)
    play_scored(final, final, 0, hit2[0], hit2[1],
                sub="Elle va chercher, protège, élimine, marque.", chip=f"GÉN {G}")

    # 6) CLIN D'ŒIL — le vrai match
    card([("ET JEUDI…", titf, ACCENT),
          ("le vrai France - Maroc", fonts["name"], WHITE),
          ("Ton pronostic en commentaire ?", subf, (200, 210, 225))], secs=3.0)

    # --- audio + encodage ---
    sr = 44100
    dur = _n[0] / FPS
    bed = np.asarray(music.make(dur + 1, sr, seed=4, transpose=0), dtype=np.float32)
    bed = np.clip(bed / (np.max(np.abs(bed)) + 1e-9) * 0.5, -1, 1)
    with wave.open("build/_ep5_music.wav", "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((bed * 32767).astype("<i2").tobytes())
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS),
                    "-i", f"{TMP}/%05d.png", "-i", "build/_ep5_music.wav",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-shortest", "build/ep5_preview.mp4"], check=True)
    print(f"preview -> build/ep5_preview.mp4 ({dur:.0f}s)")


if __name__ == "__main__":
    main()
