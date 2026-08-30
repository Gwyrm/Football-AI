"""Montage « L'IA joue tout le tableau final de la CdM 2026 » :
barrages → quarts (grille 2×2) → demies → finale plein écran → champion, avec un
bracket qui se remplit. Réutilise env + evo + tournament + tourney_render + studio.

    python build_tournament.py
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
from studio import music
from studio import overlays as ov
from studio import sfx as SFX

import env as E
import evo
import tournament as T
import tourney_render as TR

W, H, FPS = 1080, 1920, 30
GOLD = (255, 210, 70)
WHITE = (245, 248, 252)
BG = (10, 16, 24)
PANEL = (16, 20, 30)
TMP = "build/_tour_frames"

pygame.init()
surf = pygame.Surface((W, H))
fonts = TR.make_fonts()
subf = pygame.font.SysFont("Helvetica Neue,Helvetica,Arial", 44, bold=True)
_n = [0]
_events = []          # (frame_idx, sfx_name) -> mixés dans l'audio à la fin


def mark(name):
    _events.append((_n[0], name))


def save():
    pygame.image.save(surf, f"{TMP}/{_n[0]:05d}.png")
    _n[0] += 1


def hold(frames):
    for _ in range(frames):
        save()


def card(lines, secs=2.2):
    for _ in range(int(secs * FPS)):
        surf.fill(BG)
        y = H // 2 - 70 * len(lines)
        for txt, f, col in lines:
            s = f.render(txt, True, col)
            surf.blit(s, (W // 2 - s.get_width() // 2, y))
            y += s.get_height() + 24
        save()


def layout(n):
    if n == 1:
        w, h = 720, 1080
        return [((W - w) // 2, 430, w, h)]
    if n == 2:
        w, h = 470, 705
        mx = (W - 2 * w) // 3
        return [(mx, 540, w, h), (2 * mx + w, 540, w, h)]
    w, h = 470, 705
    mx = (W - 2 * w) // 3
    xs, ys = [mx, 2 * mx + w], [300, 300 + h + 110]
    return [(xs[k % 2], ys[k // 2], w, h) for k in range(4)]


def run_round(brain, matches, header, secs, results, big=False, caption=None,
              final_whistle=False):
    """Joue les matchs en simultané (grille) puis révèle les vainqueurs."""
    envs = [T.make_env(m["a"], m["b"], m["seed"]) for m in matches]
    rects = layout(len(matches))
    budget = max(1, int(secs * FPS))
    stride = max(1, E.MAX_STEPS // budget)
    prev = [tuple(e.score) for e in envs]
    flash = [0] * len(envs)
    duel_flash = [0] * len(envs)
    duel_col = [None] * len(envs)
    mark("whistle")
    for t in range(E.MAX_STEPS):
        for k, e in enumerate(envs):
            _, info, _ = e.step(evo.act(brain, e, 0), evo.act(brain, e, 1))
            if info.get("duel") is not None:
                winner_side, _keep = info["duel"]
                team = matches[k]["a"] if winner_side == 0 else matches[k]["b"]
                duel_col[k] = TR.META[team][1]
                duel_flash[k] = 14
            elif duel_flash[k] > 0:
                duel_flash[k] -= 1
        if t % stride:
            continue
        surf.fill(BG)
        hdr = fonts["title"].render(header, True, GOLD)
        surf.blit(hdr, (W // 2 - hdr.get_width() // 2, 150))
        for k, e in enumerate(envs):
            if tuple(e.score) != prev[k]:
                flash[k] = 10
                prev[k] = tuple(e.score)
                mark("ding")
            TR.pitch(surf, rects[k], e.state(), matches[k]["a"], matches[k]["b"],
                     e.score, fonts, big=big,
                     duel=duel_col[k] if duel_flash[k] > 0 else None)
            if flash[k] > 0:
                pygame.draw.rect(surf, GOLD, rects[k], 6)
                but = fonts["huge" if big else "name"].render("BUT !", True, GOLD)
                x, y, w, h = rects[k]
                surf.blit(but, (x + w // 2 - but.get_width() // 2,
                                y + h // 2 - but.get_height() // 2))
                flash[k] -= 1
        if caption:
            ov.subtitle(surf, subf, caption, WHITE, GOLD, PANEL, bottom_margin=170)
        save()
    if final_whistle:
        mark("whistle_long")
    # révélation des vainqueurs (case gelée + bandeau)
    for _ in range(int(1.6 * FPS)):
        surf.fill(BG)
        hdr = fonts["title"].render(header, True, GOLD)
        surf.blit(hdr, (W // 2 - hdr.get_width() // 2, 150))
        for k, e in enumerate(envs):
            TR.pitch(surf, rects[k], e.state(), matches[k]["a"], matches[k]["b"],
                     e.score, fonts, big=big)
            r = results[k]
            note = f"→ {T.FR[r['win']]}"
            if r["tab"]:
                note += f"  (t.a.b. {r['tab'][0]}-{r['tab'][1]})"
            s = fonts["name"].render(note, True, GOLD)
            x, y, w, h = rects[k]
            surf.blit(s, (x + w // 2 - s.get_width() // 2, y + h + 8))
        save()
    return envs


# ------------------------------------------------------------ bracket
def _chip(code, col, cx, cy, cw, ch, on=True):
    r = pygame.Rect(cx - cw // 2, cy - ch // 2, cw, ch)
    pygame.draw.rect(surf, (30, 40, 54) if on else (20, 26, 36), r, border_radius=8)
    pygame.draw.rect(surf, col if on else (60, 70, 84), r, 3, border_radius=8)
    s = fonts["small"].render(code, True, WHITE if on else (110, 120, 134))
    surf.blit(s, (cx - s.get_width() // 2, cy - s.get_height() // 2))


def draw_bracket(R, upto, secs=2.6):
    qf_teams = [tm for m in R["qf"] for tm in (m["a"], m["b"])]
    qfw = [m["win"] for m in R["qf"]]
    sfw = [m["win"] for m in R["sf"]]
    champ = R["champion"]
    rows_y = [320, 640, 940, 1280]
    code = lambda tm: TR.META[tm][0]
    col = lambda tm: TR.META[tm][1]
    mark("whoosh")
    for _ in range(int(secs * FPS)):
        surf.fill(BG)
        t = fonts["name"].render("LE TABLEAU", True, GOLD)
        surf.blit(t, (W // 2 - t.get_width() // 2, 150))
        # connecteurs
        def cx(n, i):
            return int(W * (i + 0.5) / n)
        for i in range(4):                       # QF -> demies
            if upto >= 1:
                pygame.draw.line(surf, (70, 80, 96), (cx(8, 2 * i), rows_y[0]),
                                 (cx(4, i), rows_y[1]), 2)
                pygame.draw.line(surf, (70, 80, 96), (cx(8, 2 * i + 1), rows_y[0]),
                                 (cx(4, i), rows_y[1]), 2)
        for i in range(2):
            if upto >= 2:
                pygame.draw.line(surf, (70, 80, 96), (cx(4, 2 * i), rows_y[1]),
                                 (cx(2, i), rows_y[2]), 2)
                pygame.draw.line(surf, (70, 80, 96), (cx(4, 2 * i + 1), rows_y[1]),
                                 (cx(2, i), rows_y[2]), 2)
        if upto >= 3:
            for i in range(2):
                pygame.draw.line(surf, (70, 80, 96), (cx(2, i), rows_y[2]),
                                 (cx(1, 0), rows_y[3]), 2)
        for i, tm in enumerate(qf_teams):        # 8 quarts
            _chip(code(tm), col(tm), cx(8, i), rows_y[0], 118, 56)
        for i in range(4):                       # 4 demies
            _chip(code(qfw[i]) if upto >= 1 else "?", col(qfw[i]) if upto >= 1 else (80, 80, 80),
                  cx(4, i), rows_y[1], 200, 60, on=upto >= 1)
        for i in range(2):                       # 2 finalistes
            _chip(code(sfw[i]) if upto >= 2 else "?", col(sfw[i]) if upto >= 2 else (80, 80, 80),
                  cx(2, i), rows_y[2], 240, 66, on=upto >= 2)
        if upto >= 3:                            # champion
            _chip(code(champ), col(champ), cx(1, 0), rows_y[3], 300, 84)
            c = fonts["name"].render("🏆", True, GOLD)
        save()


def trophy(cx, cy, s):
    gold, dark = (242, 202, 72), (205, 165, 45)
    hw = max(6, int(s * 0.09))
    # anses (arcs) de part et d'autre de la coupe
    for side in (-1, 1):
        rx = cx + side * int(s * 0.62) - int(s * 0.25)
        pygame.draw.arc(surf, dark, (rx, cy - int(s * 0.55), int(s * 0.5), int(s * 0.7)),
                        1.57, 4.71, hw)
    # coupe : rebord + corps qui se resserre + fond arrondi
    pygame.draw.ellipse(surf, gold, (cx - int(s * 0.62), cy - int(s * 0.72),
                                     int(s * 1.24), int(s * 0.32)))
    pygame.draw.polygon(surf, gold, [(cx - int(s * 0.58), cy - int(s * 0.56)),
                                     (cx + int(s * 0.58), cy - int(s * 0.56)),
                                     (cx + int(s * 0.3), cy + int(s * 0.3)),
                                     (cx - int(s * 0.3), cy + int(s * 0.3))])
    pygame.draw.ellipse(surf, gold, (cx - int(s * 0.3), cy + int(s * 0.16),
                                     int(s * 0.6), int(s * 0.3)))
    # pied + socle
    pygame.draw.rect(surf, gold, (cx - int(s * 0.11), cy + int(s * 0.36),
                                  int(s * 0.22), int(s * 0.4)))
    pygame.draw.rect(surf, gold, (cx - int(s * 0.42), cy + int(s * 0.74),
                                  int(s * 0.84), int(s * 0.2)), border_radius=6)


def champion_beat(R, secs=4.0):
    champ = R["champion"]
    code, col = TR.META[champ]
    fin = R["final"]
    for _ in range(int(secs * FPS)):
        surf.fill(BG)
        t = fonts["name"].render("CHAMPION DU MONDE (selon l'IA)", True, GOLD)
        surf.blit(t, (W // 2 - t.get_width() // 2, 430))
        trophy(W // 2, 720, 150)
        nm = fonts["title"].render(T.FR[champ], True, col if sum(col) > 260 else WHITE)
        surf.blit(nm, (W // 2 - nm.get_width() // 2, 980))
        sc = f"Finale : {T.FR[fin['a']]} {fin['ga']}-{fin['gb']} {T.FR[fin['b']]}"
        if fin["tab"]:
            sc += f" (t.a.b. {fin['tab'][0]}-{fin['tab'][1]})"
        s = fonts["cell"].render(sc, True, WHITE)
        surf.blit(s, (W // 2 - s.get_width() // 2, 1120))
        s2 = fonts["cell"].render("Et le vrai tournoi ? Ton pronostic en commentaire.", True, (200, 210, 225))
        surf.blit(s2, (W // 2 - s2.get_width() // 2, 1200))
        save()


BASE = 44         # seed du scénario (France bat le Maroc aux t.a.b. en QF, puis la Belgique,
                  # puis gagne la finale 4-3 face à l'Argentine en temps réglementaire)


def cold_open(brain, R, secs=1.8):
    """Cold open : on montre le résultat choc AVANT d'expliquer comment on y arrive."""
    final = R["final"]
    m = T.make_env(final["a"], final["b"], final["seed"])
    for _ in range(150):
        m.step(evo.act(brain, m, 0), evo.act(brain, m, 1))
    rect = (W // 2 - 360, 460, 720, 1080)
    n = int(secs * FPS)
    prev_score = tuple(m.score)
    for i in range(n):
        m.step(evo.act(brain, m, 0), evo.act(brain, m, 1))    # le match continue de vivre
        if tuple(m.score) != prev_score:
            prev_score = tuple(m.score)
            mark("ding")
        surf.fill(BG)
        lab = fonts["name"].render("FINALE DE LA COUPE DU MONDE", True, GOLD)
        surf.blit(lab, (W // 2 - lab.get_width() // 2, 300))
        TR.pitch(surf, rect, m.state(), final["a"], final["b"], m.score, fonts, big=True)
        if i > n * 0.5:
            pygame.draw.rect(surf, GOLD, rect, 8)
        save()
    mark("whoosh")
    for _ in range(int(1.3 * FPS)):
        surf.fill(BG)
        lab = fonts["name"].render("FINALE DE LA COUPE DU MONDE", True, GOLD)
        surf.blit(lab, (W // 2 - lab.get_width() // 2, 680))
        s = fonts["title"].render(f"{T.FR[final['a']]} {final['ga']}-{final['gb']} {T.FR[final['b']]}",
                                  True, WHITE)
        sx = W // 2 - s.get_width() // 2
        surf.blit(s, (sx, 780))
        fw, fh = 64, 44
        TR.flag_icon(surf, final["a"], (sx - fw - 22, 780 + s.get_height() // 2 - fh // 2), (fw, fh))
        TR.flag_icon(surf, final["b"], (sx + s.get_width() + 22, 780 + s.get_height() // 2 - fh // 2), (fw, fh))
        if final["tab"]:
            s2 = fonts["name"].render(f"TIRS AU BUT  {final['tab'][0]}-{final['tab'][1]}", True, GOLD)
            surf.blit(s2, (W // 2 - s2.get_width() // 2, 890))
        save()


def main():
    os.makedirs(TMP, exist_ok=True)
    brain = evo.Genome.unpack(pickle.load(open("runs/champions.pkl", "rb"))[-1])
    R = T.simulate(brain, seed=BASE)

    cold_open(brain, R)
    card([("8 NATIONS.", fonts["title"], WHITE),
          ("1 SEUL CERVEAU.", fonts["title"], GOLD),
          ("Voici comment on y arrive.", fonts["cell"], (200, 210, 225))], secs=1.8)

    draw_bracket(R, upto=0, secs=2.2)

    run_round(brain, [dict(a="France", b="Morocco", seed=BASE + 1),
                      dict(a="Spain", b="Belgium", seed=BASE + 2),
                      dict(a="Norway", b="England", seed=BASE + 3),
                      dict(a="Argentina", b="Switzerland", seed=BASE + 4)],
              "QUARTS", 5.2, R["qf"],
              caption="Et la France retrouve le Maroc... la revanche de 2022.")

    draw_bracket(R, upto=1, secs=2.2)

    w = [m["win"] for m in R["qf"]]
    run_round(brain, [dict(a=w[0], b=w[1], seed=BASE + 5),
                      dict(a=w[2], b=w[3], seed=BASE + 6)], "DEMI-FINALES", 4.2, R["sf"],
              caption="Plus que deux marches avant la finale.")

    draw_bracket(R, upto=2, secs=2.0)

    fw = [m["win"] for m in R["sf"]]
    card([("LA FINALE", fonts["title"], GOLD),
          (f"{T.FR[fw[0]]}  -  {T.FR[fw[1]]}", fonts["name"], WHITE)], secs=1.5)
    run_round(brain, [dict(a=fw[0], b=fw[1], seed=BASE + 7)], "FINALE", 5.5, [R["final"]],
              big=True, caption="Le titre se joue ici.", final_whistle=True)

    draw_bracket(R, upto=3, secs=2.2)
    champion_beat(R, secs=3.5)

    # audio + encode : musique + sifflets/but mixés aux timecodes des événements
    sr = 44100
    dur = _n[0] / FPS
    bed = np.asarray(music.make(dur + 1, sr, seed=6, transpose=0), dtype=np.float32)
    bed = bed / (np.max(np.abs(bed)) + 1e-9) * 0.42
    for frame_idx, name in _events:
        clip = np.asarray(SFX.render(name, sr), dtype=np.float32)
        pos = int(frame_idx / FPS * sr)
        end = min(len(bed), pos + len(clip))
        if end > pos:
            bed[pos:end] += clip[:end - pos]
    bed = np.clip(bed, -1, 1)
    with wave.open("build/_tour_music.wav", "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
        wf.writeframes((bed * 32767).astype("<i2").tobytes())
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS),
                    "-i", f"{TMP}/%05d.png", "-i", "build/_tour_music.wav",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-shortest", "build/ep5_tournament.mp4"], check=True)
    print(f"tournoi -> build/ep5_tournament.mp4 ({dur:.0f}s)")


if __name__ == "__main__":
    main()
