"""Montage du Short 5v5 (Football-AI ep3) via la lib `studio`.

Storyboard : hook → vrai foot (11v11 Metrica) → problème (bouchon) → recette
→ résultat → CTA. Frames de gameplay rendues ici, habillage/voix/musique/export
par studio. Voix off requise dans runs_team/voice_5v5/ (voir voiceover5v5.py).

    python build5v5.py
-> runs/final_5v5_tiktok.mp4 + runs/final_5v5_youtube_shorts.mp4 (+ metadata json)
"""
from __future__ import annotations

import os
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import sys as _sys
import tempfile
import wave

import numpy as np
import pygame
from stable_baselines3 import PPO

_sys.path.insert(0, os.path.expanduser("~/Projets/videos/tiktok-ia-playbook"))
import studio  # noqa: F401
from studio import music, overlays as O, scene
from studio.montage import Montage
from studio.captions import by_words, current

from env import L, W, GOAL_H
from team_env import TeamEnv, SQUADS
from analyze_tracking import read_metrica_tracking, player_columns, DATA_DIR

FPS, WPX, HPX = 30, 1080, 1920
MATCH_SEC = 21.0                  # match CONTINU de bout en bout (coup d'envoi → 90', plusieurs buts)
GOAL_HOLD = 13                    # frames de pause sur le but (pour le VOIR) avant l'engagement
REPLAY_LEN, SLOMO = 22, 3         # RALENTI après but : rejouer les 22 dernières frames, chacune ×3
HERE = os.path.dirname(__file__)
RUNS = os.path.join(HERE, "runs_team")
VOICE = os.path.join(RUNS, "voice_5v5")
OUT = os.path.join(HERE, "runs")

FRA, NOR, GKC, BALLC = (46, 92, 216), (210, 52, 60), (245, 205, 70), (250, 250, 248)
PANEL, LINEC, ACC = (10, 14, 20), (228, 238, 232), (250, 210, 70)
PITCH_TOP, PITCH_H = 250, 1380

CAPTIONS = {
    "hook":     ["Peut-on apprendre le foot en équipe", "à des IA ?"],
    "reel":     ["Le but : de vrais joueurs", "qui se placent et se passent le ballon."],
    "probleme": ["Toutes au même endroit sur le ballon", "= le « bouchon »."],
    "recette":  ["J'ai mesuré le vrai mouvement,", "puis un rôle et une zone par IA."],
    "match":    ["Elles tiennent une formation.", "France-Norvège, Mbappé vs Haaland."],
    "cta":      ["Un vrai jeu de passes ?", "Ça, c'est un sacré défi."],
}
ORDER = ["hook", "reel", "probleme", "recette", "match", "cta", "fin"]


def wav_sec(name):
    with wave.open(os.path.join(VOICE, name + ".wav")) as w:
        return w.getnframes() / w.getframerate()


def ensure_duration(name, sec):
    """Allonge un wav de voix avec du silence jusqu'à `sec` (idempotent) — beat plus long que la voix."""
    p = os.path.join(VOICE, name + ".wav")
    with wave.open(p, "rb") as r:
        params = r.getparams()
        data = r.readframes(r.getnframes())
    if params.nframes / params.framerate >= sec - 0.05:
        return
    add = int(sec * params.framerate) - params.nframes
    with wave.open(p, "wb") as w:
        w.setparams(params)
        w.writeframes(data + b"\x00" * (add * params.sampwidth * params.nchannels))


# ----------------------------------------------------------------- rendu
def pitch_rect(Lx, Wy):
    w = int(PITCH_H * Wy / Lx)
    return pygame.Rect((WPX - w) // 2, PITCH_TOP, w, PITCH_H)


def to_screen(p, Lx, Wy, rect):
    return (rect.x + float(p[1]) / Wy * rect.w, rect.y + float(p[0]) / Lx * rect.h)


def draw_pitch(surf, rect, mouth_frac):
    seg_h = rect.h // 12
    for i in range(12):
        c = (28, 115, 52) if i % 2 == 0 else (33, 125, 58)
        pygame.draw.rect(surf, c, (rect.x, rect.y + i * seg_h, rect.w, seg_h + 1))
    pygame.draw.rect(surf, LINEC, rect, 3)
    pygame.draw.line(surf, LINEC, (rect.x, rect.y + rect.h // 2),
                     (rect.x + rect.w, rect.y + rect.h // 2), 2)
    pygame.draw.circle(surf, LINEC, (rect.x + rect.w // 2, rect.y + rect.h // 2),
                       int(rect.w * 0.16), 2)
    gw = mouth_frac * rect.w
    for gy in (rect.y, rect.y + rect.h):
        pygame.draw.line(surf, LINEC, (rect.x + rect.w / 2 - gw / 2, gy),
                         (rect.x + rect.w / 2 + gw / 2, gy), 8)


def _trail(surf, pts, color):
    for j in range(1, len(pts)):
        pygame.draw.line(surf, color, pts[j - 1], pts[j], max(1, int(5 * j / len(pts))))


def _role_marker(surf, x, y, color, role, r):
    """Pastille + marqueur de rôle : att = point central, def = anneau, gk = anneau or."""
    pygame.draw.circle(surf, color, (int(x), int(y)), r)
    pygame.draw.circle(surf, GKC if role == "gk" else (255, 255, 255), (int(x), int(y)), r, 3)
    if role == "att":
        pygame.draw.circle(surf, (255, 255, 255), (int(x), int(y)), 4)


def draw_zones(surf, env, rect):
    """Halos translucides aux ancrages de zone — montre 'chacun tient sa place'."""
    rad = int(rect.w * 0.20)
    for s, color in ((0, FRA), (1, NOR)):
        for i in range(env.n):
            if env.roles[i] == "gk":
                continue
            ax, ay = to_screen(env._anchor(s, i), L, W, rect)
            halo = pygame.Surface((rad * 2, rad * 2), pygame.SRCALPHA)
            pygame.draw.circle(halo, (*color, 34), (rad, rad), rad)
            pygame.draw.circle(halo, (*color, 95), (rad, rad), rad, 2)
            surf.blit(halo, (int(ax) - rad, int(ay) - rad))


def draw_legend(surf, fonts):
    """Légende des 3 rôles (explique les marqueurs)."""
    x, y, f = 56, 206, fonts["leg"]
    for label, role in (("attaquant", "att"), ("défenseur", "def"), ("gardien", "gk")):
        _role_marker(surf, x + 15, y, (120, 124, 134) if role == "gk" else FRA, role, 14)
        t = f.render(label, True, LINEC)
        surf.blit(t, (x + 38, y - 17))
        x += 38 + t.get_width() + 40


def draw_team_frame(surf, frames, k, roles, n, trail=14, zones_env=None):
    rect = pitch_rect(L, W)
    draw_pitch(surf, rect, GOAL_H / W)
    if zones_env is not None:
        draw_zones(surf, zones_env, rect)
    hist = frames[max(0, k - trail):k + 1]
    for s, color in ((0, FRA), (1, NOR)):
        for i in range(n):
            if roles[i] != "gk":
                _trail(surf, [to_screen(f[0][s][i], L, W, rect) for f in hist], color)
            x, y = to_screen(frames[k][0][s][i], L, W, rect)
            _role_marker(surf, x, y, color, roles[i], 11 if roles[i] == "gk" else 14)
    bpts, prev = [], None                                # traînée du ballon (coupée aux remises en jeu / sauts)
    for f in hist:
        b = f[1]
        if prev is not None and abs(b[0] - prev[0]) + abs(b[1] - prev[1]) > 0.15:
            bpts = []
        bpts.append(to_screen(b, L, W, rect))
        prev = b
    _trail(surf, bpts, (250, 245, 190))
    bx, by = to_screen(frames[k][1], L, W, rect)
    pygame.draw.circle(surf, BALLC, (int(bx), int(by)), 7)


def draw_real_frame(surf, frames, k, trail=12):
    rect = pitch_rect(105.0, 68.0)
    draw_pitch(surf, rect, 0.12)
    hist = frames[max(0, k - trail):k + 1]
    for team, color in (("home", FRA), ("away", NOR)):
        for pi in range(len(frames[k][team])):
            pts = [to_screen(f[team][pi], 1.0, 1.0, rect) for f in hist
                   if np.isfinite(f[team][pi][0])]
            _trail(surf, pts, color)
            p = frames[k][team][pi]
            if np.isfinite(p[0]):
                x, y = to_screen(p, 1.0, 1.0, rect)
                pygame.draw.circle(surf, color, (int(x), int(y)), 11)
                pygame.draw.circle(surf, (255, 255, 255), (int(x), int(y)), 11, 2)
    b = frames[k]["ball"]
    if np.isfinite(b[0]):
        x, y = to_screen(b, 1.0, 1.0, rect)
        pygame.draw.circle(surf, BALLC, (int(x), int(y)), 7)


# ------------------------------------------------------------- providers
class TeamSource:
    """Flux continu de frames 5v5 (concatène des épisodes), IA ou bouchon."""

    def __init__(self, inertia, chase, seed0=7000):
        self.env = TeamEnv(formation="5v5", learn=("field", 0), learn_side=0, seed=7)
        self.env.inertia = inertia
        self.chase = chase
        if chase:
            self.env.set_policy("field", "chase")
            self.env.set_policy("gk", "chase")
            self.drive = None
        else:
            self.drive = PPO.load(os.path.join(RUNS, "ppo_field"), device="cpu")
            self.env.set_policy("field", self.drive)
            self.env.set_policy("gk", PPO.load(os.path.join(RUNS, "ppo_gk"), device="cpu"))
        self.seed, self.buf = seed0, []
        self.roles, self.n = self.env.roles, self.env.n

    def _episode(self):
        obs, _ = self.env.reset(seed=self.seed)
        self.seed += 1
        fr, done, scored = [], False, False
        while not done:
            a = (self.env._script("chase", 0, self.env.learn_idx) if self.chase
                 else self.drive.predict(obs, deterministic=True)[0])
            obs, _, term, trunc, info = self.env.step(a)
            fr.append(({s: [self.env.pos[s][i].copy() for i in range(self.env.n)]
                        for s in (0, 1)}, self.env.ball.copy()))
            scored = scored or ("goal" in info)
            done = term or trunc
        return fr, scored

    def take(self, n):
        while len(self.buf) < n:
            self.buf += self._episode()[0]
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def goal_clip(self, n, tries=30):
        """Un épisode qui finit sur un but (hook accrocheur)."""
        for _ in range(tries):
            fr, scored = self._episode()
            if scored and len(fr) >= 20:
                return fr[-n:] if len(fr) >= n else fr
        return None


def real_frames(n):
    g = DATA_DIR / "Sample_Game_1"
    home = read_metrica_tracking(g / "Sample_Game_1_RawTrackingData_Home_Team.csv", "Home")
    away = read_metrica_tracking(g / "Sample_Game_1_RawTrackingData_Away_Team.csv", "Away")
    hp, ap = player_columns(home, "Home"), player_columns(away, "Away")
    bx, by = home["ball_x"].to_numpy(float), home["ball_y"].to_numpy(float)
    step = np.hypot(np.diff(bx, prepend=bx[0]) * 105, np.diff(by, prepend=by[0]) * 68)  # ballon : m/frame
    best, bi = -1, 1000
    for i in range(1000, len(bx) - n, 25):
        win = step[i:i + n]
        if not np.isfinite(bx[i:i + n]).all() or float(np.nanmax(win)) > 1.5:
            continue                                  # NaN ou téléportation (saut > 1.5 m/frame) → rejeter
        m = float(np.nanmean(win))
        if m > best:
            best, bi = m, i
    frames = []
    for k in range(bi, bi + n):
        frames.append({
            "home": [np.array([home[f"{p}_x"][k], home[f"{p}_y"][k]]) for p in hp],
            "away": [np.array([away[f"{p}_x"][k], away[f"{p}_y"][k]]) for p in ap],
            "ball": np.array([bx[k], by[k]]),
        })
    return frames


class MatchSource:
    """Match France vs Norvège avec les VRAIES stats EA, score cumulé par frame."""

    def __init__(self, seed0=5000):
        self.env = TeamEnv("5v5", learn=("field", 0), learn_side=0, seed=7,
                           squads=[SQUADS["France"], SQUADS["Norvège"]])
        self.env.gk_vmax_scale = self.env.gk_reach_scale = 0.58   # gardiens plus faibles AU RENDU → match plus animé
        self.env._apply_phys()
        self.drive = PPO.load(os.path.join(RUNS, "ppo_field"), device="cpu")
        self.env.set_policy("field", self.drive)
        self.env.set_policy("gk", PPO.load(os.path.join(RUNS, "ppo_gk"), device="cpu"))
        self.roles, self.n = self.env.roles, self.env.n
        self.frames, self.cursor = [], 0

    def _simulate(self, length, seed):
        """Un match CONTINU : on VOIT le but (ballon au fond + flash, pause), puis remise au
        centre avec l'équipe qui a ENCAISSÉ à l'engagement. Score en direct."""
        obs, _ = self.env.reset(seed=seed)
        score, frames, own, real = [0, 0], [], 0, [0, 0]
        while len(frames) < length:
            a, _ = self.drive.predict(obs, deterministic=True)
            obs, _, term, trunc, info = self.env.step(a)
            scored = "goal" in info
            if scored:
                score[info["goal"]] += 1                 # tout but compte
                if info.get("own_goal"):
                    own += 1
                else:
                    real[info["goal"]] += 1              # vrai but (pas un CSC)
            frames.append(({s: [self.env.pos[s][i].copy() for i in range(self.env.n)]
                            for s in (0, 1)}, self.env.ball.copy(), tuple(score), False))
            if term or trunc:
                if scored:
                    for f in frames[-REPLAY_LEN:]:       # RALENTI : on rejoue l'action du but au ralenti
                        slow = (f[0], f[1], f[2], True)
                        for _ in range(SLOMO):
                            frames.append(slow)
                    for _ in range(GOAL_HOLD):           # puis pause sur le but
                        frames.append(frames[-1])
                    obs, _ = self.env.reset(seed=seed + 101, kickoff_side=1 - info["goal"])
                else:                                    # arrêt sans but → simple remise en jeu
                    obs, _ = self.env.reset(seed=seed + 101)
                seed += 1
        return frames[:length], score, own, real

    def prepare(self, length):
        """Pré-simule plusieurs matchs, garde le plus ANIMÉ : des buts, un VRAI but de chaque
        côté (pas que des CSC), peu de contre-son-camp, France compétitive."""
        best = None
        for t in range(16):
            frames, sc, own, real = self._simulate(length, 6000 + t * 31)
            q = (sum(sc)
                 + (4 if real[0] >= 1 and real[1] >= 1 else 0)   # un VRAI but de CHAQUE côté
                 - 2 * own                                       # pénaliser les contre-son-camp
                 + (1 if sc[0] >= sc[1] else 0))                 # France pas humiliée
            if best is None or q > best[0]:
                best = (q, frames)
        self.frames, self.cursor = best[1], 0

    def take(self, n):
        out = self.frames[self.cursor:self.cursor + n]
        self.cursor += n
        return out


def draw_scorebug(surf, fonts, score, minute):
    w, h = 600, 92
    x, y = (WPX - w) // 2, 96
    bar = pygame.Surface((w, h), pygame.SRCALPHA)
    bar.fill((10, 14, 20, 235))
    pygame.draw.rect(bar, (*ACC, 255), (0, 0, w, h), 3, border_radius=16)
    surf.blit(bar, (x, y))
    fra = fonts["score"].render("FRANCE", True, FRA)
    nor = fonts["score"].render("NORVÈGE", True, NOR)
    sc = fonts["scoreN"].render(f"{score[0]}  -  {score[1]}", True, (255, 255, 255))
    cy = y + h // 2
    surf.blit(fra, (x + 26, cy - fra.get_height() // 2))
    surf.blit(sc, (x + w // 2 - sc.get_width() // 2, cy - sc.get_height() // 2))
    surf.blit(nor, (x + w - 26 - nor.get_width(), cy - nor.get_height() // 2))
    chip = fonts["leg"].render(f"{minute}'", True, (15, 18, 22))
    cw = chip.get_width() + 30
    pygame.draw.rect(surf, ACC, (WPX // 2 - cw // 2, y + h - 6, cw, 40), border_radius=11)
    surf.blit(chip, (WPX // 2 - chip.get_width() // 2, y + h - 1))


def draw_goal_flash(surf, fonts):
    O.text_shadow(surf, fonts["title"], "BUT !", (250, 210, 70), WPX // 2, HPX // 2 - 30)


def draw_slowmo_label(surf, fonts):
    t = fonts["score"].render("RALENTI", True, (255, 235, 120))
    bg = pygame.Surface((t.get_width() + 28, t.get_height() + 12), pygame.SRCALPHA)
    bg.fill((10, 14, 20, 215))
    surf.blit(bg, (132, 264))
    surf.blit(t, (146, 270))


# --------------------------------------------------------------- cartes
def result_card(surf, fonts, prog):
    if prog < 0.08:
        return
    w, h = 900, 286
    card = pygame.Surface((w, h), pygame.SRCALPHA)
    a = int(225 * min(1, prog * 3))
    card.fill((10, 14, 20, a))
    pygame.draw.rect(card, (*ACC, a), (0, 0, w, h), 4, border_radius=22)
    for i, t in enumerate(["56% des matchs avec but", "possession  51 / 49", "zéro bouchon"]):
        card.blit(fonts["card"].render(t, True, LINEC), (44, 28 + i * 74))
    surf.blit(card, ((WPX - w) // 2, 770))


def caption(surf, fonts, name, t_local):
    sched = by_words(CAPTIONS[name], wav_sec(name))
    txt = current(sched, t_local)
    if txt:
        O.subtitle(surf, fonts["cap"], txt, LINEC, ACC, PANEL, bottom_margin=170)


def make_silence(name, sec):
    """Crée un wav silencieux (mêmes params que la voix) — pour un beat sans parole (carton de fin)."""
    with wave.open(os.path.join(VOICE, "hook.wav"), "rb") as r:
        params = r.getparams()
    nf = int(sec * params.framerate)
    with wave.open(os.path.join(VOICE, name + ".wav"), "wb") as w:
        w.setparams(params)
        w.writeframes(b"\x00" * (nf * params.sampwidth * params.nchannels))


def draw_endcard(surf, fonts):
    """Carton de fin (fond sombre uni déjà rempli)."""
    O.text_shadow(surf, fonts["title"], "100% IA", ACC, WPX // 2, HPX // 2 - 120)
    s = fonts["cap"].render("aucun geste n'est codé", True, LINEC)
    surf.blit(s, ((WPX - s.get_width()) // 2, HPX // 2 + 10))
    f = fonts["leg"].render("Football-AI · 5 contre 5", True, (165, 173, 183))
    surf.blit(f, ((WPX - f.get_width()) // 2, HPX // 2 + 90))


# ----------------------------------------------------------------- main
def main():
    pygame.init()
    pygame.font.init()
    IMP = "/System/Library/Fonts/Supplemental/Impact.ttf"
    ARI = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
    fonts = {"title": pygame.font.Font(IMP, 96), "cap": pygame.font.Font(ARI, 46),
             "card": pygame.font.Font(ARI, 44), "tag": pygame.font.Font(IMP, 60),
             "leg": pygame.font.Font(ARI, 30), "score": pygame.font.Font(ARI, 33),
             "scoreN": pygame.font.Font(IMP, 50)}

    ai = TeamSource(inertia=True, chase=False)
    jam = TeamSource(inertia=False, chase=True)
    match_src = MatchSource()
    ensure_duration("match", MATCH_SEC)        # beat match plus long que la voix (simulation 90')
    make_silence("fin", 2.8)                   # carton de fin (silencieux)
    seg = lambda nm: int(round(wav_sec(nm) * FPS))
    match_src.prepare(seg("match") + seg("cta"))   # match continu : garder le plus animé (France compétitive)

    tmp = tempfile.mkdtemp()
    mtg = Montage(VOICE, size=(WPX, HPX), fps=FPS, workdir=tmp)
    surf = pygame.Surface((WPX, HPX))

    def header(tag, color):
        s = fonts["tag"].render(tag, True, color)
        O.text_shadow(surf, fonts["tag"], tag, color, WPX // 2, 120)

    # pré-génère les frames de gameplay par beat
    plan = {}
    for nm in ORDER:
        n = seg(nm)
        if nm == "reel":
            plan[nm] = ("real", real_frames(n))
        elif nm == "probleme":
            plan[nm] = ("jam", jam.take(n))
        elif nm == "hook":
            fr = ai.goal_clip(n) or ai.take(n)
            if len(fr) < n:                       # complète AVANT (jeu continu), but à la fin
                fr = ai.take(n - len(fr)) + fr
            plan[nm] = ("ai", fr)
        elif nm == "match":
            plan[nm] = ("match", match_src.take(n))
        elif nm == "cta":
            plan[nm] = ("matchend", match_src.take(n))     # le match COURT jusqu'à la fin (CTA en overlay)
        elif nm == "fin":
            plan[nm] = ("end", [None] * n)
        else:
            plan[nm] = ("ai", ai.take(n))

    for nm in ORDER:
        kind, frames = plan[nm]
        target = seg(nm)                          # synchro stricte sur la voix (anti-désync)
        if frames and len(frames) < target:
            frames = frames + [frames[-1]] * (target - len(frames))
        frames = frames[:target]
        n = len(frames)
        goal_frame = -100
        for k in range(n):
            surf.fill((12, 15, 19))
            if kind == "real":
                draw_real_frame(surf, frames, k)
                header("LE VRAI FOOT", (235, 235, 235))
            elif kind == "jam":
                draw_team_frame(surf, frames, k, jam.roles, jam.n)
                header("VERSION NAÏVE", (245, 130, 130))
            elif kind in ("match", "matchend"):
                draw_team_frame(surf, frames, k, match_src.roles, match_src.n)
            elif kind == "end":
                draw_endcard(surf, fonts)
            else:
                zenv = ai.env if nm == "recette" else None
                draw_team_frame(surf, frames, k, ai.roles, ai.n, zones_env=zenv)
                if nm == "hook":
                    header("5 contre 5 — 100% IA", ACC)
                elif nm == "recette":
                    header("UN RÔLE, UNE ZONE", ACC)
            scene.cinematic(surf, grain_amt=10)
            if kind in ("match", "matchend"):
                if k > 0 and frames[k][2] != frames[k - 1][2]:
                    goal_frame = k
                minute = 90 if kind == "matchend" else int(90 * k / max(1, n - 1))
                draw_scorebug(surf, fonts, frames[k][2], minute)
                if k - goal_frame < 16:
                    draw_goal_flash(surf, fonts)
                if len(frames[k]) > 3 and frames[k][3]:
                    draw_slowmo_label(surf, fonts)
            if nm == "recette":
                draw_legend(surf, fonts)
            if kind != "end":
                caption(surf, fonts, nm, k / FPS)
            mtg.save(surf)

    print("frames prêtes — assemblage audio + export…")
    t = 0.0
    sfx = []
    for nm in ORDER:
        if nm in ("hook", "match"):
            sfx.append((t, "whoosh"))
        t += wav_sec(nm)
    audio = mtg.assemble_audio(ORDER, music_make=music.make, sfx=sfx)
    meta = dict(
        title="Des IA jouent France–Norvège en 5 contre 5 (Mbappé vs Haaland)",
        description="Des réseaux de neurones apprennent à jouer un 5 contre 5 — attaque, "
                    "défense, gardien — avec l'inertie de vrais joueurs et les vraies stats EA. "
                    "France contre Norvège, Mbappé face à Haaland. Aucun geste codé : tout est appris.",
        hashtags=["IA", "football", "FranceNorvege", "Mbappe", "Haaland", "5v5"],
        hook="Et si une IA apprenait à jouer au foot en équipe ?",
    )
    outs = mtg.export(["tiktok", "youtube_shorts"], audio, OUT, name="final_5v5", metadata=meta)
    print("Exporté :", outs)


if __name__ == "__main__":
    main()
