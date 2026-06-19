"""Monte la vidéo finale Football-AI v2 — France vs Irak (4 IA, 2v2 à rôles).

Structure (~50-55s, 9:16) : cold-open (but de Mbappé célébré) -> hook -> chaos
gén.1 -> apprentissage -> DOMINATION (montage de buts France, ralenti + replay)
-> duel des gardiens (arrêts) -> carte data (76% vs 80%) -> CTA. Améliorations vs
v1 : police Impact, traînée de balle, ralenti/replay + secousse sur les buts,
overlays ARRÊT!, écran de fin enrichi. Voix off (runs/voice_match) + musique avec
ducking.

    python build.py            # -> runs/final_match.mp4
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import wave
from collections import deque

import numpy as np
import pygame
from stable_baselines3 import PPO

import env as E
import music
import render as R

RUNS = os.path.join(os.path.dirname(__file__), "runs")
VOICE = os.path.join(RUNS, "voice_match")
FPS, W, H = R.FPS, R.W_PX, R.H_PX
NAMES = ("Mbappé", "Al Hamadi")
GOLD = (250, 210, 70)
MB, AH = E.ATTACKERS["Mbappé"], E.ATTACKERS["Al Hamadi"]
MA, HA = E.KEEPERS["Maignan"], E.KEEPERS["Hassan"]


def wav_sec(name):
    with wave.open(os.path.join(VOICE, name + ".wav")) as w:
        return w.getnframes() / w.getframerate()


def load_models():
    return [PPO.load(os.path.join(RUNS, f"ppo_{n}"), device="cpu")
            for n in ("att_fr", "att_iq", "gk_fr", "gk_iq")]


def make_env(models):
    A_fr, A_iq, G_fr, G_iq = models
    env = E.MatchEnv(learn="att", learn_side=0, seed=7, att_stats=[MB, AH], gk_stats=[MA, HA])
    env.set_policy("att", 1, A_iq)
    env.set_policy("gk", 0, G_fr)
    env.set_policy("gk", 1, G_iq)
    return env


def set_chaos(env, rng, on):
    """Bascule tous les adversaires (et le rendu) en aléatoire pour la gén.1."""
    if on:
        env.set_policy("att", 1, lambda o: rng.uniform(-1, 1, 2))
        env.set_policy("gk", 0, lambda o: rng.uniform(-1, 1, 1))
        env.set_policy("gk", 1, lambda o: rng.uniform(-1, 1, 1))


class Stream:
    """Gameplay continu : enchaîne des épisodes (seeds donnés ou seed++), garde
    l'historique pour les traînées et le ralenti, cumule le score et les stats."""

    def __init__(self, env, models, mode="trained", seeds=None, seed0=200, rng=None):
        self.env, self.models, self.mode = env, models, mode
        self.A_fr = models[0]
        self.seeds, self.si, self.seed = seeds, 0, seed0
        self.rng = rng or np.random.default_rng(0)
        self.score = [0, 0]
        self.saves = [[0, 0], [0, 0]]
        self.poss = [0, 0]
        self.vmax = [0.0, 0.0]
        self.ball_hist = deque(maxlen=6)
        self.state_hist = deque(maxlen=14)
        self.done = True

    def _reset(self):
        if self.seeds:
            s = self.seeds[self.si % len(self.seeds)]; self.si += 1
        else:
            s = self.seed; self.seed += 1
        if self.mode == "chaos":
            set_chaos(self.env, self.rng, True)
        else:
            make_env_policies(self.env, self.models)
        self.obs, _ = self.env.reset(seed=s)
        self.ball_hist.clear(); self.state_hist.clear()
        self.done = False

    def step(self):
        if self.done:
            self._reset()
        if self.mode == "chaos":
            a = self.rng.uniform(-1, 1, 2)
        else:
            a, _ = self.A_fr.predict(self.obs, deterministic=True)
        self.obs, _, term, trunc, info = self.env.step(a)
        st = self.env.state()
        self.ball_hist.append(st["ball"].copy())
        self.state_hist.append(st)
        d0 = np.linalg.norm(st["ball"] - st["p0"]); d1 = np.linalg.norm(st["ball"] - st["p1"])
        self.poss[0 if d0 <= d1 else 1] += 1
        self.vmax[0] = max(self.vmax[0], float(np.linalg.norm(st["v0"])))
        self.vmax[1] = max(self.vmax[1], float(np.linalg.norm(st["v1"])))
        if "goal" in info:
            self.score[0 if info["goal"] == "top" else 1] += 1
        if "save" in info and info["captured"]:
            self.saves[info["save"]][1] += 1
        elif "save" in info:
            self.saves[info["save"]][0] += 1
        self.done = term or trunc
        return st, info

    def ghosts(self):
        return list(self.ball_hist)[:-1]


def make_env_policies(env, models):
    A_fr, A_iq, G_fr, G_iq = models
    env.set_policy("att", 1, A_iq); env.set_policy("gk", 0, G_fr); env.set_policy("gk", 1, G_iq)


def scout(env, models):
    """Trouve des seeds montables : buts France, captures Maignan, captures Hassan."""
    A_fr = models[0]
    make_env_policies(env, models)
    fra, iraq, ma, ha = [], [], [], []
    for s in range(300, 1400):
        obs, _ = env.reset(seed=s); done = False; steps = 0
        ev_goal = None; cap = [0, 0]
        while not done:
            a, _ = A_fr.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(a); steps += 1
            if "goal" in info:
                ev_goal = info["goal"]
            if "save" in info and info["captured"]:
                cap[info["save"]] += 1
            done = term or trunc
        if cap[0] and len(ma) < 6 and 22 <= steps <= 170:    # arrêts Maignan (épisodes + longs)
            ma.append(s)
        if 22 <= steps <= 95:
            if ev_goal == "top" and len(fra) < 12:
                fra.append(s)
            elif ev_goal == "bottom" and len(iraq) < 4:      # l'Irak ne marque ~jamais (peut rester vide)
                iraq.append(s)
            if cap[1] and len(ha) < 6:
                ha.append(s)
        if len(fra) >= 12 and len(ma) >= 6 and len(ha) >= 6:
            break
    fra = fra or [320]
    return fra, iraq, ma, ha


def draw_title(surf, fonts):
    lines = [fonts["title"].render("FRANCE", True, R.FRANCE_C),
             fonts["title_vs"].render("VS", True, (255, 255, 255)),
             fonts["title"].render("IRAK", True, R.IRAQ_C)]
    gap = 10
    maxw = max(s.get_width() for s in lines)
    totalh = sum(s.get_height() for s in lines) + gap * 2
    box = pygame.Surface((maxw + 90, totalh + 50), pygame.SRCALPHA); box.fill((9, 20, 14, 210))
    by = int(0.30 * H)
    surf.blit(box, (W // 2 - (maxw + 90) // 2, by))
    y = by + 25
    for s in lines:
        surf.blit(s, (W // 2 - s.get_width() // 2, y)); y += s.get_height() + gap


def draw_data(surf, fonts):
    """Carte du verdict : la France invaincue (IA qui joue) face à la prédiction stats."""
    surf.fill((10, 24, 16))
    c = lambda s, y: surf.blit(s, (W // 2 - s.get_width() // 2, y))
    c(fonts["cap"].render("300 MATCHS SIMULÉS", True, R.LINE), 230)
    c(fonts["small"].render("Défaites de la France", True, (170, 200, 180)), 420)
    c(fonts["huge"].render("0", True, R.FRANCE_C), 470)
    c(fonts["small"].render("Prédiction du modèle", True, (170, 200, 180)), 780)
    c(fonts["title_vs"].render("80 %", True, GOLD), 840)
    c(fonts["cap"].render("Les deux IA sont d'accord", True, R.LINE), 1000)


def main():
    rng = np.random.default_rng(1)
    models = load_models()
    env = make_env(models)
    pygame.init()
    surf = pygame.Surface((W, H))
    fonts = R.make_fonts()

    print("scouting…")
    fra, iraq, ma, ha = scout(env, models)
    print(f"FRA {fra}\nIRQ {iraq}\nMA {ma}\nHA {ha}")
    duel_seeds = []                       # montage domination : 2 buts FRA pour 1 IRQ
    fi = ii = 0
    while fi < len(fra):
        duel_seeds.append(("FRA", fra[fi])); fi += 1
        if fi < len(fra):
            duel_seeds.append(("FRA", fra[fi])); fi += 1
        if ii < len(iraq):
            duel_seeds.append(("IRQ", iraq[ii])); ii += 1

    with tempfile.TemporaryDirectory() as tmp:
        n = [0]

        def save(shake=0):
            if shake:
                dx, dy = rng.integers(-shake, shake + 1, 2)
                frame = pygame.Surface((W, H)); frame.fill((0, 0, 0))
                frame.blit(surf, (int(dx), int(dy)))
                pygame.image.save(frame, os.path.join(tmp, f"{n[0]:05d}.png"))
            else:
                pygame.image.save(surf, os.path.join(tmp, f"{n[0]:05d}.png"))
            n[0] += 1

        seg = lambda name: int(round(wav_sec(name) * FPS))
        montage_score = [0, 0]

        def fill(stream, target, cap, score=None):
            while n[0] < target:
                st, _ = stream.step()
                R.draw(surf, st, score, fonts, cap, NAMES, ghosts=stream.ghosts())
                save()

        def goal_celebration(stream, last_st, target):
            """Ralenti (replay des derniers états) + flash + secousse + BUT!."""
            for st in list(stream.state_hist)[-7:]:         # mini-replay ralenti (2x)
                for _ in range(2):
                    if n[0] >= target:
                        return
                    R.draw(surf, st, stream.score, fonts, "RALENTI", NAMES, ghosts=[])
                    save()
            f = 0
            while n[0] < target and f < int(0.6 * FPS):      # figé + BUT! + flash + shake
                R.draw(surf, last_st, stream.score, fonts, "", NAMES,
                       flash=(255, 255, 255, 150 - f * 26) if f < 6 else None,
                       banner=("BUT !", GOLD))
                save(shake=14 if f < 7 else 0); f += 1

        def save_celebration(stream, last_st, side, target):
            gkc = R.to_screen(*last_st[f"gk{side}"]); bc = R.to_screen(*last_st["ball"])
            pr = int(E.PR / E.W * R.FIELD_W)
            stripes, orient, tak = (R.FRANCE, "v", False) if side == 0 else (R.IRAQ, "h", True)
            f, dur = 0, int(0.55 * FPS)
            while n[0] < target and f < dur:
                R.draw(surf, last_st, stream.score, fonts, "", NAMES,
                       flash=(*GOLD, 90) if f < 4 else None)
                R.draw_keeper_dive(surf, gkc, bc, int(pr * 0.70), stripes, orient, tak, f / dur)
                b = fonts["huge"].render("ARRÊT !", True, GOLD)
                surf.blit(b, (W // 2 - b.get_width() // 2, int(0.40 * H)))
                save(); f += 1

        def run_montage(seeds, target, cap):
            """Enchaîne des épisodes-buts/arrêts avec ralenti, BUT! et ARRÊT!."""
            si = 0
            while n[0] < target and si < len(seeds):
                _, s = seeds[si]; si += 1
                stream = Stream(env, models, "trained", seeds=[s])
                stream.score = list(montage_score)
                ended = False
                while not ended and n[0] < target:
                    st, info = stream.step()
                    R.draw(surf, st, stream.score, fonts, cap, NAMES, ghosts=stream.ghosts())
                    save()
                    if "goal" in info:
                        montage_score[:] = stream.score
                        goal_celebration(stream, st, target); ended = True
                    elif info.get("captured"):
                        save_celebration(stream, st, info["save"], target); ended = True
                    ended = ended or stream.done
            tail = Stream(env, models, "trained", seed0=900); tail.score = list(montage_score)
            while n[0] < target:                             # complète si manque de matière
                st, _ = tail.step()
                R.draw(surf, st, tail.score, fonts, cap, NAMES, ghosts=tail.ghosts())
                save()

        # ---- INTRO cold-open : un but de Mbappé, titre puis célébration ----
        intro = Stream(env, models, "trained", seeds=[fra[0]])
        ended = False
        while not ended:
            st, info = intro.step()
            R.draw(surf, st, None, fonts, "", NAMES, ghosts=intro.ghosts())
            if n[0] < int(2.2 * FPS):
                draw_title(surf, fonts)
            save()
            if "goal" in info:
                for f in range(int(1.6 * FPS)):
                    R.draw(surf, st, [1, 0], fonts, "", NAMES,
                           flash=(255, 255, 255, 160 - f * 26) if f < 6 else None,
                           banner=("BUT !", GOLD))
                    fr = fonts["cap"].render("POUR LA FRANCE", True, R.FRANCE_C)
                    surf.blit(fr, (W // 2 - fr.get_width() // 2, int(0.40 * H) + 175))
                    save(shake=14 if f < 7 else 0)
                ended = True
            ended = ended or intro.done
        intro_frames = n[0]

        # ---- hook -> act1 -> act2 (domination) -> act3_gk -> verdict -> cta ----
        fill(Stream(env, models, "trained", seed0=400), n[0] + seg("hook"), "FRANCE  vs  IRAK")
        a1 = seg("act1")
        fill(Stream(env, models, "chaos", seed0=1, rng=rng), n[0] + int(a1 * 0.45), "GÉNÉRATION 1 : LE CHAOS")
        fill(Stream(env, models, "trained", seed0=500), n[0] + a1 - int(a1 * 0.45), "ELLES APPRENNENT À JOUER")
        run_montage(duel_seeds, n[0] + seg("act2"), "MBAPPÉ SURVOLE")
        gk_seeds = [("MA", s) for s in ma[:4]] + [("HA", s) for s in ha[:4]]
        run_montage(gk_seeds, n[0] + seg("act3_gk"), "LE DUEL DES GARDIENS")
        t = n[0] + seg("act3_verdict")
        while n[0] < t:
            draw_data(surf, fonts); save()
        t = n[0] + seg("cta")
        while n[0] < t:
            R.draw_end(surf, fonts, list(montage_score), NAMES, [[9, 0], [5, 0]], [0, 0], [0.84, 0.62])
            q = fonts["cap"].render("L'EXPLOIT IRAKIEN, VOUS Y CROYEZ ?", True, GOLD)
            surf.blit(q, (W // 2 - q.get_width() // 2, H - 210))
            save()
        print(f"score montage {montage_score}  ({n[0]} frames ≈ {n[0]/FPS:.0f}s)")

        # ---- audio : silence (intro) + voix concaténée + musique duckée ----
        order = ["hook", "act1", "act2", "act3_gk", "act3_verdict", "cta"]
        srcs = [os.path.join(VOICE, f"{x}.wav") for x in order]
        with wave.open(srcs[0], "rb") as r0:
            params = r0.getparams()
        voice_all = os.path.join(RUNS, "voice_match_all.wav")
        with wave.open(voice_all, "wb") as w:
            w.setparams(params)
            sil = int(intro_frames / FPS * params.framerate)
            w.writeframes(b"\x00" * sil * params.sampwidth * params.nchannels)
            for s in srcs:
                with wave.open(s, "rb") as r:
                    w.writeframes(r.readframes(r.getnframes()))

        with wave.open(voice_all, "rb") as r:
            vp = r.getparams(); raw = r.readframes(r.getnframes())
        voice = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        sr = vp.framerate
        bed = music.make_music(len(voice) / sr, sr)
        m = min(len(voice), len(bed))
        v, b = voice[:m], bed[:m]
        k = max(1, int(sr * 0.05))
        envlp = np.convolve(np.abs(v), np.ones(k) / k, mode="same")
        envlp = envlp / (envlp.max() + 1e-6)
        gain = 0.12 - 0.085 * np.clip(envlp * 3.0, 0, 1)
        gk = max(1, int(sr * 0.12))
        gain = np.convolve(gain, np.ones(gk) / gk, mode="same")
        mix = np.clip(v + b * gain, -1, 1)
        audio = os.path.join(RUNS, "audio_match.wav")
        with wave.open(audio, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
            w.writeframes((mix * 32767).astype("<i2").tobytes())

        out = os.path.join(RUNS, "final_match.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS),
                        "-i", os.path.join(tmp, "%05d.png"), "-i", audio,
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                        "-shortest", out], check=True)
        print(f"Saved {out}  ({n[0]} frames ≈ {n[0]/FPS:.0f}s)")


if __name__ == "__main__":
    main()
