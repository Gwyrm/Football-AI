"""Monte la vidéo finale Football-AI v2 — France vs Irak, style BROADCAST TV.

Structure « DEUX IA, MÊME VERDICT » (renouvelée, on supprime le beat gén.1/chaos
du premier épisode) :

  HOOK   but de Mbappé + bandeau FRANCE INVAINCUE (outcome-first)
  IA 1   carte « la calculatrice » : barre de proba 80% Elo + Poisson
  IA 2   carte « la joueuse » : feuille de match, vraies notes EA
  MATCH  highlights broadcast : buts de Mbappé + arrêts de Maignan
  TWIST  carte verdict (chiffres RÉELS d'analyze.py) posée sur le gameplay
  CTA    carton de fin + question loop

Toutes les cartes sont des OVERLAYS sur du gameplay assombri (règle playbook :
jamais d'image fixe plein écran). Voix off (runs/voice_match) sans silence de tête
+ musique avec ducking.

    python build.py            # -> runs/final_match.mp4
"""
from __future__ import annotations

import math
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
NAMES = ("MBAPPÉ", "AL HAMADI")

# chiffres RÉELS (analyze.py --episodes 300) — l'Irak n'a jamais marqué
IRAK_GOALS, POSS_IRAK, POSS_FRA, PRED_FRA = 0, 69, 31, 80

# sous-titres burnés synchronisés à la voix (résumés courts, <=2 lignes)
CAPTIONS = {
    "ia1":   ["Une IA qui calcule", "Verdict : la France gagne à 80%"],
    "ia2":   ["L'autre IA joue vraiment", "Avec les vraies notes du jeu",
              "Mbappé est une fusée"],
    "match": ["Le match commence", "Mbappé fonce, personne ne suit", "Encore lui",
              "Maignan reste infranchissable", "L'Irak a le ballon mais ne marque pas"],
    "twist": ["69% du ballon pour l'Irak", "Et zéro but",
              "Avoir le ballon ne suffit pas"],
}


def cur_sub(phrases, start, span, now):
    """Phrase active, durée allouée proportionnelle au nombre de mots."""
    weights = [max(1, len(p.split())) for p in phrases]
    tw = sum(weights)
    frac = (now - start) / max(1, span)
    acc = 0.0
    for p, w in zip(phrases, weights):
        acc += w / tw
        if frac < acc:
            return p
    return phrases[-1]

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
    env.set_policy("att", 1, A_iq); env.set_policy("gk", 0, G_fr); env.set_policy("gk", 1, G_iq)
    return env


def make_env_policies(env, models):
    A_fr, A_iq, G_fr, G_iq = models
    env.set_policy("att", 1, A_iq); env.set_policy("gk", 0, G_fr); env.set_policy("gk", 1, G_iq)


def clock_str(n):
    """Minute de match factice qui monte (habillage broadcast)."""
    return f"{min(90, 7 + n // 18)}'"


class Stream:
    """Gameplay continu : enchaîne des épisodes, garde l'historique pour les
    traînées et le ralenti, cumule score, arrêts et vitesse de pointe."""

    def __init__(self, env, models, seeds=None, seed0=200):
        self.env, self.models = env, models
        self.A_fr = models[0]
        self.seeds, self.si, self.seed = seeds, 0, seed0
        self.score = [0, 0]
        self.saves = [[0, 0], [0, 0]]
        self.vmax = [0.0, 0.0]
        self.ball_hist = deque(maxlen=6)
        self.state_hist = deque(maxlen=14)
        self.done = True

    def _reset(self):
        if self.seeds:
            s = self.seeds[self.si % len(self.seeds)]; self.si += 1
        else:
            s = self.seed; self.seed += 1
        make_env_policies(self.env, self.models)
        self.obs, _ = self.env.reset(seed=s)
        self.ball_hist.clear(); self.state_hist.clear()
        self.done = False

    def step(self):
        if self.done:
            self._reset()
        a, _ = self.A_fr.predict(self.obs, deterministic=True)
        self.obs, _, term, trunc, info = self.env.step(a)
        st = self.env.state()
        self.ball_hist.append(st["ball"].copy())
        self.state_hist.append(st)
        self.vmax[0] = max(self.vmax[0], float(np.linalg.norm(st["v0"])))
        self.vmax[1] = max(self.vmax[1], float(np.linalg.norm(st["v1"])))
        if "goal" in info:
            self.score[0 if info["goal"] == "top" else 1] += 1
        if "save" in info:
            self.saves[info["save"]][1 if info["captured"] else 0] += 1
        self.done = term or trunc
        return st, info

    def ghosts(self):
        return list(self.ball_hist)[:-1]


def scout(env, models):
    """Trouve des seeds montables : buts France et arrêts de Maignan."""
    A_fr = models[0]
    make_env_policies(env, models)
    fra, ma = [], []
    for s in range(300, 1500):
        obs, _ = env.reset(seed=s); done = False; steps = 0
        ev_goal = None; cap = [0, 0]
        while not done:
            a, _ = A_fr.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(a); steps += 1
            if "goal" in info:
                ev_goal = info["goal"]
            if "save" in info:
                cap[info["save"]] += 1
            done = term or trunc
        if ev_goal == "top" and 22 <= steps <= 95 and len(fra) < 12:
            fra.append(s)
        if cap[0] and 30 <= steps <= 200 and len(ma) < 8:
            ma.append(s)
        if len(fra) >= 12 and len(ma) >= 8:
            break
    return (fra or [320]), ma


def main():
    rng = np.random.default_rng(1)
    models = load_models()
    env = make_env(models)
    pygame.init()
    surf = pygame.Surface((W, H))
    fonts = R.make_fonts()

    print("scouting…")
    fra, ma = scout(env, models)
    print(f"FRA {fra}\nMA {ma}")

    montage_score = [0, 0]
    match_saves = [[0, 0], [0, 0]]
    match_vmax = [0.0, 0.0]

    def acc(stream):
        for sd in (0, 1):
            match_saves[sd][0] += stream.saves[sd][0]
            match_saves[sd][1] += stream.saves[sd][1]
        match_vmax[0] = max(match_vmax[0], stream.vmax[0])
        match_vmax[1] = max(match_vmax[1], stream.vmax[1])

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

        def fill(stream, target, cap, accent=R.GOLD, score=True):
            while n[0] < target:
                st, _ = stream.step()
                R.draw(surf, st, stream.score if score else None, fonts, cap, NAMES,
                       ghosts=stream.ghosts(), clock=clock_str(n[0]), accent=accent)
                save()

        def card_fill(stream, target, card_fn, score=None, fill_frac=0.55, phrases=None):
            """card_fn(prog) reçoit l'avancement 0->1 (terminé à fill_frac du beat).
            score = liste figée pour le scorebug ; phrases = sous-titres synchronisés."""
            start = n[0]
            span = max(1, target - start)
            while n[0] < target:
                st, _ = stream.step()
                prog = min(1.0, (n[0] - start) / (span * fill_frac))
                R.draw(surf, st, score, fonts, "", NAMES, ghosts=stream.ghosts(),
                       clock=clock_str(n[0]) if score is not None else None)
                card_fn(prog)
                if phrases:                                    # sous-titre par-dessus la carte
                    R.draw_subtitle(surf, fonts, cur_sub(phrases, start, span, n[0]))
                save()

        clk = lambda m: f"{int(min(90, m))}'"

        def goal_celebration(stream, last_st, target, fill_col, capf, minute, goals):
            for st in list(stream.state_hist)[-7:]:           # mini-replay ralenti (2x)
                for _ in range(2):
                    if n[0] >= target:
                        return
                    R.draw(surf, st, stream.score, fonts, capf(), NAMES, ghosts=[],
                           clock=clk(minute()), phase="RÉSUMÉ", minute=minute(), goals=list(goals))
                    save()
            f = 0
            while n[0] < target and f < int(0.7 * FPS):
                R.draw(surf, last_st, stream.score, fonts, capf(), NAMES,
                       flash=(255, 255, 255, 150 - f * 24) if f < 7 else None,
                       banner=("BUT", fill_col), clock=clk(minute()),
                       phase="RÉSUMÉ", minute=minute(), goals=list(goals))
                save(shake=13 if f < 7 else 0); f += 1

        def save_celebration(stream, last_st, side, target, capf, minute, goals):
            gkc = R.to_screen(*last_st[f"gk{side}"]); bc = R.to_screen(*last_st["ball"])
            pr = int(E.PR / E.W * R.FIELD_W) + 14
            fill_col = R.FRANCE_FILL if side == 0 else R.IRAQ_FILL
            f, dur = 0, int(0.65 * FPS)
            while n[0] < target and f < dur:
                R.draw(surf, last_st, stream.score, fonts, capf(), NAMES,
                       banner=("ARRÊT", R.GOLD), flash=(*R.GOLD, 90) if f < 4 else None,
                       clock=clk(minute()), phase="RÉSUMÉ", minute=minute(), goals=list(goals))
                R.draw_keeper_dive(surf, gkc, bc, int(pr * 0.8), fill_col, R.GOLD, f / dur)
                save(); f += 1

        def run_match(seeds, target, phrases):
            """Beat MATCH = un match complet : COUP D'ENVOI -> RÉSUMÉ horodaté -> SIFFLET FINAL.
            Coup d'envoi et sifflet final sont taillés DANS le budget (pas de désync A/V)."""
            mstart, mspan = n[0], max(1, target - n[0])
            kick_f, ft_f = int(1.4 * FPS), int(1.2 * FPS)
            hi_end = max(mstart + kick_f + 1, target - ft_f)
            goals = []                                        # (minute, side) qui s'accumulent
            minute = lambda: min(90.0, 90.0 * (n[0] - mstart) / mspan)
            capf = lambda: cur_sub(phrases, mstart, mspan, n[0])
            # --- COUP D'ENVOI : ballon au rond central, score remis à 0-0 ---
            montage_score[:] = [0, 0]
            ko = Stream(env, models, seed0=480)
            while n[0] < mstart + kick_f:
                st, _ = ko.step()
                st = dict(st); st["ball"] = np.array([E.L / 2, E.W / 2])
                R.draw(surf, st, [0, 0], fonts, capf(), NAMES, clock="0'",
                       phase="COUP D'ENVOI", minute=0.0, goals=[])
                R.draw_kickoff_overlay(surf, fonts,
                                       pulse=((n[0] - mstart) % int(0.7 * FPS)) / (0.7 * FPS))
                save()
            # --- RÉSUMÉ : highlights horodatés, score strictement croissant ---
            si = 0
            while n[0] < hi_end and si < len(seeds):
                kind, s = seeds[si]; si += 1
                stream = Stream(env, models, seeds=[s]); stream.score = list(montage_score)
                ended = False
                while not ended and n[0] < hi_end:
                    st, info = stream.step()
                    R.draw(surf, st, stream.score, fonts, capf(), NAMES, ghosts=stream.ghosts(),
                           clock=clk(minute()), phase="RÉSUMÉ", minute=minute(), goals=list(goals))
                    save()
                    if "goal" in info:
                        montage_score[:] = stream.score
                        goals.append((minute(), 0 if info["goal"] == "top" else 1))
                        goal_celebration(stream, st, hi_end, R.FRANCE_FILL, capf, minute, goals)
                        ended = True
                    elif "save" in info and kind == "MA":
                        save_celebration(stream, st, info["save"], hi_end, capf, minute, goals)
                        ended = True
                    ended = ended or stream.done
                acc(stream)
            tail = Stream(env, models, seed0=950); tail.score = list(montage_score)
            while n[0] < hi_end:
                st, _ = tail.step()
                R.draw(surf, st, tail.score, fonts, capf(), NAMES, ghosts=tail.ghosts(),
                       clock=clk(minute()), phase="RÉSUMÉ", minute=minute(), goals=list(goals))
                save()
            acc(tail)
            # --- COUP DE SIFFLET FINAL : 90', score final, timeline pleine ---
            ft = Stream(env, models, seed0=960)
            while n[0] < target:
                st, _ = ft.step()
                R.draw(surf, st, list(montage_score), fonts, "", NAMES,
                       clock="90'", phase="FIN", minute=90.0, goals=list(goals))
                R.draw_fulltime_overlay(surf, fonts, list(montage_score), goals)
                save()

        # ---- 1) HOOK outcome-first : "0 BUT EN 300 MATCHS" puis but de Mbappé ----
        hook_t = seg("hook")
        zero_until = min(hook_t, int(1.4 * FPS))            # ~1,4s d'overlay choc
        z = Stream(env, models, seed0=410)
        while n[0] < zero_until:                            # gameplay live SOUS l'overlay (jamais figé)
            st, _ = z.step()
            R.draw(surf, st, None, fonts, "", NAMES, ghosts=z.ghosts())   # teaser : pas de scorebug
            R.draw_zero_overlay(surf, fonts, pulse=min(1.0, n[0] / (0.5 * FPS)))
            save()
        intro = Stream(env, models, seeds=[fra[0]])         # cut sec sur le but (teaser, hors-match)
        while n[0] < hook_t:
            st, info = intro.step()
            R.draw(surf, st, None, fonts, "FRANCE  vs  IRAK", NAMES, ghosts=intro.ghosts())
            save()
            if "goal" in info:
                f = 0
                while n[0] < hook_t and f < int(1.5 * FPS):
                    R.draw(surf, st, None, fonts, "FRANCE · INVAINCUE", NAMES,
                           flash=(255, 255, 255, 160 - f * 24) if f < 7 else None,
                           banner=("BUT", R.FRANCE_FILL))
                    save(shake=13 if f < 7 else 0); f += 1
                break
        acc(intro)
        amb = Stream(env, models, seed0=400)
        while n[0] < hook_t:                                # courte suite de jeu (plus de gros bloc mou)
            st, _ = amb.step()
            R.draw(surf, st, None, fonts, "Deux IA le confirment", NAMES, ghosts=amb.ghosts())
            save()

        # ---- 2) IA Nº1 : la calculatrice (barre qui se remplit 0 -> 80%) ----
        s1 = Stream(env, models, seed0=500); s1.score = list(montage_score)
        card_fill(s1, n[0] + seg("ia1"), lambda p: R.draw_pred_card(surf, fonts, PRED_FRA, prog=p),
                  phrases=CAPTIONS["ia1"])
        acc(s1)

        # ---- 3) IA Nº2 : la joueuse (révélation des notes en cascade) ----
        s2 = Stream(env, models, seed0=600); s2.score = list(montage_score)
        card_fill(s2, n[0] + seg("ia2"), lambda p: R.draw_lineup_card(surf, fonts, reveal=p),
                  fill_frac=0.5, phrases=CAPTIONS["ia2"])
        acc(s2)

        # ---- 4) MATCH : highlights (buts + arrêts) ----
        gk_seeds = [("MA", s) for s in ma[:4]]
        duel = []
        fi = 0
        for f_ in fra:                          # 2 buts FRA pour 1 arrêt MA
            duel.append(("FRA", f_)); fi += 1
            if fi % 2 == 0 and gk_seeds:
                duel.append(gk_seeds.pop(0))
        duel += gk_seeds
        run_match(duel, n[0] + seg("match"), CAPTIONS["match"])

        # ---- 5) TWIST : barre possession 0->69% qui gonfle, le ZÉRO reste fixe ----
        s3 = Stream(env, models, seed0=700); s3.score = list(montage_score)
        twist_t = n[0] + seg("twist"); t_start = n[0]; t_span = max(1, twist_t - t_start)
        while n[0] < twist_t:
            st, _ = s3.step()
            prog = min(1.0, (n[0] - t_start) / (t_span * 0.6))
            R.draw(surf, st, None, fonts, "", NAMES, ghosts=s3.ghosts())   # post-match : pas de scorebug
            R.draw_data_card(surf, fonts, IRAK_GOALS, POSS_IRAK, PRED_FRA, prog=prog)
            R.draw_subtitle(surf, fonts, cur_sub(CAPTIONS["twist"], t_start, t_span, n[0]))
            shake = 0
            if 0.82 < prog < 0.96:                          # impact quand la barre atteint 69%
                fl = pygame.Surface((W, H), pygame.SRCALPHA); fl.fill((*R.IRAQ_FILL, 55))
                surf.blit(fl, (0, 0)); shake = 6
            save(shake=shake)
        acc(s3)

        # ---- 6) CTA : carton qui se construit + boucle "0" (rewatch) ----
        cta_t = n[0] + seg("cta"); c_start = n[0]; c_span = max(1, cta_t - c_start)
        loop_frames = int(0.8 * FPS)                        # bookend final = overlay "0" du hook
        zc = Stream(env, models, seed0=420)
        while n[0] < cta_t:
            if cta_t - n[0] <= loop_frames:
                st, _ = zc.step()
                R.draw(surf, st, None, fonts, "", NAMES, ghosts=zc.ghosts())
                R.draw_zero_overlay(surf, fonts, pulse=0.5 + 0.4 * math.sin(n[0] * 0.4))
            else:
                prog = min(1.0, (n[0] - c_start) / (c_span * 0.75))
                R.draw_end_card(surf, fonts, list(montage_score), ("Mbappé", "Al Hamadi"),
                                (POSS_FRA, POSS_IRAK), match_vmax, prog=prog)
            save()

        print(f"score {montage_score}  arrêts {match_saves}  vmax {match_vmax}  "
              f"({n[0]} frames ≈ {n[0]/FPS:.0f}s)")

        # ---- audio : voix concaténée (SANS silence de tête) + musique duckée ----
        order = ["hook", "ia1", "ia2", "match", "twist", "cta"]
        srcs = [os.path.join(VOICE, f"{x}.wav") for x in order]
        with wave.open(srcs[0], "rb") as r0:
            params = r0.getparams()
        voice_all = os.path.join(RUNS, "voice_match_all.wav")
        with wave.open(voice_all, "wb") as w:
            w.setparams(params)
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
                        "-vf", "scale=in_range=full:out_range=tv,format=yuv420p",
                        "-c:v", "libx264", "-crf", "20", "-preset", "slow",
                        "-x264-params", "aq-mode=3",
                        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                        "-movflags", "+faststart", "-c:a", "aac", "-b:a", "160k",
                        "-shortest", out], check=True)
        print(f"Saved {out}  ({n[0]} frames ≈ {n[0]/FPS:.0f}s)")


if __name__ == "__main__":
    main()
