"""Monte la vidéo finale Football-AI (<=60s, 9:16).

Structure : intro (but France joué en entier + célébration) → hook → chaos
(gén 1) → apprentissage → duel France/Sénégal (montage de buts français, score
+ "BUT !" visibles) → CTA (carte finale : score + stats). La voix off
(runs/voice/*.wav) cale la durée de chaque segment ; gameplay continu en fond ;
captions burnées. Musique à ajouter en in-app TikTok.

    python build_video.py            # -> runs/final.mp4
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import wave

import numpy as np
import pygame
from stable_baselines3 import PPO

import env as E
import music
import render as R

RUNS = os.path.join(os.path.dirname(__file__), "runs")
VOICE = os.path.join(RUNS, "voice")
FPS, W, H = R.FPS, R.W_PX, R.H_PX
NM = ("MBAPPE", "MANE")


def wav_sec(name):
    with wave.open(os.path.join(VOICE, name + ".wav")) as w:
        return w.getnframes() / w.getframerate()


def draw_title(surf, fonts):
    """Gros titre centré, empilé : FRANCE / VS / SÉNÉGAL (intro)."""
    lines = [fonts["title"].render("FRANCE", True, R.FRANCE_C),
             fonts["title_vs"].render("VS", True, (255, 255, 255)),
             fonts["title"].render("SÉNÉGAL", True, R.SENEGAL_C)]
    gap = 12
    maxw = max(s.get_width() for s in lines)
    totalh = sum(s.get_height() for s in lines) + gap * 2
    box = pygame.Surface((maxw + 90, totalh + 50), pygame.SRCALPHA); box.fill((9, 20, 14, 205))
    by = int(0.30 * H)
    surf.blit(box, (W // 2 - (maxw + 90) // 2, by))
    y = by + 25
    for s in lines:
        surf.blit(s, (W // 2 - s.get_width() // 2, y)); y += s.get_height() + gap


class Stream:
    """Gameplay continu. `seeds` (liste) → enchaîne ces épisodes ; sinon seed++."""

    def __init__(self, mode, model, seed0, rng, seeds=None):
        self.mode, self.model, self.seed, self.rng = mode, model, seed0, rng
        self.seeds, self.si = seeds, 0
        self.env = E.Foot1v1Env(opp_mode="self", seed=7)
        self.env.set_stats([E.PLAYERS["Mbappé"], E.PLAYERS["Mané"]])
        if mode == "trained":
            self.env.set_opponent("self", model)
        else:
            self.env.set_opponent("self", lambda o: self.rng.uniform(-1, 1, 2))
        self.score = [0, 0]
        self.poss = [0, 0]
        self.maxspd = [0.0, 0.0]
        self.done = True

    def step(self):
        if self.done:
            if self.seeds:
                s = self.seeds[self.si % len(self.seeds)]; self.si += 1
            else:
                s = self.seed; self.seed += 1
            self.obs, _ = self.env.reset(seed=s)
            self.done = False
        if self.mode == "trained":
            a, _ = self.model.predict(self.obs, deterministic=True)
        else:
            a = self.rng.uniform(-1, 1, 2)
        self.obs, _, term, trunc, _ = self.env.step(a)
        st = self.env.state()
        d0 = np.linalg.norm(st["ball"] - st["p0"]); d1 = np.linalg.norm(st["ball"] - st["p1"])
        self.poss[0 if d0 <= d1 else 1] += 1
        self.maxspd[0] = max(self.maxspd[0], float(np.linalg.norm(st["v0"])))
        self.maxspd[1] = max(self.maxspd[1], float(np.linalg.norm(st["v1"])))
        scored = None
        if term:
            scored = 0 if self.env.ball[0] > E.L - E.BR - 1e-3 else 1
            self.score[scored] += 1
        self.done = term or trunc
        return scored


def main():
    model = PPO.load(os.path.join(RUNS, "ppo_foot"), device="cpu")
    rng = np.random.default_rng(0)
    pygame.init()
    surf = pygame.Surface((W, H))
    fonts = {"score": pygame.font.SysFont("Arial", 96, bold=True),
             "cap": pygame.font.SysFont("Arial", 54, bold=True),
             "name": pygame.font.SysFont("Arial", 48, bold=True),
             "big": pygame.font.SysFont("Arial", 150, bold=True),
             "stat": pygame.font.SysFont("Arial", 50, bold=True),
             "huge": pygame.font.SysFont("Arial", 150, bold=True),
             "title": pygame.font.SysFont("Arial", 120, bold=True),
             "title_vs": pygame.font.SysFont("Arial", 66, bold=True)}

    # --- trouver des épisodes où la FRANCE marque (pour intro + montage duel) ---
    scout = E.Foot1v1Env(opp_mode="self", seed=7)
    scout.set_stats([E.PLAYERS["Mbappé"], E.PLAYERS["Mané"]])
    scout.set_opponent("self", model)

    def play_ep(seed):
        obs, _ = scout.reset(seed=seed); done = False; steps = 0; winner = None
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = scout.step(a); steps += 1
            if term:
                winner = 0 if scout.ball[0] > E.L - E.BR - 1e-3 else 1
            done = term or trunc
        return winner, steps

    fr_seeds, sen_seeds = [], []
    for s in range(40, 900):
        w, steps = play_ep(s)
        if 25 <= steps <= 90:
            if w == 0 and len(fr_seeds) < 12:
                fr_seeds.append(s)
            elif w == 1 and len(sen_seeds) < 6:
                sen_seeds.append(s)
        if len(fr_seeds) >= 12 and len(sen_seeds) >= 6:
            break
    if not fr_seeds:
        fr_seeds = [52]
    if not sen_seeds:
        sen_seeds = fr_seeds[:1]
    # montage équilibré : 2 buts France pour 1 but Sénégal → la France gagne ~2:1
    duel_seeds, fi, si = [], 0, 0
    while fi < len(fr_seeds):
        duel_seeds.append(fr_seeds[fi]); fi += 1
        if fi < len(fr_seeds):
            duel_seeds.append(fr_seeds[fi]); fi += 1
        if si < len(sen_seeds):
            duel_seeds.append(sen_seeds[si]); si += 1
    print(f"France seeds {fr_seeds} | Senegal seeds {sen_seeds}")

    with tempfile.TemporaryDirectory() as tmp:
        n = [0]

        def save():
            pygame.image.save(surf, os.path.join(tmp, f"{n[0]:05d}.png")); n[0] += 1

        def fill(stream, frames, cap, names=("", "")):
            for _ in range(frames):
                stream.step()
                R.draw(surf, stream.env.state(), None, fonts, cap, names)
                save()

        def run_match(stream, frames, cap, names, draw=True):
            i = 0
            while i < frames:
                scored = stream.step()
                if draw:
                    R.draw(surf, stream.env.state(), stream.score, fonts, cap, names)
                    save()
                i += 1
                if scored is not None and i < frames:        # arrêt sur but + "BUT !"
                    for _ in range(min(int(0.5 * FPS), frames - i)):
                        if draw:
                            R.draw(surf, stream.env.state(), stream.score, fonts, cap, names)
                            but = fonts["huge"].render("BUT !", True, (250, 220, 60))
                            surf.blit(but, (W // 2 - but.get_width() // 2, int(0.40 * H)))
                            save()
                        i += 1

        # ---- INTRO : épisode but-France joué en entier + célébration ----
        ienv = E.Foot1v1Env(opp_mode="self", seed=7)
        ienv.set_stats([E.PLAYERS["Mbappé"], E.PLAYERS["Mané"]])
        ienv.set_opponent("self", model)
        intro_frames = 0
        obs, _ = ienv.reset(seed=fr_seeds[0]); done = False
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = ienv.step(a)
            R.draw(surf, ienv.state(), None, fonts, "", NM)
            if intro_frames < int(2.2 * FPS):
                draw_title(surf, fonts)
            save(); intro_frames += 1
            done = term or trunc
        for f in range(int(1.7 * FPS)):
            R.draw(surf, ienv.state(), [1, 0], fonts, "", NM)
            if f < 6:
                fl = pygame.Surface((W, H), pygame.SRCALPHA)
                fl.fill((255, 255, 255, 160 - f * 26)); surf.blit(fl, (0, 0))
            but = fonts["huge"].render("BUT !", True, (250, 220, 60))
            surf.blit(but, (W // 2 - but.get_width() // 2, int(0.36 * H)))
            fr = fonts["cap"].render("POUR LA FRANCE", True, R.FRANCE_C)
            surf.blit(fr, (W // 2 - fr.get_width() // 2, int(0.36 * H) + 165))
            save(); intro_frames += 1

        seg = lambda name: int(round(wav_sec(name) * FPS))
        # ---- hook / chaos / apprentissage (sans score) ----
        fill(Stream("trained", model, 200, rng), seg("hook"), "FRANCE  vs  SENEGAL")
        fill(Stream("chaos", model, 1, rng), seg("act1"), "GENERATION 1 : LE CHAOS")
        fill(Stream("trained", model, 300, rng), seg("act2"), "ELLE APPREND A JOUER")
        # ---- duel : montage de buts France (score + "BUT !" visibles) ----
        duel = Stream("trained", model, 0, rng, seeds=duel_seeds)
        run_match(duel, seg("act3_duel"), "STATS REELLES EA", NM)
        run_match(duel, seg("act3_result"), "ALLEZ LES BLEUS", NM)
        # ---- CTA : carte finale (score + stats) + question loop ----
        for _ in range(seg("cta")):
            R.draw_end(surf, fonts, list(duel.score), NM, duel.poss, duel.maxspd)
            q = fonts["cap"].render("QUELLE EQUIPE ENSUITE ?", True, (250, 220, 60))
            surf.blit(q, (W // 2 - q.get_width() // 2, H - 215))
            save()
        print(f"score duel affiché : {duel.score}")

        # ---- audio : silence (intro) + voix concaténée ----
        order = ["hook", "act1", "act2", "act3_duel", "act3_result", "cta"]
        srcs = [os.path.join(VOICE, f"{x}.wav") for x in order]
        with wave.open(srcs[0], "rb") as r0:
            params = r0.getparams()
        voice_all = os.path.join(RUNS, "voice_all.wav")
        with wave.open(voice_all, "wb") as w:
            w.setparams(params)
            sil = int(intro_frames / FPS * params.framerate)
            w.writeframes(b"\x00" * sil * params.sampwidth * params.nchannels)
            for s in srcs:
                with wave.open(s, "rb") as r:
                    w.writeframes(r.readframes(r.getnframes()))

        # ---- musique de fond originale mixée sous la voix ----
        with wave.open(voice_all, "rb") as r:
            vp = r.getparams(); raw = r.readframes(r.getnframes())
        voice = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        sr = vp.framerate
        bed = music.make_music(len(voice) / sr, sr)
        m = min(len(voice), len(bed))
        v, b = voice[:m], bed[:m]
        # ducking : musique forte quand pas de voix (intro), atténuée sous la parole
        k = max(1, int(sr * 0.05))
        env = np.convolve(np.abs(v), np.ones(k) / k, mode="same")
        env = env / (env.max() + 1e-6)
        gain = 0.12 - 0.085 * np.clip(env * 3.0, 0, 1)      # ~0.12 (silence) → ~0.035 (voix)
        gk = max(1, int(sr * 0.12))
        gain = np.convolve(gain, np.ones(gk) / gk, mode="same")
        mix = np.clip(v + b * gain, -1, 1)
        audio = os.path.join(RUNS, "audio_mix.wav")
        with wave.open(audio, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
            w.writeframes((mix * 32767).astype("<i2").tobytes())

        out = os.path.join(RUNS, "final.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS),
                        "-i", os.path.join(tmp, "%05d.png"), "-i", audio,
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                        "-shortest", out], check=True)
        print(f"Saved {out}  ({n[0]} frames ≈ {n[0]/FPS:.0f}s)")


if __name__ == "__main__":
    main()
