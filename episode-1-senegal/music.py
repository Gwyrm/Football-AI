"""Génère une piste musicale ORIGINALE (libre de droits) pour le fond de la vidéo.

Beat pop/EDM simple et énergique (progression vi-IV-I-V en Do) : basse + arpège
+ kick four-on-the-floor + charley. Synthèse numpy, aucun échantillon externe.

    make_music(duration_s, sample_rate) -> np.float32 array (mono, ~[-1, 1])
"""
from __future__ import annotations

import numpy as np

_rng = np.random.default_rng(7)


def _osc(freq, dur, sr, kind="saw", amp=0.3, atk=0.005, rel=0.06):
    t = np.linspace(0, dur, int(sr * dur), False)
    if kind == "saw":
        x = 2 * (t * freq - np.floor(0.5 + t * freq))
    elif kind == "square":
        x = np.sign(np.sin(2 * np.pi * freq * t))
    else:
        x = np.sin(2 * np.pi * freq * t)
    env = np.ones_like(x)
    a, r = int(sr * atk), int(sr * rel)
    if a > 0:
        env[:a] = np.linspace(0, 1, a)
    if r > 0:
        env[-r:] = np.linspace(1, 0, r)
    return x * env * amp


def _kick(dur, sr, amp=0.8):
    t = np.linspace(0, dur, int(sr * dur), False)
    freq = 110 * np.exp(-t * 28)
    return np.sin(2 * np.pi * freq * t) * np.exp(-t * 16) * amp


def _hat(dur, sr, amp=0.18):
    n = int(sr * dur)
    return _rng.uniform(-1, 1, n) * np.exp(-np.linspace(0, 1, n) * 55) * amp


def make_music(duration, sr, bpm=124):
    beat = 60.0 / bpm
    total = int(duration * sr) + sr
    out = np.zeros(total, dtype=np.float32)

    def place(sig, start):
        s = int(start * sr)
        if s >= total:
            return
        e = min(s + len(sig), total)
        if e > s:
            out[s:e] += sig[:e - s].astype(np.float32)

    # vi-IV-I-V en Do : Am, F, C, G — (root_bass, [notes d'accord arpégé])
    prog = [
        (110.00, [220.00, 261.63, 329.63]),   # Am
        (87.31,  [174.61, 220.00, 261.63]),   # F
        (130.81, [261.63, 329.63, 392.00]),   # C
        (98.00,  [196.00, 246.94, 293.66]),   # G
    ]
    bar = beat * 4
    t, ci = 0.0, 0
    while t < duration:
        root, notes = prog[ci % 4]
        full = ci >= 2                          # intro plus douce (2 premières mesures)
        for b in range(4):                      # basse + kick par temps
            place(_osc(root, beat * 0.92, sr, "saw", 0.28), t + b * beat)
            place(_kick(0.18, sr, 0.7 if full else 0.0), t + b * beat)
        for e in range(8):                      # arpège en croches
            place(_osc(notes[e % 3] * 2, beat * 0.45, sr, "square", 0.10), t + e * beat / 2)
            if full:
                place(_hat(0.05, sr, 0.16), t + e * beat / 2 + beat / 4)
        t += bar; ci += 1

    out = out[:int(duration * sr)]
    out = out / (np.max(np.abs(out)) + 1e-6) * 0.9
    f = int(sr * 1.0)                            # fade in/out 1 s
    out[:f] *= np.linspace(0, 1, f)
    out[-f:] *= np.linspace(1, 0, f)
    return out
