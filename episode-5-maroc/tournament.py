"""Tournoi CdM 2026 joué par les IA : 4 quarts (bracket réel, une fois les 8es
terminés) → 2 demies → finale. Chaque équipe = son meilleur attaquant + gardien
(notes EA). Le cerveau (neuroévolution) est partagé ; seules les stats changent.
Les nuls se départagent aux tirs au but (stats gardien/tireur + dé).

    python tournament.py            # simule et affiche le bracket
"""
from __future__ import annotations

import pickle

import numpy as np

import env as E
import evo

# --- effectifs : attaquant (pace, shoot, dribble, tackle) + gardien (reflexes, allonge)
E.ATT.update({
    "Mbappé": (97, 90, 92, 34), "En-Nesyri": (80, 83, 75, 42),
    "Yamal": (86, 80, 91, 38), "De Bruyne": (74, 88, 87, 55),
    "Haaland": (89, 93, 80, 42), "Bellingham": (81, 86, 88, 60),
    "Messi": (80, 89, 94, 28), "Salah": (89, 87, 88, 40),
    "Embolo": (84, 80, 80, 46), "Diaz": (91, 83, 86, 46),
})
E.GK.update({
    "Maignan": (88, 84), "Bounou": (86, 85), "U. Simon": (85, 83),
    "Courtois": (90, 89), "Nyland": (80, 78), "Pickford": (84, 82),
    "E. Martinez": (87, 86), "El Shenawy": (79, 77), "Sommer": (84, 83),
    "Vargas": (77, 75),
})

# équipe -> (attaquant, gardien) ; + nom d'affichage FR
TEAMS = {
    "France": ("Mbappé", "Maignan"), "Morocco": ("En-Nesyri", "Bounou"),
    "Spain": ("Yamal", "U. Simon"), "Belgium": ("De Bruyne", "Courtois"),
    "Norway": ("Haaland", "Nyland"), "England": ("Bellingham", "Pickford"),
    "Argentina": ("Messi", "E. Martinez"), "Egypt": ("Salah", "El Shenawy"),
    "Switzerland": ("Embolo", "Sommer"), "Colombia": ("Diaz", "Vargas"),
}
FR = {"France": "FRANCE", "Morocco": "MAROC", "Spain": "ESPAGNE",
      "Belgium": "BELGIQUE", "Norway": "NORVÈGE", "England": "ANGLETERRE",
      "Argentina": "ARGENTINE", "Egypt": "ÉGYPTE", "Switzerland": "SUISSE",
      "Colombia": "COLOMBIE"}


def make_env(tA, tB, seed):
    aA, gA = TEAMS[tA]
    aB, gB = TEAMS[tB]
    m = E.MatchEnv(att0=aA, att1=aB, gk0=gA, gk1=gB, seed=seed)
    m.reset()
    return m


def play_regulation(brain, tA, tB, seed, steps=E.MAX_STEPS):
    m = make_env(tA, tB, seed)
    for _ in range(steps):
        m.step(evo.act(brain, m, 0), evo.act(brain, m, 1))
    return m.score[0], m.score[1]


def _pen_prob(att, gk):
    """Proba de marquer un penalty : tir de l'attaquant vs réflexes du gardien."""
    shoot = E.ATT[TEAMS_att(att)][1]
    ref = E.GK[gk][0]
    return float(np.clip(0.78 + (shoot - 82) / 120 - (ref - 82) / 130, 0.45, 0.95))


def TEAMS_att(team):
    return TEAMS[team][0]


def shootout(tA, tB, seed):
    """Départage déterministe (seed par match) -> (vainqueur, (pa, pb))."""
    rng = np.random.default_rng(seed * 7 + 1)
    pa = _pen_prob(tA, TEAMS[tB][1])
    pb = _pen_prob(tB, TEAMS[tA][1])
    a = b = 0
    for k in range(5):                       # 5 tirs chacun
        a += rng.random() < pa
        b += rng.random() < pb
    while a == b:                            # mort subite
        ga = rng.random() < pa
        gb = rng.random() < pb
        a += ga; b += gb
        if ga != gb:
            break
    return (tA if a > b else tB), (a, b)


def play_match(brain, tA, tB, seed):
    ga, gb = play_regulation(brain, tA, tB, seed)
    if ga != gb:
        return dict(a=tA, b=tB, ga=ga, gb=gb, win=tA if ga > gb else tB,
                    tab=None, seed=seed)
    win, (pa, pb) = shootout(tA, tB, seed)
    return dict(a=tA, b=tB, ga=ga, gb=gb, win=win, tab=(pa, pb), seed=seed)


def simulate(brain, seed=0):
    R = {}
    R["qf"] = [play_match(brain, "France", "Morocco", seed + 1),
               play_match(brain, "Spain", "Belgium", seed + 2),
               play_match(brain, "Norway", "England", seed + 3),
               play_match(brain, "Argentina", "Switzerland", seed + 4)]
    w = [m["win"] for m in R["qf"]]
    R["sf"] = [play_match(brain, w[0], w[1], seed + 5),
               play_match(brain, w[2], w[3], seed + 6)]
    fw = [m["win"] for m in R["sf"]]
    R["final"] = play_match(brain, fw[0], fw[1], seed + 7)
    R["champion"] = R["final"]["win"]
    return R


def _fmt(m):
    s = f"{FR[m['a']]} {m['ga']}-{m['gb']} {FR[m['b']]}"
    if m["tab"]:
        s += f"  (t.a.b. {m['tab'][0]}-{m['tab'][1]})"
    return s + f"  -> {FR[m['win']]}"


def main():
    with open("runs/champions.pkl", "rb") as f:
        brain = evo.Genome.unpack(pickle.load(f)[-1])
    R = simulate(brain, seed=0)
    print("== QUARTS =="); [print("  " + _fmt(m)) for m in R["qf"]]
    print("== DEMIES =="); [print("  " + _fmt(m)) for m in R["sf"]]
    print("== FINALE =="); print("  " + _fmt(R["final"]))
    print(f"\n*** CHAMPION : {FR[R['champion']]} ***")


if __name__ == "__main__":
    main()
