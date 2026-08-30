"""Neuroévolution des attaquants — noyau repris de Petri (`petri/genome.py`) :
réseau = génome (MLP numpy pur), crossover uniforme poids-à-poids + mutation
gaussienne masquée, gène `hue` de lignée hérité. Petri fait de la sélection
écologique en temps continu ; ici on ajoute la **boucle générationnelle** (jouer
des matchs → fitness → top-k → repeupler) que Petri n'a pas.

Un SEUL cerveau partagé (miroir pour le côté 1). France/Maroc ne diffèrent que
par les stats (duel, tir, gardiens). Sorties du cerveau : (ax, ay, shoot).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import env as E

N_IN, N_HID, N_OUT = 16, 18, 3     # obs(16) → caché(18) → (ax, ay, shoot)


@dataclass
class Cfg:
    pop: int = 48
    n_gen: int = 60
    elite_frac: float = 0.20
    eval_eps: int = 5              # matchs courts par évaluation
    mutation_rate: float = 0.12
    mutation_sigma: float = 0.35
    hue_mutation: float = 0.02
    self_play_from: int = 999      # adversaire scripté (arc « progrès vs référence »)


class Genome:
    """MLP + génétique (repris de Petri, I/O adaptés au foot)."""
    __slots__ = ("w1", "b1", "w2", "b2", "hue", "lineage")

    def __init__(self, w1, b1, w2, b2, hue, lineage):
        self.w1, self.b1, self.w2, self.b2 = w1, b1, w2, b2
        self.hue = hue % 1.0
        self.lineage = lineage

    @classmethod
    def random(cls, rng, lineage=0):
        return cls(rng.normal(0, 0.8, (N_IN, N_HID)), rng.normal(0, 0.5, N_HID),
                   rng.normal(0, 0.8, (N_HID, N_OUT)), rng.normal(0, 0.5, N_OUT),
                   rng.random(), lineage)

    def forward(self, x):
        h = np.tanh(x @ self.w1 + self.b1)
        o = h @ self.w2 + self.b2
        return np.tanh(o[0]), np.tanh(o[1]), 1.0 / (1.0 + np.exp(-o[2]))

    def crossover(self, other, rng, cfg):
        arrs = [np.where(rng.random(a.shape) < 0.5, a, b) for a, b in
                ((self.w1, other.w1), (self.b1, other.b1),
                 (self.w2, other.w2), (self.b2, other.b2))]
        hue = (self.hue if rng.random() < 0.5 else other.hue) + rng.normal(0, cfg.hue_mutation)
        child = Genome(*arrs, hue=hue, lineage=self.lineage)
        child._mutate(rng, cfg)
        return child

    def _mutate(self, rng, cfg):
        for arr in (self.w1, self.b1, self.w2, self.b2):
            m = rng.random(arr.shape) < cfg.mutation_rate
            arr += m * rng.normal(0, cfg.mutation_sigma, arr.shape)

    # --- sérialisation ---
    def pack(self):
        return dict(w1=self.w1, b1=self.b1, w2=self.w2, b2=self.b2,
                    hue=np.array([self.hue]), lineage=np.array([self.lineage]))

    @classmethod
    def unpack(cls, d):
        return cls(d["w1"], d["b1"], d["w2"], d["b2"],
                   float(d["hue"][0]), int(d["lineage"][0]))


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v * 0.0


def scripted(env, side):
    """Adversaire de référence (repère canonique attaque +x)."""
    me, ball = env.p[side], env.ball
    to_canon = 1.0 if side == 0 else -1.0
    goal = np.array([E.L if side == 0 else 0.0, E.W / 2])
    if env.carrier == side:
        d = _unit(goal - me)
        aligned = abs(me[1] - E.W / 2) < E.GOAL_H / 2 and abs(me[0] - goal[0]) < 0.32
        return np.array([d[0] * to_canon, d[1], 1.0 if aligned else 0.0])
    d = _unit(ball - me)
    return np.array([d[0] * to_canon, d[1], 0.0])


def act(brain, env, side):
    if brain is None:
        return scripted(env, side)
    ax, ay, sh = brain.forward(env.obs(side))
    return np.array([ax, ay, sh])


def play_match(brain0, brain1, seed, n_eps):
    """brain0 = candidat (côté 0). Renvoie la fitness du côté 0."""
    g0 = g1 = shots_on = 0
    poss0 = poss_tot = 0
    territory = 0.0
    wall = 0
    steps = 0
    for ep in range(n_eps):
        env = E.MatchEnv(seed=seed * 97 + ep)
        env.reset()
        while True:
            a0 = act(brain0, env, 0)
            a1 = act(brain1, env, 1)
            _, info, done = env.step(a0, a1)
            steps += 1
            territory += env.ball[0] / E.L        # 1 = contre la cage adverse
            y0 = env.p[0][1]                       # anti-mur : évite les touches
            if y0 < 0.10 or y0 > E.W - 0.10:
                wall += 1
            if env.carrier == 0:
                poss0 += 1
            if env.carrier >= 0:
                poss_tot += 1
            gi = info["goal"]
            if gi:
                if gi.get("scorer") == 0:
                    g0 += 1; shots_on += 1
                elif gi.get("scorer") == 1:
                    g1 += 1
                elif gi.get("save") == 1:         # arrêt du gardien maroc = tir cadré FR
                    shots_on += 1
            if done:
                break
    poss_frac = poss0 / (poss_tot + 1e-9)
    terr = territory / (steps + 1e-9)
    wall_frac = wall / (steps + 1e-9)
    return (5.0 * g0 - 2.0 * g1 + 0.6 * shots_on + 1.0 * poss_frac
            + 0.8 * terr - 1.2 * wall_frac)


def evolve(cfg=Cfg(), seed=0, log=print):
    rng = np.random.default_rng(seed)
    pop = [Genome.random(rng, lineage=i) for i in range(cfg.pop)]
    n_elite = max(2, int(cfg.pop * cfg.elite_frac))
    champions = []          # meilleur génome de chaque génération (pour la vidéo)
    history = []
    best_prev = None
    for gen in range(cfg.n_gen):
        opp = None if gen < cfg.self_play_from else best_prev
        scores = np.array([play_match(g, opp, seed=gen * 1000 + i, n_eps=cfg.eval_eps)
                           for i, g in enumerate(pop)])
        order = np.argsort(-scores)
        elite = [pop[i] for i in order[:n_elite]]
        best = elite[0]
        best_prev = best
        champions.append(best)
        # métrique lignée : concentration (part de la lignée dominante dans l'élite)
        lins = [g.lineage for g in elite]
        dom = max(set(lins), key=lins.count)
        history.append(dict(gen=gen, best=float(scores[order[0]]),
                            mean=float(scores.mean()),
                            lineages=len(set(g.lineage for g in pop)),
                            dom_share=lins.count(dom) / len(lins)))
        log(f"gen {gen:3d}  best {scores[order[0]]:6.2f}  moy {scores.mean():6.2f}  "
            f"lignées {history[-1]['lineages']:2d}  dom {history[-1]['dom_share']:.0%}")
        children = list(elite)
        while len(children) < cfg.pop:
            a, b = (elite[int(rng.integers(n_elite))] for _ in range(2))
            children.append(a.crossover(b, rng, cfg))
        pop = children
    return champions, history
