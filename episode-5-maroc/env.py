"""Épisode 5 — mini-foot 2v2 (1 attaquant + 1 gardien par équipe) pour la
NEUROÉVOLUTION (moteur Petri).

Différences clés vs l'épisode 1 :
  - le **ballon colle au porteur** (dribble) ; il change de main par un **duel
    stat + dé** (50-50 si stats égales) ;
  - le porteur **tire** quand son cerveau le décide ;
  - les **gardiens** sont une règle latérale gauche/droite (pas d'IA).

Les DEUX attaquants partagent le même cerveau (miroir pour le côté 1). France et
Maroc ne diffèrent que par leurs STATS (le duel/les tirs/les gardiens) — comme ça
« même style = 50-50 ». L'action d'un attaquant = (ax, ay, shoot).
"""
from __future__ import annotations

import numpy as np

# --- géométrie (unités normalisées, x = axe d'attaque, y = largeur) ---
L, W = 1.0, 0.62
GOAL_H = 0.34             # ouverture du but
PR, BR = 0.028, 0.018     # rayons attaquant / balle
KLINE = 0.05              # distance gardien ↔ sa ligne de but
DT = 1 / 30

# --- physique ---
P_FRICTION = 0.86
B_FRICTION = 0.984        # frottement du ballon libre
VEL_REF = 1.2
CAPTURE = 0.055           # rayon de récupération d'un ballon libre
DUEL_CONTACT = 0.052      # distance de déclenchement d'un duel
DUEL_CD = 9               # cooldown (pas) après un duel
DUEL_K = 6.0              # pente de la sigmoïde du duel (dribble - tacle)
SHOOT_TH = 0.35           # seuil de la sortie « tir »
SHOOT_CD = 6

MAX_STEPS = 360           # ~12 s à 30 fps

# --- stats (notes EA FC : attaquant pace/shoot/dribble/tacle,
#     gardien reflexes/allonge) ---
ATT = {
    "Mbappé":    (97, 90, 92, 34),
    "En-Nesyri": (80, 83, 75, 42),
}
GK = {
    "Maignan": (88, 84),   # réflexes, allonge (diving/positioning)
    "Bounou":  (86, 85),   # excellent (héros 2022) → tension : Maroc solide
}


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v * 0.0


def att_phys(pace, shoot, dribble, tackle):
    """Notes [30..99] → grandeurs de jeu."""
    n = lambda s, lo=70, hi=99: float(np.clip((s - lo) / (hi - lo), 0, 1))
    return dict(
        pmax=0.55 + n(pace) * 0.42,       # vitesse max
        accel=2.4 + n(dribble) * 1.0,     # agilité
        shot=1.5 + n(shoot) * 0.9,        # puissance de frappe
        aim=0.02 + (1 - n(shoot)) * 0.12,  # dispersion du tir (moins = mieux)
        dribble=0.30 + n(dribble) * 0.65,  # garde le ballon en duel
        tackle=0.30 + n(tackle, 30, 90) * 0.55,  # récupère en duel
    )


def gk_phys(reflexes, allonge):
    n = lambda s: float(np.clip((s - 60) / 39, 0, 1))
    return dict(vmax=0.55 + n(reflexes) * 0.55,     # vitesse latérale
                reach=0.055 + n(allonge) * 0.055)   # portée d'arrêt


class MatchEnv:
    """Un match 2v2. `step(a0, a1)` avance d'un pas ; les attaquants sont pilotés
    de l'extérieur (cerveaux), les gardiens en interne."""

    def __init__(self, att0="Mbappé", att1="En-Nesyri", gk0="Maignan",
                 gk1="Bounou", seed=0):
        self.rng = np.random.default_rng(seed)
        self.att = [att_phys(*ATT[att0]), att_phys(*ATT[att1])]
        self.gkp = [gk_phys(*GK[gk0]), gk_phys(*GK[gk1])]
        self.names = (att0, att1, gk0, gk1)

    # ------------------------------------------------------------------ reset
    def reset(self, kickoff=None):
        self.t = 0
        self.score = [0, 0]
        self.poss = [0, 0]
        self.maxspd = [0.0, 0.0]
        if kickoff is None:
            kickoff = int(self.rng.integers(2))
        self._kickoff(kickoff)
        return self.obs(0), self.obs(1)

    def _kickoff(self, possession):
        """Place le ballon au centre et donne la possession à `possession`."""
        by = float(self.rng.uniform(0.30, 0.70)) * W
        self.ball = np.array([L / 2, by])
        self.vb = np.zeros(2)
        self.p = [np.array([L * 0.30, by]), np.array([L * 0.70, by])]
        self.v = [np.zeros(2), np.zeros(2)]
        self.gk = [np.array([KLINE, W / 2]), np.array([L - KLINE, W / 2])]
        self.carrier = possession
        self.last_shot = -1
        self.recap_lock = -1
        self.duel_cd = self.shoot_cd = self.recap_cd = 0

    # ------------------------------------------------------- observation
    def obs(self, side):
        """Égocentrique, attaque toujours vers +x (miroir pour le côté 1)."""
        flip = side == 1
        fx = (lambda a: L - a) if flip else (lambda a: a)
        fvx = (lambda a: -a) if flip else (lambda a: a)
        P = lambda q: np.array([fx(q[0]), q[1]])
        V = lambda w: np.array([fvx(w[0]), w[1]])
        me, opp = P(self.p[side]), P(self.p[1 - side])
        vme = V(self.v[side])
        b = P(self.ball)
        gk_opp = P(self.gk[1 - side])       # le gardien que j'attaque
        goal = np.array([L, W / 2])
        have = 1.0 if self.carrier == side else 0.0
        opp_has = 1.0 if self.carrier == (1 - side) else 0.0
        aligned = 1.0 if abs(me[1] - W / 2) < GOAL_H / 2 else 0.0
        return np.array([
            me[0] / L, me[1] / W, vme[0] / VEL_REF, vme[1] / VEL_REF,
            b[0] / L, b[1] / W,
            (b[0] - me[0]) / L, (b[1] - me[1]) / W,
            float(np.linalg.norm(b - me)),
            have, opp_has,
            (opp[0] - me[0]) / L, (opp[1] - me[1]) / W,
            (gk_opp[1] - me[1]) / W,
            (goal[0] - me[0]) / L, aligned,
        ], dtype=np.float32)

    # ------------------------------------------------------------ dynamique
    def _move_att(self, i, ax, ay):
        a = self.att[i]
        acc = np.array([ax, ay], float)
        if i == 1:                          # repère monde : le côté 1 attaque -x
            acc[0] = -acc[0]
        n = float(np.linalg.norm(acc))
        if n > 1:
            acc /= n
        v = self.v[i]
        v += acc * a["accel"] * DT
        v *= P_FRICTION
        sp = float(np.linalg.norm(v))
        if sp > a["pmax"]:
            v *= a["pmax"] / sp
        self.maxspd[i] = max(self.maxspd[i], sp)
        self.p[i] = self.p[i] + v * DT
        q = self.p[i]
        q[0] = np.clip(q[0], PR, L - PR)
        q[1] = np.clip(q[1], PR, W - PR)

    def _move_gk(self, i):
        """Gardien : suit le X… pardon, le Y du ballon (gauche/droite), borné."""
        g = self.gkp[i]
        target_y = np.clip(self.ball[1], W / 2 - GOAL_H / 2, W / 2 + GOAL_H / 2)
        dy = np.clip(target_y - self.gk[i][1], -g["vmax"] * DT, g["vmax"] * DT)
        self.gk[i][1] += dy

    def _duel(self, carrier, challenger):
        """Duel stat + dé. Renvoie True si le porteur GARDE le ballon."""
        pc = self.att[carrier]["dribble"]
        tc = self.att[challenger]["tackle"]
        p_keep = _sig(DUEL_K * (pc - tc))       # 0.5 si dribble == tacle
        return float(self.rng.random()) < p_keep

    def step(self, a0, a1):
        self.t += 1
        acts = [a0, a1]
        for i in (0, 1):
            self._move_att(i, float(acts[i][0]), float(acts[i][1]))
        self._move_gk(0)
        self._move_gk(1)
        self.duel_cd = max(0, self.duel_cd - 1)
        self.shoot_cd = max(0, self.shoot_cd - 1)
        self.recap_cd = max(0, self.recap_cd - 1)
        info = {"goal": None, "duel": None, "shot": False, "save": None}

        # --- possession ---
        if self.carrier >= 0:
            c = self.carrier
            # le ballon colle au porteur, poussé dans sa direction de course
            dirc = _unit(self.v[c]) if float(np.linalg.norm(self.v[c])) > 0.12 \
                else _unit(np.array([1.0 if c == 0 else -1.0, 0.0]))
            self.ball = self.p[c] + dirc * (PR + BR)
            self.vb = self.v[c].copy()
            self.poss[c] += 1
            # duel : l'autre attaquant au contact tente de récupérer
            other = 1 - c
            if self.duel_cd == 0 and \
                    float(np.linalg.norm(self.p[other] - self.p[c])) < DUEL_CONTACT:
                self.duel_cd = DUEL_CD
                keep = self._duel(c, other)
                info["duel"] = (c if keep else other, keep)
                if not keep:                       # récupération
                    self.carrier = other
                    # petit recul du perdant
                    self.p[c] = self.p[c] - _unit(self.p[other] - self.p[c]) * 0.03
            # tir : le cerveau du porteur décide
            if self.shoot_cd == 0 and float(acts[c][2]) > SHOOT_TH:
                self._shoot(c)
                info["shot"] = True
        else:
            # ballon libre : physique + récupération par le plus proche
            self.ball = self.ball + self.vb * DT
            self.vb *= B_FRICTION
            for k, hi in ((1, W),):                # rebond sur les touches
                if self.ball[k] < BR:
                    self.ball[k], self.vb[k] = BR, self.vb[k] * -0.7
                elif self.ball[k] > hi - BR:
                    self.ball[k], self.vb[k] = hi - BR, self.vb[k] * -0.7
            d = [float(np.linalg.norm(self.ball - self.p[i])) for i in (0, 1)]
            elig = [i for i in (0, 1) if not (i == self.recap_lock and self.recap_cd > 0)]
            elig.sort(key=lambda i: d[i])
            if elig and d[elig[0]] < CAPTURE:
                near = elig[0]
                if len(elig) > 1 and d[elig[1]] < CAPTURE and self.duel_cd == 0:
                    self.duel_cd = DUEL_CD
                    near = near if self._duel(near, elig[1]) else elig[1]
                self.carrier = near
                self.last_shot = -1

        # --- but / arrêt du gardien ---
        g = self._goal_check()
        if g is not None:
            info["goal"] = g
            if g.get("scorer") is not None:
                self._kickoff(1 - g["scorer"])     # l'équipe encaissée relance
        obs = (self.obs(0), self.obs(1))
        done = self.t >= MAX_STEPS
        return obs, info, done

    def _shoot(self, c):
        self.shoot_cd = SHOOT_CD
        a = self.att[c]
        gx = L if c == 0 else 0.0
        gk = self.gk[1 if c == 0 else 0]        # gardien qui défend la cible
        half = GOAL_H / 2 * 0.85
        target_y = W / 2 - half if gk[1] >= W / 2 else W / 2 + half  # coin opposé
        goal = np.array([gx, target_y])
        aim = _unit(goal - self.p[c])
        ang = np.arctan2(aim[1], aim[0]) + float(self.rng.normal(0, a["aim"]))
        self.vb = np.array([np.cos(ang), np.sin(ang)]) * a["shot"]
        self.ball = self.p[c] + aim * (PR + BR + 1e-3)
        self.carrier = -1
        self.last_shot = c
        self.recap_lock, self.recap_cd = c, 12   # le tireur ne reprend pas sa balle

    def _goal_check(self):
        """Gère les deux lignes de but (arrêt gardien / but)."""
        in_mouth = (W / 2 - GOAL_H / 2) < self.ball[1] < (W / 2 + GOAL_H / 2)
        # côté 0 attaque x=L (but défendu par gk1) ; côté 1 attaque x=0 (gk0)
        for scorer, line, gkside, sign in ((0, L, 1, 1), (1, 0.0, 0, -1)):
            crossed = (self.ball[0] > line - BR) if sign == 1 else (self.ball[0] < line + BR)
            near_line = abs(self.ball[0] - line) < KLINE + BR
            if self.carrier < 0 and near_line and in_mouth:
                # arrêt possible du gardien
                if abs(self.gk[gkside][1] - self.ball[1]) < self.gkp[gkside]["reach"]:
                    self.vb[0] *= -0.6              # dégagement
                    self.ball[0] = line + (-1 if sign == 1 else 1) * (KLINE + BR)
                    return None if not crossed else {"save": gkside}
            if crossed:
                if in_mouth and self.carrier < 0:
                    self.score[scorer] += 1
                    return {"scorer": scorer}
                # sinon : rebond / remise
                self.ball[0] = line + (-1 if sign == 1 else 1) * BR
                self.vb[0] *= -0.7
        return None

    def state(self):
        return dict(p0=self.p[0].copy(), p1=self.p[1].copy(),
                    gk0=self.gk[0].copy(), gk1=self.gk[1].copy(),
                    ball=self.ball.copy(), carrier=self.carrier,
                    score=list(self.score))
