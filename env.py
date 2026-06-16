"""1v1 mini-foot — environnement 2D minimal (gymnasium) pour PPO / self-play.

Deux ronds (un par équipe) + une balle, vue de dessus, terrain stylisé. AUCUN
geste n'est codé : l'agent ne reçoit qu'une récompense (faire avancer la balle
vers le but adverse, marquer) et apprend par renforcement. Le tir / dribble
émerge du simple contact rond↔balle.

L'agent appris est TOUJOURS le côté 0 et attaque vers +x. L'adversaire (côté 1)
est piloté par l'environnement : `static`, `scripted`, ou une politique PPO
(self-play). Pour le côté 1, l'observation est *miroir* (il se voit attaquer +x
lui aussi), donc une seule et même politique peut jouer les deux camps.
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

# --- géométrie terrain (unités normalisées) ---
L, W = 1.0, 0.62          # longueur (x, sens d'attaque) × largeur (y)
GOAL_H = 0.36             # ouverture du but (large → un défenseur-point ne couvre pas tout)
PR, BR = 0.026, 0.018     # rayons joueur / balle
CREASE = 0.13             # zone interdite devant SON but → pas de camping sur la ligne

# --- physique ---
DT = 1 / 30
P_ACCEL, P_FRICTION, P_MAX = 2.6, 0.86, 0.75
B_FRICTION, KICK = 0.985, 1.1   # tirs plus rapides → dangereux à distance
VEL_REF = 1.2             # normalisation des vitesses dans l'observation

# --- épisode / récompense ---
MAX_STEPS = 400           # ~13 s à 30 fps
GOAL_R = 3.0              # but marqué (asymétrie : marquer >> encaisser → on attaque)
CONCEDE_R = 0.8           # but encaissé (peu coûteux → pas d'incitation à se terrer)
SHAPE = 1.0              # potentiel : balle qui se rapproche du but adverse
APPROACH = 0.3            # potentiel : agent qui se rapproche de la balle (bootstrap)
TOUCH = 0.02              # bonus de contact avec la balle
TIME_PEN = 0.0005         # petit malus par pas (incite à conclure)


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v * 0.0


class Foot1v1Env(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, opp_mode="scripted", opp_policy=None, seed=0):
        super().__init__()
        self.opp_mode = opp_mode
        self.opp_policy = opp_policy
        self.rng = np.random.default_rng(seed)
        self.observation_space = spaces.Box(-3.0, 3.0, (16,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.t = 0

    def set_opponent(self, mode, policy=None):
        """Bascule l'adversaire (utilisé par le self-play)."""
        self.opp_mode, self.opp_policy = mode, policy

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        cy = W / 2
        self.p0 = np.array([L * 0.25, cy]) + self.rng.normal(0, 0.03, 2)
        self.p1 = np.array([L * 0.75, cy]) + self.rng.normal(0, 0.03, 2)
        self.v0, self.v1 = np.zeros(2), np.zeros(2)
        self.ball = np.array([L / 2, cy]) + self.rng.normal(0, 0.02, 2)
        self.vb = np.zeros(2)
        if self.opp_mode == "static":
            # garé dans un coin → but laissé ouvert (warmup propre)
            self.p1 = np.array([L * 0.9, W * 0.85])
        self._clip_players()
        self.prev_d = self._goal_dist()
        self.prev_ad = float(np.linalg.norm(self.ball - self.p0))
        return self._obs(0), {}

    # ---------------------------------------------------------------- helpers
    def _goal_dist(self):
        return float(np.linalg.norm(self.ball - np.array([L, W / 2])))

    def _clip_players(self):
        for p in (self.p0, self.p1):
            p[0] = np.clip(p[0], PR, L - PR)
            p[1] = np.clip(p[1], PR, W - PR)

    def _mirror_obs(self, me, vme, opp, vopp, attack_x):
        """Observation égocentrique, attaque toujours vers +x (miroir si besoin)."""
        flip = attack_x != L
        fx = (lambda a: L - a) if flip else (lambda a: a)
        fvx = (lambda a: -a) if flip else (lambda a: a)
        P = lambda p: np.array([fx(p[0]), p[1]])
        V = lambda v: np.array([fvx(v[0]), v[1]])
        me_, opp_, b_ = P(me), P(opp), P(self.ball)
        vme_, vopp_, vb_ = V(vme), V(vopp), V(self.vb)
        goal = np.array([L, W / 2])
        return np.concatenate([
            [me_[0] / L, me_[1] / W], vme_ / VEL_REF,
            [opp_[0] / L, opp_[1] / W], vopp_ / VEL_REF,
            [b_[0] / L, b_[1] / W], vb_ / VEL_REF,
            (b_ - me_) / np.array([L, W]),
            (goal - b_) / np.array([L, W]),
        ]).astype(np.float32)

    def _obs(self, side):
        if side == 0:
            return self._mirror_obs(self.p0, self.v0, self.p1, self.v1, L)
        return self._mirror_obs(self.p1, self.v1, self.p0, self.v0, 0.0)

    def _scripted_real(self, side):
        """Défenseur simple : se place entre la balle et son propre but."""
        p = self.p0 if side == 0 else self.p1
        own_goal = np.array([0.0 if side == 0 else L, W / 2])
        target = 0.55 * self.ball + 0.45 * own_goal
        return _unit(target - p)

    def _opp_action_real(self):
        if self.opp_mode == "static":
            return np.zeros(2)
        if self.opp_mode == "scripted":
            return self._scripted_real(1)
        # self-play : politique vue côté 1 (miroir) → on dé-miroir l'action en x
        obs1 = self._obs(1)
        if hasattr(self.opp_policy, "predict"):
            a, _ = self.opp_policy.predict(obs1, deterministic=True)
        else:
            a = self.opp_policy(obs1)
        a = np.asarray(a, float)
        return np.array([-a[0], a[1]])

    def _integrate_player(self, p, v, accel, own_goal_x):
        v += accel * P_ACCEL * DT
        v *= P_FRICTION
        sp = float(np.linalg.norm(v))
        if sp > P_MAX:
            v *= P_MAX / sp
        p += v * DT
        for k, hi in ((0, L), (1, W)):
            if p[k] < PR:
                p[k], v[k] = PR, v[k] * -0.3
            elif p[k] > hi - PR:
                p[k], v[k] = hi - PR, v[k] * -0.3
        # interdit de camper devant SON propre but → repoussé au bord de la zone
        own = np.array([own_goal_x, W / 2])
        d = p - own
        dist = float(np.linalg.norm(d))
        if dist < CREASE:
            p[:] = own + (d / dist if dist > 1e-9 else np.array([1.0, 0.0])) * CREASE

    def _kick(self, p, v):
        d = self.ball - p
        dist = float(np.linalg.norm(d))
        if dist < PR + BR:
            dirn = _unit(d) if dist > 1e-9 else np.array([1.0, 0.0])
            self.vb = dirn * KICK + 0.5 * v
            self.ball = p + dirn * (PR + BR + 1e-3)
            return True
        return False

    # ------------------------------------------------------------------- step
    def step(self, action):
        action = np.clip(np.asarray(action, float), -1, 1)
        a1 = self._opp_action_real()
        self._integrate_player(self.p0, self.v0, action, 0.0)  # côté 0 défend x=0
        self._integrate_player(self.p1, self.v1, a1, L)        # côté 1 défend x=L
        touched = self._kick(self.p0, self.v0)
        self._kick(self.p1, self.v1)

        self.ball += self.vb * DT
        self.vb *= B_FRICTION
        if self.ball[1] < BR:
            self.ball[1], self.vb[1] = BR, self.vb[1] * -0.7
        elif self.ball[1] > W - BR:
            self.ball[1], self.vb[1] = W - BR, self.vb[1] * -0.7

        reward, terminated = -TIME_PEN, False
        in_mouth = (W / 2 - GOAL_H / 2) < self.ball[1] < (W / 2 + GOAL_H / 2)
        if self.ball[0] > L - BR:                 # côté droit = but de l'agent
            if in_mouth:
                reward, terminated = reward + GOAL_R, True
            else:
                self.ball[0], self.vb[0] = L - BR, self.vb[0] * -0.7
        elif self.ball[0] < BR:                   # côté gauche = but encaissé
            if in_mouth:
                reward, terminated = reward - CONCEDE_R, True
            else:
                self.ball[0], self.vb[0] = BR, self.vb[0] * -0.7

        d = self._goal_dist()
        reward += SHAPE * (self.prev_d - d)
        self.prev_d = d
        ad = float(np.linalg.norm(self.ball - self.p0))
        reward += APPROACH * (self.prev_ad - ad)
        self.prev_ad = ad
        if touched:
            reward += TOUCH

        self.t += 1
        truncated = self.t >= MAX_STEPS
        return self._obs(0), float(reward), terminated, truncated, {}

    def state(self):
        """Pour le rendu : positions brutes."""
        return dict(p0=self.p0.copy(), p1=self.p1.copy(), ball=self.ball.copy())
