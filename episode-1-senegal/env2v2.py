"""2v2 mini-foot — env 2D multi-agent (gymnasium) avec RÔLES, pour self-play PPO.

Quatre ronds (2 par équipe) + une balle, vue de dessus. Chaque équipe a un
ATTAQUANT (va au ballon, marque) et un DÉFENSEUR (reste entre la balle et son
but). Le rôle est encodé dans l'observation et a sa propre récompense, donc une
seule politique PARTAGÉE produit deux comportements distincts.

SB3 entraîne un joueur de l'équipe 0 — alterné chaque épisode entre l'attaquant
et le défenseur — pour que la politique apprenne les DEUX rôles. Les 3 autres
ronds sont pilotés en interne par la même politique (self-play) ou statiques.

Réglages anti-stalemate (1v1) + rééquilibrage 2v2 : zone interdite devant son but,
récompense asymétrique, but étroit, frappe atténuée. Anti-agglutination renforcée.

Rôles : pid 0,2 = attaquant ; pid 1,3 = défenseur. team0 = {0,1}, team1 = {2,3}.
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

# --- géométrie / physique ---
L, W = 1.0, 0.62
GOAL_H = 0.34             # ré-élargi : avec 2 défenseurs actifs, 0.28 = 0-0
PR, BR = 0.026, 0.018
CREASE = 0.13
DT = 1 / 30
P_ACCEL, P_FRICTION = 2.6, 0.86
P_MAX_ATT, P_MAX_DEF = 0.82, 0.60   # attaquant plus rapide → peut déborder le défenseur
B_FRICTION, KICK = 0.985, 1.05   # frappe re-renforcée → tirs dangereux malgré la défense
VEL_REF = 1.2

# --- épisode / récompense ---
MAX_STEPS = 450
GOAL_R, CONCEDE_R = 3.0, 0.9      # offense re-favorisée pour rouvrir le score
SHAPE = 1.0               # potentiel d'équipe : balle → but adverse
APPROACH = 0.3            # attaquant : se rapproche du ballon
DEF_POS = 0.5            # défenseur : tient sa position de couverture
DEF_FWD_PEN = 0.02       # défenseur : pénalité s'il monte trop haut
TOUCH = 0.02
TIME_PEN = 0.0005
CLUMP_D = 0.22           # anti-agglutination renforcée
CLUMP_PEN = 0.02

MATE = {0: 1, 1: 0, 2: 3, 3: 2}
OPPS = {0: (2, 3), 1: (2, 3), 2: (0, 1), 3: (0, 1)}
ATTACKERS = (0, 2)        # les autres (1, 3) sont défenseurs


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v * 0.0


class Foot2v2Env(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, mode="self", policy=None, seed=0):
        super().__init__()
        self.mode = mode
        self.policy = policy
        self.rng = np.random.default_rng(seed)
        self.observation_space = spaces.Box(-3.0, 3.0, (25,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.t = 0
        self.ctrl = 0

    def set_policy(self, mode, policy=None):
        self.mode, self.policy = mode, policy

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        cy = W / 2
        self.P = [np.array([L * 0.30, cy - 0.16]), np.array([L * 0.30, cy + 0.16]),
                  np.array([L * 0.70, cy - 0.16]), np.array([L * 0.70, cy + 0.16])]
        self.P = [p + self.rng.normal(0, 0.03, 2) for p in self.P]
        self.V = [np.zeros(2) for _ in range(4)]
        self.ball = np.array([L / 2, cy]) + self.rng.normal(0, 0.02, 2)
        self.vb = np.zeros(2)
        self._clip()
        # SB3 contrôle l'attaquant (0) ou le défenseur (1) de team0, en alternance
        self.ctrl = int(self.rng.integers(0, 2))
        self.prev_d = self._goal_dist()
        self.prev_pot = self._role_pot(self.ctrl)
        return self._obs(self.ctrl), {}

    # ---------------------------------------------------------------- helpers
    def _is_att(self, pid):
        return pid in ATTACKERS

    def _own_goal(self, pid):
        return np.array([0.0 if pid < 2 else L, W / 2])

    def _goal_dist(self):
        return float(np.linalg.norm(self.ball - np.array([L, W / 2])))

    def _ball_dist(self, pid):
        return float(np.linalg.norm(self.ball - self.P[pid]))

    def _guard_point(self, pid):
        return 0.55 * self.ball + 0.45 * self._own_goal(pid)

    def _role_pot(self, pid):
        """Potentiel propre au rôle : distance au ballon (att) ou au point de couverture (déf)."""
        if self._is_att(pid):
            return self._ball_dist(pid)
        return float(np.linalg.norm(self.P[pid] - self._guard_point(pid)))

    def _clip(self):
        for p in self.P:
            p[0] = np.clip(p[0], PR, L - PR)
            p[1] = np.clip(p[1], PR, W - PR)

    def _obs(self, pid):
        flip = pid >= 2
        fx = (lambda a: L - a) if flip else (lambda a: a)
        fvx = (lambda a: -a) if flip else (lambda a: a)
        Pt = lambda p: np.array([fx(p[0]), p[1]])
        Vt = lambda v: np.array([fvx(v[0]), v[1]])
        me, vme = self.P[pid], self.V[pid]
        mate = MATE[pid]
        opp = sorted(OPPS[pid], key=lambda j: np.linalg.norm(self.P[j] - self.ball))
        goal = np.array([L, W / 2])
        me_, b_ = Pt(me), Pt(self.ball)
        parts = [
            [me_[0] / L, me_[1] / W], Vt(vme) / VEL_REF,
            [Pt(self.P[mate])[0] / L, Pt(self.P[mate])[1] / W], Vt(self.V[mate]) / VEL_REF,
        ]
        for j in opp:
            parts += [[Pt(self.P[j])[0] / L, Pt(self.P[j])[1] / W], Vt(self.V[j]) / VEL_REF]
        parts += [
            [b_[0] / L, b_[1] / W], Vt(self.vb) / VEL_REF,
            (b_ - me_) / np.array([L, W]),
            (goal - b_) / np.array([L, W]),
            [1.0 if self._is_att(pid) else 0.0],     # bit de rôle
        ]
        return np.concatenate(parts).astype(np.float32)

    def _policy_action_real(self, pid):
        if self.mode == "static" or self.policy is None:
            return np.zeros(2)
        obs = self._obs(pid)
        if hasattr(self.policy, "predict"):
            a, _ = self.policy.predict(obs, deterministic=True)
        else:
            a = self.policy(obs)
        a = np.asarray(a, float)
        return np.array([-a[0], a[1]]) if pid >= 2 else np.array([a[0], a[1]])

    def _integrate(self, pid, accel):
        p, v = self.P[pid], self.V[pid]
        v += accel * P_ACCEL * DT
        v *= P_FRICTION
        sp = float(np.linalg.norm(v))
        pmax = P_MAX_ATT if self._is_att(pid) else P_MAX_DEF
        if sp > pmax:
            v *= pmax / sp
        p += v * DT
        for k, hi in ((0, L), (1, W)):
            if p[k] < PR:
                p[k], v[k] = PR, v[k] * -0.3
            elif p[k] > hi - PR:
                p[k], v[k] = hi - PR, v[k] * -0.3
        own = self._own_goal(pid)
        d = p - own
        dist = float(np.linalg.norm(d))
        if dist < CREASE:
            p[:] = own + (d / dist if dist > 1e-9 else np.array([1.0, 0.0])) * CREASE

    def _kick(self, pid):
        p, v = self.P[pid], self.V[pid]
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
        acts = [self._policy_action_real(p) for p in range(4)]
        acts[self.ctrl] = action
        for pid in range(4):
            self._integrate(pid, acts[pid])
        touched = False
        for pid in range(4):
            t = self._kick(pid)
            if pid == self.ctrl:
                touched = t

        self.ball += self.vb * DT
        self.vb *= B_FRICTION
        if self.ball[1] < BR:
            self.ball[1], self.vb[1] = BR, self.vb[1] * -0.7
        elif self.ball[1] > W - BR:
            self.ball[1], self.vb[1] = W - BR, self.vb[1] * -0.7

        reward, terminated = -TIME_PEN, False
        in_mouth = (W / 2 - GOAL_H / 2) < self.ball[1] < (W / 2 + GOAL_H / 2)
        if self.ball[0] > L - BR:                 # team0 marque
            if in_mouth:
                reward, terminated = reward + GOAL_R, True
            else:
                self.ball[0], self.vb[0] = L - BR, self.vb[0] * -0.7
        elif self.ball[0] < BR:                   # team0 encaisse
            if in_mouth:
                reward, terminated = reward - CONCEDE_R, True
            else:
                self.ball[0], self.vb[0] = BR, self.vb[0] * -0.7

        # potentiel d'équipe : balle vers le but adverse (commun aux 2 rôles)
        d = self._goal_dist()
        reward += SHAPE * (self.prev_d - d)
        self.prev_d = d

        # récompense propre au rôle du joueur contrôlé
        pot = self._role_pot(self.ctrl)
        if self._is_att(self.ctrl):
            reward += APPROACH * (self.prev_pot - pot)        # va au ballon
        else:
            reward += DEF_POS * (self.prev_pot - pot)         # tient la couverture
            fwd = self.P[self.ctrl][0] - 0.5                  # team0 défend x=0
            if fwd > 0.12:                                    # monté trop haut
                reward -= DEF_FWD_PEN
        self.prev_pot = pot

        # anti-agglutination des 2 coéquipiers (team0)
        if float(np.linalg.norm(self.P[0] - self.P[1])) < CLUMP_D:
            reward -= CLUMP_PEN
        if touched:
            reward += TOUCH

        self.t += 1
        truncated = self.t >= MAX_STEPS
        return self._obs(self.ctrl), float(reward), terminated, truncated, {}

    def state(self):
        return dict(P=[p.copy() for p in self.P], ball=self.ball.copy(),
                    roles=[self._is_att(i) for i in range(4)])
