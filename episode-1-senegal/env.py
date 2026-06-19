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
B_FRICTION, KICK = 0.985, 0.7   # frappe douce → la balle reste au pied (dribble vs dégagement)
VEL_REF = 1.2             # normalisation des vitesses dans l'observation

# --- épisode / récompense ---
MAX_STEPS = 500           # ~17 s à 30 fps (laisse respirer les duels)
GOAL_R = 3.0              # but marqué (asymétrie : marquer >> encaisser → on attaque)
CONCEDE_R = 0.8           # but encaissé par l'adversaire (peu coûteux)
OWNGOAL_PEN = 3.5         # but CONTRE SON CAMP (la balle suivant la course règle l'essentiel)
SHAPE = 1.0              # potentiel : balle qui se rapproche du but adverse
APPROACH = 0.3            # potentiel : agent qui se rapproche de la balle (bootstrap)
CONTROL = 0.005           # garder la balle au pied (favorise le dribble vs le dégagement)
TOUCH = 0.02              # bonus de contact avec la balle
TIME_PEN = 0.0005         # petit malus par pas (incite à conclure)
WALL_MARGIN = 0.08        # zone "coin" (proche de deux bords)
WALL_PEN = 0.025          # pénalité si le joueur se coince dans un coin

# --- stats joueurs (vraies notes EA FC 25 : pace, shooting, dribbling) ---
PLAYERS = {
    "Mbappé": (97, 90, 92),
    "Mané":   (83, 81, 86),
}


def stats_to_physics(pace, shooting, dribbling):
    """Mappe des notes [70..99] sur la physique du rond.

    Vitesse = gros écart (l'atout dominant). Frappe = plage douce et resserrée
    pour qu'une frappe forte ne fasse PAS perdre la balle (sinon vitesse = handicap).
    """
    pmax = 0.52 + float(np.clip((pace - 70) / 30, 0, 1)) * 0.42       # vitesse max (0.52..0.94)
    kick = 0.56 + float(np.clip((shooting - 70) / 30, 0, 1)) * 0.16   # frappe douce (0.56..0.72)
    accel = 2.3 + float(np.clip((dribbling - 70) / 30, 0, 1)) * 1.0   # agilité (2.3..3.3)
    return pmax, kick, accel


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v * 0.0


class Foot1v1Env(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, opp_mode="scripted", opp_policy=None, seed=0,
                 stats=None, randomize_stats=False):
        super().__init__()
        self.opp_mode = opp_mode
        self.opp_policy = opp_policy
        self.rng = np.random.default_rng(seed)
        self.observation_space = spaces.Box(-3.0, 3.0, (16,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.t = 0
        # stats par côté : [(pace,sh,dr)_0, (...)_1] ; None = physique de base.
        # randomize_stats : tirage aléatoire par épisode (entraîne un cerveau
        # agnostique au corps → équitable pour un duel à stats différentes).
        self.stats = stats
        self.randomize_stats = randomize_stats

    def set_opponent(self, mode, policy=None):
        """Bascule l'adversaire (utilisé par le self-play)."""
        self.opp_mode, self.opp_policy = mode, policy

    def set_stats(self, stats):
        """Fixe les stats [(pace,sh,dr)_0, (pace,sh,dr)_1] (ex. Mbappé vs Mané)."""
        self.stats, self.randomize_stats = stats, False

    def _apply_stats(self):
        if self.stats is not None:
            phys = [stats_to_physics(*self.stats[i]) for i in (0, 1)]
        elif self.randomize_stats:
            phys = [stats_to_physics(*self.rng.uniform(72, 97, 3)) for _ in (0, 1)]
        else:
            phys = [(P_MAX, KICK, P_ACCEL), (P_MAX, KICK, P_ACCEL)]
        self.pmax = [phys[0][0], phys[1][0]]
        self.kick = [phys[0][1], phys[1][1]]
        self.accel = [phys[0][2], phys[1][2]]

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        self._apply_stats()
        # kickoff ÉQUITABLE mais VARIÉ : ballon placé à un endroit différent à
        # chaque épisode (pas toujours au centre), les deux joueurs l'encadrent
        # à distance égale → variété de scénarios sans avantager personne.
        bx = float(self.rng.uniform(0.30, 0.70)) * L
        by = float(self.rng.uniform(0.25, 0.75)) * W
        self.ball = np.array([bx, by])
        dx = 0.18 + float(self.rng.uniform(0, 0.10))
        dy = float(self.rng.normal(0, 0.08))
        self.p0 = np.array([bx - dx, by + dy])
        self.p1 = np.array([bx + dx, by + dy])
        self.v0, self.v1 = np.zeros(2), np.zeros(2)
        self.vb = np.zeros(2)
        self.last_toucher = -1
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

    def _integrate_player(self, p, v, accel, own_goal_x, p_accel, p_max):
        v += accel * p_accel * DT
        v *= P_FRICTION
        sp = float(np.linalg.norm(v))
        if sp > p_max:
            v *= p_max / sp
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

    def _kick(self, p, v, kick):
        d = self.ball - p
        dist = float(np.linalg.norm(d))
        if dist < PR + BR:
            push = _unit(d) if dist > 1e-9 else np.array([1.0, 0.0])
            # la balle part dans la DIRECTION DE COURSE du joueur (il la porte),
            # pas "du joueur vers la balle" → contrôle direct, peu de csc accidentels
            sp = float(np.linalg.norm(v))
            kdir = (v / sp) if sp > 0.15 else push
            self.vb = kdir * kick + 0.25 * v
            self.ball = p + push * (PR + BR + 1e-3)
            return True
        return False

    # ------------------------------------------------------------------- step
    def step(self, action):
        action = np.clip(np.asarray(action, float), -1, 1)
        a1 = self._opp_action_real()
        self._integrate_player(self.p0, self.v0, action, 0.0, self.accel[0], self.pmax[0])
        self._integrate_player(self.p1, self.v1, a1, L, self.accel[1], self.pmax[1])
        touched = self._kick(self.p0, self.v0, self.kick[0])
        if touched:
            self.last_toucher = 0
        if self._kick(self.p1, self.v1, self.kick[1]):
            self.last_toucher = 1

        self.ball += self.vb * DT
        self.vb *= B_FRICTION
        if self.ball[1] < BR:
            self.ball[1], self.vb[1] = BR, self.vb[1] * -0.7
        elif self.ball[1] > W - BR:
            self.ball[1], self.vb[1] = W - BR, self.vb[1] * -0.7
        # anti-blocage : balle quasi morte dans un coin → impulsion vers le centre
        if float(np.linalg.norm(self.vb)) < 0.05:
            bx, by = self.ball
            if (bx < 0.10 or bx > L - 0.10) and (by < 0.10 or by > W - 0.10):
                self.vb = self.vb + _unit(np.array([L / 2, W / 2]) - self.ball) * 0.35

        reward, terminated = -TIME_PEN, False
        in_mouth = (W / 2 - GOAL_H / 2) < self.ball[1] < (W / 2 + GOAL_H / 2)
        if self.ball[0] > L - BR:                 # côté droit = but de l'agent
            if in_mouth:
                reward, terminated = reward + GOAL_R, True
            else:
                self.ball[0], self.vb[0] = L - BR, self.vb[0] * -0.7
        elif self.ball[0] < BR:                   # côté gauche = camp de l'agent
            if in_mouth:
                # csc si l'agent a touché en dernier, sinon but encaissé normal
                pen = OWNGOAL_PEN if self.last_toucher == 0 else CONCEDE_R
                reward, terminated = reward - pen, True
            else:
                self.ball[0], self.vb[0] = BR, self.vb[0] * -0.7

        d = self._goal_dist()
        reward += SHAPE * (self.prev_d - d)
        self.prev_d = d
        ad = float(np.linalg.norm(self.ball - self.p0))
        reward += APPROACH * (self.prev_ad - ad)
        self.prev_ad = ad
        # contrôle : garder la balle au pied (dribble) plutôt que la dégager
        if ad < PR + BR + 0.05 and ad < float(np.linalg.norm(self.ball - self.p1)):
            reward += CONTROL
        if touched:
            reward += TOUCH
        # anti-coin : pénalise le joueur coincé dans un angle (proche de 2 bords)
        x0, y0 = self.p0
        if (x0 < WALL_MARGIN or x0 > L - WALL_MARGIN) and (y0 < WALL_MARGIN or y0 > W - WALL_MARGIN):
            reward -= WALL_PEN

        self.t += 1
        truncated = self.t >= MAX_STEPS
        return self._obs(0), float(reward), terminated, truncated, {}

    def state(self):
        """Pour le rendu : positions + vitesses brutes."""
        return dict(p0=self.p0.copy(), p1=self.p1.copy(), ball=self.ball.copy(),
                    v0=self.v0.copy(), v1=self.v1.copy())
