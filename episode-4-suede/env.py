"""Match 2v2 à rôles — 2 attaquants (action 2D) + 2 gardiens (action 1D).

Évolution du 1v1 (`env.py`) : chaque camp a un ATTAQUANT mobile (qui apprend à
marquer) et un GARDIEN scotché à sa ligne, qui ne se déplace que latéralement
(gauche-droite) et PARE les tirs. Les quatre joueurs sont des IA distinctes, et
chacun reçoit la PHYSIQUE de son vrai joueur (notes EA FC 26) :
  - attaquant : pace/shooting/dribbling → vitesse / frappe / agilité ;
  - gardien   : plongeon/mains/réflexes → allonge / capture / vivacité latérale.

AUCUN geste n'est codé : l'attaquant apprend à tromper le gardien, le gardien
apprend à se placer et à parer, uniquement par récompense (PPO).

Repère : le côté 0 (France) attaque vers +x (but du HAUT, x=L), défend le but du
BAS (x=0) ; le côté 1 (Irak) est l'inverse. Pour chaque rôle l'observation est
*miroir* (chacun se voit attaquer +x / défendre le but du bas) → un même réseau
peut piloter les deux côtés (partage par rôle) OU on entraîne quatre réseaux.
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

# --- géométrie terrain (unités normalisées, comme env.py) ---
L, W = 1.0, 0.62
GOAL_H = 0.24
PR, BR = 0.026, 0.018
CREASE = 0.13                 # zone interdite devant SON but (attaquant anti-camping)
GK_X = 0.05                   # distance gardien ↔ sa ligne de but
GK_SPAN = GOAL_H / 2 + 0.05   # amplitude latérale du gardien autour du centre du but

# --- physique ---
DT = 1 / 30
P_ACCEL, P_FRICTION, P_MAX = 2.6, 0.86, 0.75
B_FRICTION, KICK = 0.985, 0.7
VEL_REF = 1.2

# --- inertie de course (calibrée sur tracking réel, ep3) ---
# Un vrai joueur ne pivote pas à pleine vitesse : à l'arrêt il change de cap
# ~6x plus vite qu'en sprint (mesuré sur Metrica : 185 vs 31 deg/s). On bride
# donc la composante LATÉRALE de l'accélération (celle qui fait tourner)
# proportionnellement à la vitesse : virage libre à l'arrêt, quasi nul à vmax.
# C'est ce qui transforme la trajectoire « robot » (zigzag instantané) en course
# humaine (courbes amples). Voir real_movement_signature.json.
INERTIA = True
LAT_MIN = 0.10        # fraction de braquage conservée à pleine vitesse
LAT_POW = 2.0         # courbure de la décroissance manœuvrabilité ↘ vitesse

# --- épisode / récompenses ATTAQUANT (reprend env.py) ---
MAX_STEPS = 240               # ~8 s ; un épisode finit sur but, arrêt-capture ou temps
GOAL_R = 3.0
CONCEDE_R = 0.8
OWNGOAL_PEN = 3.5
SHAPE = 1.0
APPROACH = 0.3
CONTROL = 0.005
TOUCH = 0.02
TIME_PEN = 0.0005
WALL_MARGIN = 0.08
WALL_PEN = 0.025
SHOT_SAVED_PEN = 0.15         # léger malus quand le tir est capté (incite à viser mieux)

# --- récompenses GARDIEN ---
GK_SAVE = 3.0                 # arrêt d'un tir (capture ou repoussé)
GK_CATCH = 0.7                # bonus capture nette (vs ballon relâché)
GK_CONCEDE = 3.0             # but encaissé
GK_ALIGN = 0.8               # suivre la balle en y (pondéré par la dangerosité)
GK_DRIFT = 0.01             # rappel au centre quand la balle est loin

# --- stats joueurs (vraies notes EA FC 26) ---
ATTACKERS = {                 # (pace, shooting, dribbling)
    "Mbappé":  (97, 90, 92),
    "Haaland": (89, 93, 81),
}
KEEPERS = {                   # (diving, handling, kicking, reflexes, speed, positioning)
    "Maignan": (84, 83, 85, 88, 84, 84),
    "Nyland":  (80, 78, 73, 82, 47, 80),   # gardien Norvège (Séville)
}


def stats_to_physics(pace, shooting, dribbling):
    """Notes attaquant [70..99] → (vitesse max, force de frappe, accélération)."""
    pmax = 0.52 + float(np.clip((pace - 70) / 30, 0, 1)) * 0.42
    kick = 0.56 + float(np.clip((shooting - 70) / 30, 0, 1)) * 0.16
    accel = 2.3 + float(np.clip((dribbling - 70) / 30, 0, 1)) * 1.0
    return pmax, kick, accel


def gk_stats_to_physics(div, han, kic, ref, spd, pos):
    """Notes gardien [55..90] → (vitesse latérale, allonge de parade, vivacité, prise).

    Réflexes/vitesse → vivacité latérale ; plongeon → allonge (rayon d'arrêt) ;
    mains → probabilité de CAPTURER net (sinon ballon relâché, rebond dangereux).
    Gardiens volontairement RÉACTIFS et avec une belle allonge (ils suivent la balle),
    mais vmax sous la vitesse d'un tir fort (~0.89) → un bon tir reste imparable.
    """
    react = float(np.clip((0.6 * ref + 0.4 * spd - 55) / 33, 0, 1))
    vmax = 0.50 + react * 0.45                                   # 0.50 .. 0.95
    accel = 3.5 + react * 3.0                                    # 3.5 .. 6.5
    reach = (PR + BR) + float(np.clip((div - 55) / 35, 0, 1)) * 0.045  # 0.044 .. 0.088 (allonge réduite)
    hold = float(np.clip((han - 50) / 40, 0, 1))                 # 0 .. 1 (proba capture)
    return vmax, reach, accel, hold


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v * 0.0


def _seg_point_dist(a, b, p):
    """Distance du point p au segment [a, b] (anti-tunneling de la balle rapide)."""
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-12:
        return float(np.linalg.norm(p - a))
    t = float(np.clip((p - a) @ ab / denom, 0, 1))
    return float(np.linalg.norm(p - (a + t * ab)))


class MatchEnv(gym.Env):
    """2 attaquants + 2 gardiens. Un seul rôle est *appris* à la fois (`learn`,
    `learn_side`) ; les trois autres sont pilotés par des policies (scriptées au
    warmup, PPO figés en co-entraînement). Tout passe par le repère canonique."""

    metadata = {"render_modes": []}

    def __init__(self, learn="att", learn_side=0, seed=0, att_stats=None, gk_stats=None):
        super().__init__()
        self.learn, self.learn_side = learn, learn_side
        self.rng = np.random.default_rng(seed)
        if learn == "att":
            self.observation_space = spaces.Box(-3.0, 3.0, (20,), np.float32)
            self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        else:
            self.observation_space = spaces.Box(-3.0, 3.0, (10,), np.float32)
            self.action_space = spaces.Box(-1.0, 1.0, (1,), np.float32)
        # corps des 4 joueurs (None = physique de base)
        self.att_stats = att_stats          # [(pace,sh,dr)_0, (...)_1]
        self.gk_stats = gk_stats            # [(div,han,..)_0, (...)_1]
        # policies des rôles NON appris : clé (role, side) -> model | "track" | "chase" | None
        self.policies = {}
        # boutons de difficulté gardien appliqués au JEU (placement reste appris) :
        # allonge (rayon d'arrêt) et vitesse latérale. <1 = gardiens battables.
        self.gk_reach_scale = 0.80    # rééquilibrage : l'inertie handicape l'attaque (pas les gardiens 1D),
        self.gk_vmax_scale = 0.80     # on affaiblit donc un peu les gardiens pour retrouver des buts
        self.gk_action_noise = 0.0     # tremblement du gardien au JEU (suivi imparfait)
        self.inertia = INERTIA         # réglable par instance (ablation avant/après : robot=False)
        self.t = 0

    # --------------------------------------------------------------- config
    def set_policy(self, role, side, policy):
        self.policies[(role, side)] = policy

    def set_stats(self, att_stats, gk_stats):
        self.att_stats, self.gk_stats = att_stats, gk_stats

    def _apply_stats(self):
        if self.att_stats is not None:
            self.att_phys = [stats_to_physics(*self.att_stats[i]) for i in (0, 1)]
        else:
            self.att_phys = [(P_MAX, KICK, P_ACCEL)] * 2
        if self.gk_stats is not None:
            self.gk_phys = [gk_stats_to_physics(*self.gk_stats[i]) for i in (0, 1)]
        else:
            self.gk_phys = [gk_stats_to_physics(75, 75, 75, 75, 75, 75)] * 2
        # facteurs de difficulté (allonge + vitesse) ; le placement reste appris
        self.gk_phys = [(vm * self.gk_vmax_scale, rh * self.gk_reach_scale, ac, hd)
                        for (vm, rh, ac, hd) in self.gk_phys]

    # ---------------------------------------------------------------- reset
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        self._apply_stats()
        # kickoff équitable mais varié (cf env.py)
        bx = float(self.rng.uniform(0.34, 0.66)) * L
        by = float(self.rng.uniform(0.28, 0.72)) * W
        self.ball = np.array([bx, by])
        self.vb = np.zeros(2)
        dx = 0.18 + float(self.rng.uniform(0, 0.10))
        dy = float(self.rng.normal(0, 0.07))
        self.p = [np.array([bx - dx, by + dy]), np.array([bx + dx, by + dy])]
        self.v = [np.zeros(2), np.zeros(2)]
        # gardiens sur leur ligne, au centre du but
        self.gk = [np.array([GK_X, W / 2]), np.array([L - GK_X, W / 2])]
        self.gkv = [0.0, 0.0]
        self.last_toucher = -1
        self._clip_players()
        self.prev_d = [self._goal_dist(0), self._goal_dist(1)]
        self.prev_ad = [float(np.linalg.norm(self.ball - self.p[s])) for s in (0, 1)]
        self.prev_align = [abs(self.gk[s][1] - self.ball[1]) for s in (0, 1)]
        return self._obs(self.learn, self.learn_side), {}

    # -------------------------------------------------------------- helpers
    def _goal_center(self, side):
        """But ATTAQUÉ par `side` (haut pour 0, bas pour 1)."""
        return np.array([L if side == 0 else 0.0, W / 2])

    def _own_goal_x(self, side):
        return 0.0 if side == 0 else L

    def _goal_dist(self, side):
        return float(np.linalg.norm(self.ball - self._goal_center(side)))

    def _clip_players(self):
        for p in self.p:
            p[0] = np.clip(p[0], PR, L - PR)
            p[1] = np.clip(p[1], PR, W - PR)

    def _mirror(self, side):
        """Fonctions de miroir x pour le côté `side` (canonique = attaque +x)."""
        flip = side == 1
        fp = (lambda p: np.array([L - p[0], p[1]])) if flip else (lambda p: p.copy())
        fv = (lambda v: np.array([-v[0], v[1]])) if flip else (lambda v: v.copy())
        return fp, fv

    # ------------------------------------------------------- observations
    def _obs_attacker(self, side):
        fp, fv = self._mirror(side)
        me, vme = fp(self.p[side]), fv(self.v[side])
        opp = 1 - side
        oa, voa = fp(self.p[opp]), fv(self.v[opp])
        gk, vgk = fp(self.gk[opp]), fv(np.array([0.0, self.gkv[opp]]))   # gardien que j'attaque
        b, vb = fp(self.ball), fv(self.vb)
        goal = np.array([L, W / 2])
        return np.concatenate([
            [me[0] / L, me[1] / W], vme / VEL_REF,
            [b[0] / L, b[1] / W], vb / VEL_REF,
            [oa[0] / L, oa[1] / W], voa / VEL_REF,
            [gk[0] / L, gk[1] / W], vgk / VEL_REF,
            (b - me) / np.array([L, W]),
            (goal - b) / np.array([L, W]),
        ]).astype(np.float32)

    def _obs_keeper(self, side):
        fp, fv = self._mirror(side)
        gk = fp(self.gk[side])
        opp = 1 - side                       # l'attaquant qui vise mon but
        oa, voa = fp(self.p[opp]), fv(self.v[opp])
        b, vb = fp(self.ball), fv(self.vb)
        return np.concatenate([
            [gk[1] / W],
            [b[0] / L, b[1] / W], vb / VEL_REF,
            [oa[0] / L, oa[1] / W], voa / VEL_REF,
            [(b[1] - gk[1]) / W],
        ]).astype(np.float32)

    def _obs(self, role, side):
        return self._obs_attacker(side) if role == "att" else self._obs_keeper(side)

    # ------------------------------------------------- actions des 3 autres
    def _to_real(self, role, side, a):
        """Action canonique → action réelle (miroir x pour l'attaquant côté 1)."""
        a = np.asarray(a, float).ravel()
        if role == "att":
            return np.array([-a[0], a[1]]) if side == 1 else a[:2]
        return float(a[0])                   # gardien : action latérale, pas de miroir

    def _role_action(self, role, side):
        pol = self.policies.get((role, side))
        if pol is None:
            return np.zeros(2) if role == "att" else 0.0
        if pol == "track":                   # gardien scripté : suit la balle en y
            return float(np.clip((self.ball[1] - self.gk[side][1]) * 6.0, -1, 1))
        if pol == "chase":                   # attaquant scripté : fonce balle → but
            to_ball = _unit(self.ball - self.p[side])
            to_goal = _unit(self._goal_center(side) - self.ball)
            return _unit(0.7 * to_ball + 0.3 * to_goal)
        obs = self._obs(role, side)          # PPO ou callable, repère canonique
        if hasattr(pol, "predict"):
            a, _ = pol.predict(obs, deterministic=True)
        else:
            a = pol(obs)
        act = self._to_real(role, side, a)
        if role == "gk" and self.gk_action_noise > 0:    # gardien qui suit imparfaitement
            act = float(np.clip(act + self.rng.normal(0, self.gk_action_noise), -1, 1))
        return act

    # ----------------------------------------------------------- physique
    def _integrate_attacker(self, side, action):
        action = np.clip(np.asarray(action, float), -1, 1)
        pmax, _, accel = self.att_phys[side]
        p, v = self.p[side], self.v[side]
        a = action * accel
        # inertie : on bride la part de l'accélération PERPENDICULAIRE à la course
        # (celle qui fait tourner) d'autant plus que le joueur va vite.
        sp = float(np.linalg.norm(v))
        if self.inertia and sp > 1e-6:
            vdir = v / sp
            a_long = float(a @ vdir) * vdir          # accél. dans l'axe de la course (libre)
            a_lat = a - a_long                        # accél. latérale (= virage, bridée)
            frac = min(sp / pmax, 1.0)
            lat_gain = LAT_MIN + (1.0 - LAT_MIN) * (1.0 - frac) ** LAT_POW
            a = a_long + a_lat * lat_gain
        v += a * DT
        v *= P_FRICTION
        sp = float(np.linalg.norm(v))
        if sp > pmax:
            v *= pmax / sp
        p += v * DT
        for k, hi in ((0, L), (1, W)):
            if p[k] < PR:
                p[k], v[k] = PR, v[k] * -0.3
            elif p[k] > hi - PR:
                p[k], v[k] = hi - PR, v[k] * -0.3
        own = np.array([self._own_goal_x(side), W / 2])      # pas de camping devant son but
        d = p - own
        dist = float(np.linalg.norm(d))
        if dist < CREASE:
            p[:] = own + (d / dist if dist > 1e-9 else np.array([1.0, 0.0])) * CREASE

    def _integrate_keeper(self, side, a):
        vmax, _, accel, _ = self.gk_phys[side]
        self.gkv[side] += float(np.clip(a, -1, 1)) * accel * DT
        self.gkv[side] *= P_FRICTION
        if abs(self.gkv[side]) > vmax:
            self.gkv[side] = vmax * (1 if self.gkv[side] > 0 else -1)
        gk = self.gk[side]
        gk[0] = GK_X if side == 0 else L - GK_X              # collé à sa ligne
        gk[1] += self.gkv[side] * DT
        lo, hi = W / 2 - GK_SPAN, W / 2 + GK_SPAN
        if gk[1] < lo:
            gk[1], self.gkv[side] = lo, 0.0
        elif gk[1] > hi:
            gk[1], self.gkv[side] = hi, 0.0

    def _kick(self, side):
        pmax, kick, _ = self.att_phys[side]
        p, v = self.p[side], self.v[side]
        d = self.ball - p
        dist = float(np.linalg.norm(d))
        if dist < PR + BR:
            push = _unit(d) if dist > 1e-9 else np.array([1.0, 0.0])
            sp = float(np.linalg.norm(v))
            kdir = (v / sp) if sp > 0.15 else push           # la balle part dans la course
            self.vb = kdir * kick + 0.25 * v
            self.ball = p + push * (PR + BR + 1e-3)
            self.last_toucher = side
            return True
        return False

    def _keeper_saves(self, prev_ball):
        """Parades : un gardien intercepte la balle qui file vers SON but.

        Renvoie (saved_side, captured) ou (None, False). Capture = ballon figé
        (arrêt net) ; sinon ballon RELÂCHÉ (repoussé, l'attaque peut suivre)."""
        for side in (0, 1):
            _, reach, _, hold = self.gk_phys[side]
            toward = (self.vb[0] < 0) if side == 0 else (self.vb[0] > 0)  # vers le but gardé
            if not toward:
                continue
            if _seg_point_dist(prev_ball, self.ball, self.gk[side]) < reach + BR:
                self.last_toucher = side
                inward = 1.0 if side == 0 else -1.0          # vers l'intérieur du terrain
                if self.rng.random() < hold:                 # capture nette
                    self.gk[side][1] = float(np.clip(self.ball[1], W / 2 - GK_SPAN, W / 2 + GK_SPAN))
                    self.ball = self.gk[side] + np.array([inward * (PR + BR), 0.0])
                    self.vb = np.zeros(2)
                    return side, True
                # relâché : repoussé vers l'avant avec un peu d'angle
                self.ball = self.gk[side] + np.array([inward * (reach + BR + 1e-3), 0.0])
                speed = max(0.35, float(np.linalg.norm(self.vb)) * 0.6)
                self.vb = np.array([inward * speed, float(self.rng.normal(0, 0.25))])
                return side, False
        return None, False

    # --------------------------------------------------------------- step
    def step(self, action):
        # 1. actions réelles des 4 rôles (l'appris vient de `action`)
        acts = {}
        for role in ("att", "gk"):
            for side in (0, 1):
                if (role, side) == (self.learn, self.learn_side):
                    acts[(role, side)] = self._to_real(role, side, action)
                else:
                    acts[(role, side)] = self._role_action(role, side)
        # 2. intégration joueurs
        for side in (0, 1):
            self._integrate_attacker(side, acts[("att", side)])
        for side in (0, 1):
            self._integrate_keeper(side, acts[("gk", side)])
        # 3. frappes
        touched = self._kick(0) or self._kick(1)
        # 4. déplacement balle + rebonds latéraux
        prev_ball = self.ball.copy()
        self.ball = self.ball + self.vb * DT
        self.vb *= B_FRICTION
        if self.ball[1] < BR:
            self.ball[1], self.vb[1] = BR, self.vb[1] * -0.7
        elif self.ball[1] > W - BR:
            self.ball[1], self.vb[1] = W - BR, self.vb[1] * -0.7
        # anti-blocage dans un coin
        if float(np.linalg.norm(self.vb)) < 0.05:
            bx, by = self.ball
            if (bx < 0.10 or bx > L - 0.10) and (by < 0.10 or by > W - 0.10):
                self.vb = self.vb + _unit(np.array([L / 2, W / 2]) - self.ball) * 0.35
        # 5. parades (priment sur le but : le gardien est devant sa ligne)
        saved_side, captured = self._keeper_saves(prev_ball)
        # 6. buts (si non paré)
        in_mouth = (W / 2 - GOAL_H / 2) < self.ball[1] < (W / 2 + GOAL_H / 2)
        goal_top = goal_bottom = False
        if self.ball[0] > L - BR:
            if in_mouth and saved_side is None:
                goal_top = True
            else:
                self.ball[0], self.vb[0] = L - BR, self.vb[0] * -0.7
        elif self.ball[0] < BR:
            if in_mouth and saved_side is None:
                goal_bottom = True
            else:
                self.ball[0], self.vb[0] = BR, self.vb[0] * -0.7

        self.t += 1
        truncated = self.t >= MAX_STEPS
        reward, terminated = self._reward(touched, saved_side, captured,
                                          goal_top, goal_bottom)
        info = {}
        if goal_top or goal_bottom:
            info["goal"] = "top" if goal_top else "bottom"     # top=but France, bottom=but Irak
        if saved_side is not None:
            info["save"], info["captured"] = saved_side, captured   # side 0=Maignan, 1=Hassan
        return self._obs(self.learn, self.learn_side), float(reward), terminated, truncated, info

    def _reward(self, touched, saved_side, captured, goal_top, goal_bottom):
        """Récompense du rôle appris (attaquant ou gardien)."""
        s = self.learn_side
        if self.learn == "att":
            scored = goal_top if s == 0 else goal_bottom
            conceded = goal_bottom if s == 0 else goal_top
            r, term = -TIME_PEN, False
            if scored:
                r += GOAL_R; term = True
            elif conceded:
                r -= OWNGOAL_PEN if self.last_toucher == s else CONCEDE_R; term = True
            elif saved_side == (1 - s) and captured:         # mon tir capté par l'adverse
                r -= SHOT_SAVED_PEN; term = True
            d = self._goal_dist(s)
            r += SHAPE * (self.prev_d[s] - d); self.prev_d[s] = d
            ad = float(np.linalg.norm(self.ball - self.p[s]))
            r += APPROACH * (self.prev_ad[s] - ad); self.prev_ad[s] = ad
            if ad < PR + BR + 0.05 and ad < float(np.linalg.norm(self.ball - self.p[1 - s])):
                r += CONTROL
            if touched:
                r += TOUCH
            x0, y0 = self.p[s]
            if (x0 < WALL_MARGIN or x0 > L - WALL_MARGIN) and (y0 < WALL_MARGIN or y0 > W - WALL_MARGIN):
                r -= WALL_PEN
            return r, term
        # --- gardien : se placer sur la balle (suivi), gros bonus à l'arrêt ---
        conceded = goal_bottom if s == 0 else goal_top       # gk0 défend le bas, gk1 le haut
        r, term = 0.0, False
        if saved_side == s:
            r += GK_SAVE + (GK_CATCH if captured else 0.0); term = captured
        if conceded:
            r -= GK_CONCEDE; term = True
        own_x = 0.0 if s == 0 else L
        prox = float(np.clip(1.0 - abs(self.ball[0] - own_x) / 0.5, 0, 1))
        align = abs(self.gk[s][1] - self.ball[1])
        r += GK_ALIGN * prox * (self.prev_align[s] - align); self.prev_align[s] = align
        r -= GK_DRIFT * (1 - prox) * abs(self.gk[s][1] - W / 2)   # revenir au centre si balle loin
        return r, term

    def state(self):
        """Pour le rendu : positions + vitesses des 4 joueurs et de la balle."""
        return dict(p0=self.p[0].copy(), p1=self.p[1].copy(),
                    gk0=self.gk[0].copy(), gk1=self.gk[1].copy(),
                    ball=self.ball.copy(), v0=self.v[0].copy(), v1=self.v[1].copy(),
                    gkv0=self.gkv[0], gkv1=self.gkv[1])
