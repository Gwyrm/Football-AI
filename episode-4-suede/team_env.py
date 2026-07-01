"""Env générique NvN (3v3 / 5v5) — réutilise la physique d'inertie du 2v2.

Formation = liste de rôles + ancrages de zone (repère canonique côté 0, qui
attaque vers +x). Trois TYPES de rôle : `gk` (1D), `def`, `att` (2D). On entraîne
UN joueur à la fois (`learn`), les autres sont pilotés par des policies PARTAGÉES
par rôle (figées en co-entraînement, scriptées au warmup) — donc 3 cerveaux au
total, partagés entre les deux équipes via observation MIROIR.

Anti-bouchon : chaque joueur a un ANCRAGE de zone ; règle « le plus proche du
ballon y va, les autres tiennent leur zone » (reward + scripts). Sans ça, les N
joueurs convergent tous sur le ballon.

Smoke : `python team_env.py` (rollouts scriptés 3v3 + 5v5, vérifie buts + non-bouchon).
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from env import (L, W, GOAL_H, PR, BR, DT, P_ACCEL, P_FRICTION, P_MAX,
                 B_FRICTION, KICK, VEL_REF, INERTIA, LAT_MIN, LAT_POW,
                 GK_X, GK_SPAN, _unit, _seg_point_dist, gk_stats_to_physics, stats_to_physics)

FORMATIONS = {
    "3v3": [("gk", (0.05, 0.31)), ("def", (0.32, 0.31)), ("att", (0.62, 0.31))],
    "5v5": [("gk", (0.05, 0.31)), ("def", (0.26, 0.20)), ("def", (0.26, 0.42)),
            ("att", (0.55, 0.22)), ("att", (0.55, 0.40))],
    # 4-3-3 (le milieu est marqué "att" : le rôle n'affecte que reward/closest, pas l'obs)
    "11v11": [("gk", (0.05, 0.31)),
              ("def", (0.20, 0.12)), ("def", (0.20, 0.25)), ("def", (0.20, 0.39)), ("def", (0.20, 0.52)),
              ("att", (0.42, 0.16)), ("att", (0.42, 0.31)), ("att", (0.42, 0.46)),
              ("att", (0.66, 0.14)), ("att", (0.66, 0.31)), ("att", (0.66, 0.48))],
}

# Effectifs France vs Norvège (notes EA approximatives), alignés sur FORMATIONS["5v5"].
# att/def : (pace, shooting, dribbling) ; gk : (div, han, kic, ref, spd, pos).
SQUADS = {
    "France": [
        ("Maignan",  "gk",  (84, 83, 85, 88, 84, 84)),
        ("Saliba",   "def", (84, 45, 74)),
        ("Koundé",   "def", (84, 58, 78)),
        ("Mbappé",   "att", (97, 90, 92)),
        ("Dembélé",  "att", (93, 79, 91)),
    ],
    "Norvège": [
        ("Nyland",   "gk",  (80, 78, 73, 82, 47, 80)),
        ("Ajer",     "def", (79, 38, 66)),
        ("Østigård", "def", (64, 42, 60)),
        ("Haaland",  "att", (89, 93, 81)),
        ("Ødegaard", "att", (84, 82, 88)),
    ],
}

K_T, K_O = 4, 5                       # vision COMPLÈTE : tous les coéquipiers + tous les adversaires
OBS_FIELD = 4 + 4 + 2 + 2 + 1 + K_T * 4 + K_O * 4 + 2 + 4 + 1 + 1   # +bords +dist balle +possession = 57
OBS_GK = 1 + 2 + 2 + 2 + 2                               # gk_y + ballon(pos,vel) + adv proche(pos,vel) = 9

GOAL_R = 3.0                          # but d'équipe = gros reward PARTAGÉ (recherche : team reward >> individuel)
CONCEDE_BY_ROLE = {"att": 0.4, "def": 0.8, "gk": 1.8}   # baisser les négatifs (anti-défensif) ; gardien garde un vrai signal
OWNGOAL_PEN = 1.2                     # pénalité SUPPLÉMENTAIRE pour un but contre son camp (CSC = grosse erreur)
TIME_PEN = 0.0005
SHAPE, APPROACH, TOUCH, CONTROL = 1.0, 0.3, 0.02, 0.005
POSS_R = 0.0005                       # possession : très petit (sinon les IA gardent le ballon au lieu de tirer)
PASS_R = 0.25                         # passe réussie : TRÈS récompensée (Pierre : "la passe surtout") — incite à faire circuler
TURNOVER_PEN = 0.10                   # perte du ballon : pénalité MODÉRÉE (sinon l'IA garde la balle par peur de la perdre)
CLUSTER_PEN, CLUSTER_D = 0.02, 0.17   # anti-agglutination : malus par coéquipier trop proche (force le démarquage)
ZONE_PEN = 0.15                       # rappel FORT vers la zone (anti-bouchon : chacun tient sa place)
GK_ALIGN = 0.7                        # gardien : s'aligner en y avec le ballon (pondéré par la dangerosité)
GK_DRIFT = 0.02                       # gardien : revenir au centre du but quand le ballon est loin
MAX_STEPS = 300


class TeamEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, formation="5v5", learn=("att", 0), learn_side=0, seed=0, squads=None, rl_kick=False):
        super().__init__()
        self.form = FORMATIONS[formation]
        self.roles = [r for r, _ in self.form]
        self.base0 = [np.array(b, float) for _, b in self.form]
        self.n = len(self.form)
        self.learn_role, inst = learn
        if self.learn_role == "field":          # cerveau PARTAGÉ de tous les joueurs de champ
            self.learn_idx = [i for i, r in enumerate(self.roles) if r != "gk"][inst]
        else:                                   # rétro-compat (att/def/gk séparés)
            self.learn_idx = [i for i, r in enumerate(self.roles) if r == self.learn_role][inst]
        self.learn_side = learn_side
        self.rng = np.random.default_rng(seed)
        self.inertia = INERTIA
        self.gk_vmax_scale = self.gk_reach_scale = 0.72   # gardiens affaiblis : l'entraînement long verrouille le jeu
        self.policies = {}                     # role -> policy | script-name
        self.kinematic = False                 # mode imitation : l'action EST une vitesse (appliquée direct), pas une accél
        self.kin_vscale = P_MAX                # échelle vitesse en cinématique (à régler sur vsprint réel)
        self.kin_smooth = 0.0                  # lissage temporel EMA de la vitesse (anti-saccade) en cinématique
        self._carrier = None                   # E1 : porteur courant de la balle (side, i)
        self._poss_t = 0                       # E1 : durée de possession (frames) du porteur courant
        self.tact_att = 0.35                   # biais "monter vers le but" quand l'équipe a le ballon (cinématique)
        self.tact_def = 0.25                   # biais "replier vers son but" quand l'équipe défend
        self._last_toucher = None              # E2 : dernier joueur ayant contrôlé la balle (détection passe/perte)
        self._evt = None                       # E2 : événement du step (("pass"|"turn", équipe))
        self.rl_kick = rl_kick                 # E3 : action champ = [résidu_move(2), frappe(2)] au lieu de move(2)
        self.move_policy = None                # E3 : politique de DÉPLACEMENT (BC figé) ; le RL n'ajoute qu'un résidu
        self.resid_scale = 0.6                 # E3 : amplitude du résidu RL sur le déplacement de base (BC)
        dim = OBS_GK if self.learn_role == "gk" else OBS_FIELD
        adim = 1 if self.learn_role == "gk" else (4 if rl_kick else 2)
        self.observation_space = spaces.Box(-3.0, 3.0, (dim,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (adim,), np.float32)
        self.squads = squads          # [équipe0, équipe1] : (nom, rôle, stats EA) alignés sur la formation
        self._apply_phys()

    def _apply_phys(self):
        """Physique par joueur (stats EA) ; uniforme (de base) si pas de squads."""
        self.fphys = [[(P_MAX, KICK, P_ACCEL)] * self.n for _ in (0, 1)]   # champ : (vmax, frappe, accél)
        self.names = [[None] * self.n for _ in (0, 1)]
        gkdef = gk_stats_to_physics(75, 75, 75, 75, 75, 75)
        self.gkphys = [gkdef, gkdef]                                       # gardien : (vmax, allonge, accél, prise)
        for s in (0, 1):
            if self.squads is None:
                continue
            for i, (name, role, stat) in enumerate(self.squads[s]):
                self.names[s][i] = name
                if role == "gk":
                    self.gkphys[s] = gk_stats_to_physics(*stat)
                else:
                    self.fphys[s][i] = stats_to_physics(*stat)
        # difficulté gardien (rouvre le jeu, cf. 2v2)
        self.gkphys = [(vm * self.gk_vmax_scale, rh * self.gk_reach_scale, ac, hd)
                       for (vm, rh, ac, hd) in self.gkphys]

    # ------------------------------------------------------------- config
    def set_policy(self, role, policy):
        self.policies[role] = policy

    # -------------------------------------------------------------- repère
    def _anchor(self, side, i):
        b = self.base0[i]
        return b if side == 0 else np.array([L - b[0], b[1]])

    @staticmethod
    def _canon(side, p):
        return p if side == 0 else np.array([L - p[0], p[1]])

    @staticmethod
    def _canon_v(side, v):
        return v if side == 0 else np.array([-v[0], v[1]])

    def _adv_goal(self, side):
        return np.array([L if side == 0 else 0.0, W / 2])

    def _own_goal(self, side):
        return np.array([0.0 if side == 0 else L, W / 2])

    # ---------------------------------------------------------------- reset
    def reset(self, *, seed=None, options=None, kickoff_side=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        self.pos = [[self._anchor(s, i) + self.rng.normal(0, 0.015, 2) for i in range(self.n)]
                    for s in (0, 1)]
        self.vel = [[np.zeros(2) for _ in range(self.n)] for _ in (0, 1)]
        if kickoff_side is None:
            bx = float(self.rng.uniform(0.42, 0.58)) * L
            by = float(self.rng.uniform(0.30, 0.70)) * W
            self.ball = np.array([bx, by])
            self.last_side = -1
        else:                                            # engagement : ballon au centre, équipe qui a encaissé à la relance
            self.ball = np.array([L / 2, W / 2])
            atts = [i for i in range(self.n) if self.roles[i] == "att"]
            if atts:
                self.pos[kickoff_side][atts[0]] = self.ball + np.array(
                    [-0.07 if kickoff_side == 0 else 0.07, 0.0])   # proche mais HORS portée (pas de frappe instantanée)
            self.last_side = kickoff_side
        self.vball = np.zeros(2)
        self._carrier, self._poss_t, self._last_toucher, self._evt = None, 0, None, None   # états balle propres entre épisodes
        self._clip_all()
        self.prev_gd = self._goaldist(self.learn_side)
        self.prev_self = self._selfball(self.learn_side, self.learn_idx)
        self.prev_align = abs(self.pos[self.learn_side][self.learn_idx][1] - self.ball[1])
        return self._obs(self.learn_side, self.learn_idx), {}

    # -------------------------------------------------------------- helpers
    def _goaldist(self, side):
        return float(np.linalg.norm(self.ball - self._adv_goal(side)))

    def _owndist(self, side):
        return float(np.linalg.norm(self.ball - self._own_goal(side)))

    def _selfball(self, side, i):
        return float(np.linalg.norm(self.ball - self.pos[side][i]))

    def _closest_field(self, side):
        best, bi = 1e9, None
        for i in range(self.n):
            if self.roles[i] == "gk":
                continue
            d = float(np.linalg.norm(self.ball - self.pos[side][i]))
            if d < best:
                best, bi = d, i
        return bi

    def _clip_all(self):
        for s in (0, 1):
            for i in range(self.n):
                self.pos[s][i][0] = float(np.clip(self.pos[s][i][0], PR, L - PR))
                self.pos[s][i][1] = float(np.clip(self.pos[s][i][1], PR, W - PR))

    # ---------------------------------------------------------------- obs
    def _obs(self, side, i):
        return self._obs_gk(side, i) if self.roles[i] == "gk" else self._obs_field(side, i)

    def _obs_field(self, side, i):
        me = self.pos[side][i]
        mc, vmc = self._canon(side, me), self._canon_v(side, self.vel[side][i])
        ball_c = self._canon(side, self.ball)
        vball_c = self._canon_v(side, self.vball)
        ag = np.array([L, W / 2]); og = np.array([0.0, W / 2])     # canonique : attaque +x
        nrm = np.array([L, W])
        closest = 1.0 if self._closest_field(side) == i else 0.0
        out = [mc / nrm, vmc / VEL_REF, (ball_c - mc) / nrm, vball_c / VEL_REF,
               (ag - mc) / nrm, (og - mc) / nrm, [closest]]
        # K coéquipiers / adversaires les plus proches (canonique)
        mates = sorted([j for j in range(self.n) if j != i],
                       key=lambda j: np.linalg.norm(self.pos[side][j] - me))[:K_T]
        opps = sorted(range(self.n),
                      key=lambda j: np.linalg.norm(self.pos[1 - side][j] - me))[:K_O]
        for j in mates:
            out += [(self._canon(side, self.pos[side][j]) - mc) / nrm,
                    self._canon_v(side, self.vel[side][j]) / VEL_REF]
        for _ in range(K_T - len(mates)):
            out += [np.zeros(2), np.zeros(2)]
        for j in opps:
            out += [(self._canon(side, self.pos[1 - side][j]) - mc) / nrm,
                    self._canon_v(side, self.vel[1 - side][j]) / VEL_REF]
        for _ in range(K_O - len(opps)):
            out += [np.zeros(2), np.zeros(2)]
        out += [(self._canon(side, self._anchor(side, i)) - mc) / nrm]
        # vision élargie : distances aux 4 bords + distance balle + POSSESSION (mon équipe a le ballon ?)
        poss = 1.0 if self.last_side == side else (-1.0 if self.last_side == 1 - side else 0.0)
        out += [[mc[0] / L, (L - mc[0]) / L, mc[1] / W, (W - mc[1]) / W],
                [float(np.linalg.norm(ball_c - mc)) / float(np.hypot(L, W)), poss]]
        return np.concatenate([np.ravel(x) for x in out]).astype(np.float32)

    def _obs_gk(self, side, i):
        gk = self.pos[side][i]
        ball_c = self._canon(side, self.ball)
        vball_c = self._canon_v(side, self.vball)
        gkc = self._canon(side, gk)
        # adversaire le plus proche de mon but
        og = self._own_goal(side)
        opp = min(range(self.n), key=lambda j: np.linalg.norm(self.pos[1 - side][j] - og))
        opc = self._canon(side, self.pos[1 - side][opp])
        vopc = self._canon_v(side, self.vel[1 - side][opp])
        nrm = np.array([L, W])
        out = [[gkc[1] / W], (ball_c - gkc) / nrm, vball_c / VEL_REF,
               (opc - gkc) / nrm, vopc / VEL_REF]
        return np.concatenate([np.ravel(x) for x in out]).astype(np.float32)

    # ------------------------------------------------------------- actions
    def _script(self, name, side, i):
        """Comportement scripté (warmup / figuration), renvoie une accél réelle 2D ou scalaire gk."""
        if self.roles[i] == "gk":
            return float(np.sign(self.ball[1] - self.pos[side][i][1]))   # suit le ballon en y
        me = self.pos[side][i]
        if name == "chase":                               # mode « bouchon » : TOUS au ballon (illustre le problème)
            d = self.ball - me
        elif i == self._closest_field(side):              # le plus proche fonce sur le ballon
            d = self.ball - me
        elif self.roles[i] == "def":                      # défenseur : se met côté but
            target = self.ball + _unit(self._own_goal(side) - self.ball) * 0.18
            d = target - me
        else:                                             # les autres tiennent leur zone
            d = self._anchor(side, i) - me
        return _unit(d)

    def _player_action(self, side, i, learned_action):
        role = self.roles[i]
        # joueur APPRIS : action en repère canonique (gk = 1D non miroir, champ = miroir x)
        if (side, i) == (self.learn_side, self.learn_idx):
            a = np.asarray(learned_action, float).reshape(-1)
            return a[:1] if role == "gk" else self._to_abs(side, a)
        pol = self.policies.get("gk" if role == "gk" else "field")   # UN cerveau champ partagé
        # scripté : _script renvoie déjà une accél ABSOLUE (pas de conversion)
        if pol is None or isinstance(pol, str):
            sc = self._script(pol, side, i)
            return np.array([float(sc)]) if role == "gk" else np.asarray(sc, float)
        # policy PPO figée : action canonique -> absolue
        a, _ = pol.predict(self._obs(side, i), deterministic=True)
        a = np.asarray(a, float).reshape(-1)
        return a[:1] if role == "gk" else self._to_abs(side, a)

    def _to_abs(self, side, a_canon):
        a = np.asarray(a_canon, float).reshape(-1)
        if a.shape[0] == 1 or side == 0:
            return a
        out = a.copy()
        out[0] = -out[0]                          # miroir x du déplacement
        if out.shape[0] >= 4:
            out[2] = -out[2]                      # miroir x de la frappe
        return out

    # --------------------------------------------------------------- step
    def step(self, action):
        acts = {}
        for s in (0, 1):
            for i in range(self.n):
                acts[(s, i)] = self._player_action(s, i, action)
        self._rl_kicks = {}
        for s in (0, 1):
            for i in range(self.n):
                if self.roles[i] == "gk":
                    self._integrate_gk(s, i, float(acts[(s, i)][0]))
                elif self.rl_kick and self.move_policy is not None:   # E3 : déplacement = BC + résidu RL, frappe = action RL
                    mv = self._to_abs(s, np.asarray(self.move_policy.predict(self._obs(s, i))[0], float).reshape(-1)[:2])
                    self._integrate_field(s, i, mv + acts[(s, i)][:2] * self.resid_scale)
                    self._rl_kicks[(s, i)] = acts[(s, i)][2:4]
                else:
                    self._integrate_field(s, i, acts[(s, i)])
        touched = self._ball_control()         # contrôle/dribble + passe/tir (frappe scriptée en E1, apprise en E3)
        prev_ball = self.ball.copy()
        self.ball = self.ball + self.vball * DT
        self.vball *= B_FRICTION
        for k, hi in ((1, W),):
            if self.ball[k] < BR:
                self.ball[k], self.vball[k] = BR, self.vball[k] * -0.7
            elif self.ball[k] > hi - BR:
                self.ball[k], self.vball[k] = hi - BR, self.vball[k] * -0.7
        saved = self._keeper_saves(prev_ball)
        in_mouth = (W / 2 - GOAL_H / 2) < self.ball[1] < (W / 2 + GOAL_H / 2)
        s0_scores = s1_scores = False
        if self.ball[0] > L - BR:
            if in_mouth and saved != 0:
                s0_scores = True
            else:
                self.ball[0], self.vball[0] = L - BR, self.vball[0] * -0.7
        elif self.ball[0] < BR:
            if in_mouth and saved != 1:
                s1_scores = True
            else:
                self.ball[0], self.vball[0] = BR, self.vball[0] * -0.7
        self.t += 1
        truncated = self.t >= MAX_STEPS
        reward, terminated = self._reward(touched, s0_scores, s1_scores)
        info = {}
        if s0_scores or s1_scores:
            ben = 0 if s0_scores else 1
            info["goal"] = ben
            info["own_goal"] = self.last_side != ben     # CSC : le dernier toucheur n'est pas le bénéficiaire
        return self._obs(self.learn_side, self.learn_idx), float(reward), terminated, truncated, info

    def _integrate_field(self, side, i, a_abs):
        if self.kinematic:                     # imitation : a_abs EST une vitesse (déjà en repère absolu), appliquée direct
            v_t = np.asarray(a_abs, float)[:2] * self.kin_vscale
            if self.last_side == side:         # mon équipe a le ballon -> le bloc MONTE vers le but adverse
                v_t = v_t + _unit(self._adv_goal(side) - self.pos[side][i]) * self.kin_vscale * self.tact_att
            elif self.last_side == 1 - side:   # on défend -> repli vers son but
                v_t = v_t + _unit(self._own_goal(side) - self.pos[side][i]) * self.kin_vscale * self.tact_def
            v = self.kin_smooth * self.vel[side][i] + (1.0 - self.kin_smooth) * v_t   # EMA anti-saccade
            self.vel[side][i] = v
            p = self.pos[side][i] + v * DT
            for k, hi in ((0, L), (1, W)):
                p[k] = float(np.clip(p[k], PR, hi - PR))
            self.pos[side][i] = p
            return
        pmax, _, accel = self.fphys[side][i]
        v = self.vel[side][i]
        a = np.asarray(a_abs, float) * accel
        sp = float(np.linalg.norm(v))
        if self.inertia and sp > 1e-6:
            vdir = v / sp
            a_long = float(a @ vdir) * vdir
            a = a_long + (a - a_long) * (LAT_MIN + (1 - LAT_MIN) * (1 - min(sp / pmax, 1.0)) ** LAT_POW)
        v = v + a * DT
        v *= P_FRICTION
        sp = float(np.linalg.norm(v))
        if sp > pmax:
            v *= pmax / sp
        self.vel[side][i] = v
        p = self.pos[side][i] + v * DT
        for k, hi in ((0, L), (1, W)):
            if p[k] < PR:
                p[k], self.vel[side][i][k] = PR, self.vel[side][i][k] * -0.3
            elif p[k] > hi - PR:
                p[k], self.vel[side][i][k] = hi - PR, self.vel[side][i][k] * -0.3
        self.pos[side][i] = p

    def _integrate_gk(self, side, i, a1):
        gk = self.pos[side][i]
        gk[0] = GK_X if side == 0 else L - GK_X
        lo, hi = W / 2 - GK_SPAN, W / 2 + GK_SPAN
        if self.kinematic:                     # même échelle que les joueurs de champ (sinon le gardien fuse)
            gk[1] = float(np.clip(gk[1] + float(np.clip(a1, -1, 1)) * self.kin_vscale * self.gk_vmax_scale * DT, lo, hi))
            return
        vmax, _, accel, _ = self.gkphys[side]
        v = self.vel[side][i]
        v[1] += float(np.clip(a1, -1, 1)) * accel * DT
        v[1] *= P_FRICTION
        v[0] = 0.0
        if abs(v[1]) > vmax:
            v[1] = vmax * (1 if v[1] > 0 else -1)
        gk[1] += v[1] * DT
        gk[1] = float(np.clip(gk[1], lo, hi))

    def _ball_control(self):
        """E1 : contrôle/dribble + duel + passe/tir SCRIPTÉS. La balle reste AU PIED du
        porteur (suivi continu, sans téléport) ; un adversaire au contact peut la lui
        prendre en DUEL ; après un temps de dribble ou sous pression, il TIRE (s'il voit
        le but) ou passe vers l'AVANT."""
        DRIBBLE_DIST = 0.022     # balle au pied (proche du joueur)
        CATCH_R = 0.05           # rayon pour s'emparer d'une balle libre
        KEEP_R = 0.09            # hystérésis : le porteur garde tant que la balle est dans ce rayon
        BALL_FOLLOW = 0.012      # déplacement max de la balle/frame en dribble (anti-téléport)
        DRIBBLE_FRAMES = 24
        DUEL_R = 0.045           # adversaire à cette distance = duel
        DUEL_P = 0.04            # proba/frame que le tacleur gagne le duel (baissé : moins de ping-pong)
        MIN_DRIBBLE = 6          # frames mini avant de relâcher sous pression (anti ping-pong)

        car = self._carrier
        if car is not None:                                     # hystérésis : le porteur garde-t-il la balle ?
            s, i = car
            if float(np.linalg.norm(self.ball - self.pos[s][i])) > KEEP_R:
                car = None
        if car is None:                                         # sinon le plus proche s'empare d'une balle libre
            best = CATCH_R
            for s in (0, 1):
                for i in range(self.n):
                    if self.roles[i] == "gk":
                        continue
                    d = float(np.linalg.norm(self.ball - self.pos[s][i]))
                    if d < best:
                        best, car = d, (s, i)
            self._poss_t = 0
        if car is None:
            self._carrier = None
            return False                                        # balle libre : physique normale
        s, i = car
        p = self.pos[s][i]
        for j in range(self.n):                                 # DUEL : un adversaire au contact peut récupérer
            if self.roles[j] == "gk":
                continue
            if float(np.linalg.norm(self.pos[1 - s][j] - p)) < DUEL_R and self.rng.random() < DUEL_P:
                car, s, i, p = (1 - s, j), 1 - s, j, self.pos[1 - s][j]
                self._poss_t = 0
                break
        self._carrier = car
        self._poss_t += 1
        self.last_side = s
        lt = self._last_toucher                                 # passe (même équipe) vs perte (équipe adverse)
        self._evt = None
        if lt is not None and (s, i) != lt:
            self._evt = ("pass", s) if lt[0] == s else ("turn", lt[0])
        self._last_toucher = (s, i)
        v = self.vel[s][i]
        kick = self._rl_kicks.get((s, i)) if self.rl_kick else None
        if kick is not None:                                    # E3 : frappe APPRISE par le RL (direction + déclenchement)
            kf = float(np.linalg.norm(kick))
            do_kick, kdir = kf > 0.5, kick / (kf + 1e-9)
        else:                                                   # E1 : frappe scriptée
            pressed = any(float(np.linalg.norm(self.pos[1 - s][j] - p)) < DUEL_R
                          for j in range(self.n) if self.roles[j] != "gk")
            do_kick = self._poss_t >= DRIBBLE_FRAMES or (pressed and self._poss_t >= MIN_DRIBBLE)
            kdir = _unit(self._pass_or_shoot_target(s, i) - p)
        if do_kick:
            _, kickforce, _ = self.fphys[s][i]
            kspeed = self.kin_vscale * 6.0 if self.kinematic else kickforce
            self.vball = kdir * kspeed
            self.ball = p + kdir * (PR + BR + 1e-3)
            self._carrier, self._poss_t = None, 0
            return True
        sp = float(np.linalg.norm(v))                           # dribble : la balle SUIT le pied (déplacement borné)
        head = v / sp if sp > 1e-6 else _unit(self._adv_goal(s) - p)
        target = p + head * DRIBBLE_DIST
        step = target - self.ball
        sd = float(np.linalg.norm(step))
        self.ball = target if sd < BALL_FOLLOW else self.ball + step / sd * BALL_FOLLOW
        self.vball = np.zeros(2)                                # position gérée ici, pas par l'intégration balle
        return True

    def _pass_or_shoot_target(self, s, i):
        p, goal = self.pos[s][i], self._adv_goal(s)
        gd = float(np.linalg.norm(goal - p))
        adv = lambda q: (q[0] if s == 0 else L - q[0])
        oppf = [k for k in range(self.n) if self.roles[k] != "gk"]
        lane_clear = all(_seg_point_dist(p, goal, self.pos[1 - s][k]) > 0.06 for k in oppf)
        if gd < 0.4 or (gd < 0.62 and lane_clear):              # bien placé -> TIR
            return goal
        mates = [j for j in range(self.n) if j != i and self.roles[j] != "gk"]
        if not mates:
            return goal
        fwd = [j for j in mates if adv(self.pos[s][j]) > adv(p) + 0.02]   # uniquement PLUS avancés (pas de passe en arrière)
        cands = fwd or mates

        def openness(j):
            q = self.pos[s][j]
            return min((float(np.linalg.norm(self.pos[1 - s][k] - q)) for k in oppf), default=1.0)

        return self.pos[s][max(cands, key=lambda j: adv(self.pos[s][j]) + 0.5 * openness(j))]

    def _kick(self, side, i):
        _, kick, _ = self.fphys[side][i]
        p, v = self.pos[side][i], self.vel[side][i]
        d = self.ball - p
        dist = float(np.linalg.norm(d))
        if dist < PR + BR:
            push = _unit(d) if dist > 1e-9 else np.array([1.0, 0.0])
            sp = float(np.linalg.norm(v))
            kdir = (v / sp) if sp > 0.15 else push
            self.vball = kdir * kick + 0.25 * v
            self.ball = p + push * (PR + BR + 1e-3)
            self.last_side = side
            return True
        return False

    def _keeper_saves(self, prev_ball):
        for s in (0, 1):
            gk_i = self.roles.index("gk")
            _, reach, _, hold = self.gkphys[s]
            toward = (self.vball[0] < 0) if s == 0 else (self.vball[0] > 0)
            if not toward:
                continue
            if _seg_point_dist(prev_ball, self.ball, self.pos[s][gk_i]) < reach + BR:
                inward = 1.0 if s == 0 else -1.0
                self.ball = self.pos[s][gk_i] + np.array([inward * (reach + BR + 1e-3), 0.0])
                speed = max(0.35, float(np.linalg.norm(self.vball)) * 0.6)
                self.vball = np.array([inward * speed, float(self.rng.normal(0, 0.25))])
                self.last_side = s
                return s
        return -1

    # ------------------------------------------------------------- reward
    def _reward(self, touched, s0_scores, s1_scores):
        s, i = self.learn_side, self.learn_idx
        scored = s0_scores if s == 0 else s1_scores
        conceded = s1_scores if s == 0 else s0_scores
        r, term = -TIME_PEN, False
        if scored:
            return GOAL_R, True
        if conceded:
            pen = CONCEDE_BY_ROLE[self.roles[i]]
            if self.last_side == s:                      # CSC : mon équipe a mis dans son propre but
                pen += OWNGOAL_PEN
            return -pen, True
        if self.roles[i] == "gk":
            gk_y = self.pos[s][i][1]
            align = abs(gk_y - self.ball[1])            # écart latéral gardien ↔ ballon
            prox = max(0.0, 1.0 - self._owndist(s) / 0.5)   # dangerosité (ballon proche de SON but)
            r += GK_ALIGN * prox * (self.prev_align - align)   # se mettre dans l'axe du ballon
            self.prev_align = align
            if self._owndist(s) > 0.5:                  # ballon loin → revenir au centre
                r -= GK_DRIFT * abs(gk_y - W / 2)
            return r, term
        gd = self._goaldist(s)
        r += SHAPE * (self.prev_gd - gd)                # objectif d'ÉQUIPE unifié : ballon vers le but adverse
        self.prev_gd = gd
        sb = self._selfball(s, i)
        if i == self._closest_field(s):                 # le plus proche : aller au ballon
            r += APPROACH * (self.prev_self - sb)
            if sb < PR + BR + 0.05:
                r += CONTROL
        else:                                           # les autres : tenir la zone (anti-bouchon)
            r -= ZONE_PEN * float(np.linalg.norm(self.pos[s][i] - self._anchor(s, i)))
        self.prev_self = sb
        if touched and self.last_side == s:
            r += TOUCH
        if self.last_side == s:                          # mon équipe a le ballon → jeu collectif
            r += POSS_R
        near = sum(1 for j in range(self.n) if j != i and self.roles[j] != "gk"
                   and float(np.linalg.norm(self.pos[s][j] - self.pos[s][i])) < CLUSTER_D)
        r -= CLUSTER_PEN * near                          # anti-agglutination (force le démarquage)
        if self._evt == ("pass", s):                     # passe réussie à un coéquipier
            r += PASS_R
        elif self._evt == ("turn", s):                   # mon équipe a perdu le ballon au profit de l'adverse
            r -= TURNOVER_PEN
        return r, term


# ---------------------------------------------------------------- smoke
def _smoke(formation):
    env = TeamEnv(formation=formation, learn=("att", 0), seed=1)
    for role in ("att", "def", "gk"):
        env.set_policy(role, "script")
    goals = [0, 0]
    spreads, ballmove = [], 0.0
    for ep in range(40):
        env.reset(seed=ep)
        prev = env.ball.copy()
        for _ in range(MAX_STEPS):
            a = env._script("script", 0, env.learn_idx)      # joueur appris aussi scripté (mesure propre)
            _, _, term, trunc, info = env.step(a)
            ballmove += float(np.linalg.norm(env.ball - prev)); prev = env.ball.copy()
            # dispersion des joueurs de champ côté 0 (anti-bouchon)
            fp = [env.pos[0][k] for k in range(env.n) if env.roles[k] != "gk"]
            spreads.append(float(np.mean([np.linalg.norm(a - b)
                                          for a in fp for b in fp])))
            if "goal" in info:
                goals[info["goal"]] += 1
            if term or trunc:
                break
    print(f"[{formation}] 40 ép. scriptés — buts {goals}, "
          f"dispersion champ moy {np.mean(spreads):.3f} (bouchon si ~0), "
          f"ballon parcouru {ballmove:.0f}")


if __name__ == "__main__":
    for f in ("3v3", "5v5"):
        _smoke(f)
