# 🏴 Épisode 2 — France vs Irak (2v2 à rôles, 4 IA)

Pour la Coupe du Monde 2026, on passe au **2 contre 2 à rôles** : chaque camp a un
**attaquant** mobile et un **gardien** scotché à sa ligne (déplacement latéral
seulement). **Quatre réseaux PPO distincts**, chacun avec la physique de son vrai
joueur (notes EA FC 26) :

| | 🇫🇷 France | 🏴 Irak |
|---|---|---|
| **Attaquant** | Mbappé — vitesse 97 / frappe 90 / dribble 92 | Ali Al Hamadi — 79 / 63 / 64 |
| **Gardien** | Maignan — plongeon 84 / mains 83 / réflexes 88 | Jalal Hassan* — 68 / 66 / 69 |

\* *Hassan n'a pas de carte EA (club hors ligue licenciée) → stats estimées sur des gardiens AFC comparables.*

- **Attaquant** : `pace/shooting/dribbling` → vitesse / frappe / agilité.
- **Gardien** : `réflexes/plongeon` → vivacité latérale + allonge de parade ;
  `mains` → capture nette **ou** ballon relâché (rebond).

## Le finding

Un **modèle de prédiction** (Elo + Poisson, [WorldCup2026]) donne la France à
**80 %** contre l'Irak. Quatre IA qui *jouent* le match le confirment : sur **300
matchs**, **la France ne s'incline jamais** (Mbappé clinique, Maignan
infranchissable). Deux IA totalement différentes, le même verdict.

> **Tension assumée** : dans ce mini-foot, défendre est plus simple qu'attaquer —
> des gardiens entraînés *à fond* deviennent imbattables (0-0). On les laisse donc
> **volontairement battables** (entraînés au warmup seulement, allonge réduite),
> pour que la star les batte et que le match vive. Le « plus fort » se joue au
> placement et à l'allonge, pas en rendant les buts impossibles.

## Lancer

```bash
pip install -r ../requirements.txt        # numpy, gymnasium, stable-baselines3, torch, pygame

python train.py                           # entraîne les 4 cerveaux (~12 min, CPU)
python analyze.py --episodes 300          # profil du match (buts, arrêts, vitesses)
python render.py --smoke                  # aperçu rapide (physique gardien/parade)
python build.py                           # monte la vidéo finale -> runs/final_match.mp4
```

- **`env.py`** — terrain 2D, 2 attaquants (action 2D) + 2 gardiens (action 1D),
  parades capture/relâché, stats EA → physique, observation *miroir* par rôle.
  Boutons de difficulté gardien (`gk_reach_scale`, `gk_vmax_scale`).
- **`train.py`** — warmup des 4 cerveaux ; en co-entraînement, seuls les
  attaquants progressent (gardiens figés, battables).
- **`build.py`** — montage 9:16 : cold-open, ralenti + replay sur les buts,
  traînée de balle, **plongeons** sur les arrêts, carte data, voix off + musique.

---

*Série Football-AI — [github.com/Gwyrm/Football-AI](https://github.com/Gwyrm/Football-AI)*
