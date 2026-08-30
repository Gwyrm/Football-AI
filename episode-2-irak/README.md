# 🏴 Épisode 2 — France vs Irak : « Deux IA, même verdict »

Deuxième épisode de la série **Football-AI** (IA × jeu vidéo). Coupe du Monde 2026.
Deux intelligences artificielles que **tout oppose** se prononcent sur France-Irak.

- **IA n°1 — la calculatrice** : un modèle statistique (Elo + Poisson, cf
  [WorldCup2026]) qui *simule* le tournoi des milliers de fois. Verdict : **France à
  80 %**.
- **IA n°2 — la joueuse** : **quatre réseaux PPO** qui *jouent* vraiment le match,
  chacun avec la physique de son vrai joueur (notes EA FC 26).

| | 🇫🇷 France | 🏴 Irak |
|---|---|---|
| **Attaquant** | Mbappé — 97 / 90 / 92 | Ali Al Hamadi — 79 / 63 / 64 |
| **Gardien** | Maignan — 84 / 83 / 88 | Jalal Hassan* — 68 / 66 / 69 |

\* *Hassan n'a pas de carte EA → stats estimées sur des gardiens AFC comparables.*

## Le verdict (chiffres réels, `analyze.py --episodes 300`)

> Sur **300 matchs** simulés : l'Irak n'a marqué **aucun but**, la France n'a **jamais
> perdu**. Et un paradoxe : l'Irak a **69 % de possession** mais ne marque pas.
> **Avoir le ballon ne suffit pas.** Deux méthodes opposées, le même verdict.

Cadrage honnête : ce sont de vrais réseaux PPO, mais petits ; la possession est un
*proxy* (joueur le plus proche du ballon), pas une stat officielle ; on montre **une**
simulation, pas une vérité absolue. On ne sur-vend jamais.

## Le montage (style broadcast, ~60 s, 9:16)

Identité visuelle **« retransmission TV / HUD FIFA »**, volontairement différente de
l'épisode 1 (qui montrait une pelouse verte rayée + ronds-drapeaux) : pelouse nuit +
vignette, joueurs = **pastilles couleur d'équipe** (numéro + nom), scorebug type
chaîne sport, lower-thirds, cartes graphiques animées.

Structure **outcome-first** (sans le vieux beat « génération 1, elles apprennent ») :

1. **HOOK** — « 0 BUT EN 300 MATCHS » plein cadre, puis cut sec sur un but de Mbappé.
2. **IA n°1** — barre de probabilité qui se remplit 0 → 80 %.
3. **IA n°2** — révélation des vraies notes EA en cascade.
4. **MATCH** — highlights : buts de Mbappé, arrêts, ralentis/replays.
5. **TWIST** — le paradoxe : la barre « ballon pour l'Irak » gonfle jusqu'à 69 %
   pendant que le **0** but reste figé.
6. **CTA** — question clivante « QUELLE IA A RAISON ? celle qui calcule / celle qui
   joue » + boucle de rewatch (retour du « 0 »).

## Lancer

```bash
pip install -r ../requirements.txt        # numpy, gymnasium, stable-baselines3, torch, pygame

python train.py                           # entraîne les 4 cerveaux (~12 min, CPU)
python analyze.py --episodes 300          # profil du match + chiffres RÉELS du hook
python render.py --smoke                  # aperçu rapide du nouveau style
# voix off (XTTS, speaker « Damien Black ») :
COQUI_TOS_AGREED=1 ~/Projets/videos/AI-Dream/.venv/bin/python \
    ~/Projets/videos/tiktok-ia-playbook/tts.py --config voiceover.py --out runs/voice_match --force
python build.py                           # monte la vidéo finale -> runs/final_match.mp4
```

- **`env.py`** — terrain 2D, 2 attaquants + 2 gardiens, stats EA → physique.
- **`render.py`** — rendu broadcast TV : pastilles, scorebug, cartes animées
  (`draw_pred_card`/`draw_lineup_card`/`draw_data_card`/`draw_end_card`/`draw_zero_overlay`).
- **`voiceover.py`** — script voix off (structure « Deux IA, même verdict »).
- **`build.py`** — montage : hook outcome-first, overlays sur gameplay, vrais chiffres.

---

*Série Football-AI — [github.com/Gwyrm/Football-AI](https://github.com/Gwyrm/Football-AI)*
