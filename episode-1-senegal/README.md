# 🇫🇷 Épisode 1 — France vs Sénégal (1v1)

Deux ronds, une balle, vue de dessus. **Aucun geste n'est codé** : chaque agent
ne reçoit qu'une récompense (aller vers la balle, l'avancer vers le but, marquer)
et apprend à jouer par **renforcement** (PPO, self-play). Le tir et le dribble
*émergent* du simple contact rond↔balle.

Duel **Mbappé (FRA) vs Mané (SEN)** avec leurs vraies notes EA mappées sur la
physique (pace → vitesse, shooting → frappe, dribbling → agilité).

## Le finding

En **self-play symétrique**, les deux IA convergent d'abord vers un **0-0
permanent** : à skill égal, défendre est plus facile qu'attaquer, donc elles se
neutralisent. Deux réglages rouvrent le jeu :

1. **Zone interdite devant son propre but** (`CREASE`) — pas de camping sur la ligne.
2. **Récompense asymétrique** — marquer rapporte bien plus (`+3`) qu'encaisser ne
   coûte (`-0.8`) → la politique préfère attaquer.

## Lancer

```bash
pip install -r ../requirements.txt

python train.py                   # curriculum statique → scripté → self-play (~400k pas, CPU)
python render.py --opp self --episodes 6   # rend un match (runs/match.mp4, 9:16)
python build_video.py             # monte la vidéo finale -> runs/final.mp4
```

- **`env.py`** — terrain 2D minimal (gymnasium), observation égocentrique miroir.
- **`train.py`** — PPO avec curriculum pour fiabiliser.
- **`render.py`** / **`build_video.py`** — rendu et montage vertical 9:16.
- *`env2v2.py` / `train2v2.py` / `render2v2.py` / `train_duel.py`* — pistes 2v2 et
  deux-cerveaux explorées (mises de côté : équilibrage fragile).

## Honnêteté

De **vrais petits réseaux de neurones** entraînés par renforcement (PPO) — pas de
règles de jeu codées en dur, pas de physique biomécanique : un modèle 2D abstrait
où le jeu émerge de l'apprentissage.

---

*Série Football-AI — [github.com/Gwyrm/Football-AI](https://github.com/Gwyrm/Football-AI)*
