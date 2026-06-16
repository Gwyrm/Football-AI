# ⚽ Football-AI — des mini-IA apprennent le foot (1v1)

Deux ronds, une balle, vue de dessus. **Aucun geste n'est codé** : chaque agent
ne reçoit qu'une récompense (aller vers la balle, l'avancer vers le but, marquer)
et apprend à jouer par **renforcement** (PPO, self-play). Le tir et le dribble
*émergent* du simple contact rond↔balle.

> Série *IA × jeu vidéo* — le grand frère du [Penalty-AI](https://github.com/Gwyrm/Penalty-AI).
> **MVP 1v1** ; le 2v2 (coordination / passes émergentes) viendra ensuite.

## Le finding intéressant

En **self-play symétrique**, les deux IA convergent d'abord vers un **0-0
permanent** : à skill égal, défendre est plus facile qu'attaquer, donc elles se
neutralisent. Deux réglages cassent cet équilibre et rouvrent le jeu :

1. **Zone interdite devant son propre but** (`CREASE`) — impossible de camper sur
   la ligne → les tirs passent.
2. **Récompense asymétrique** — marquer rapporte bien plus (`+3`) qu'encaisser ne
   coûte (`-0.8`) → la politique partagée préfère attaquer plutôt que se terrer.

Résultat : un vrai 1v1 contesté, buts des deux côtés.

## Lancer

```bash
pip install -r requirements.txt   # numpy, gymnasium, stable-baselines3, torch, pygame

python train.py                   # curriculum statique → scripté → self-play (~400k pas, CPU)
python render.py --opp self --episodes 6   # rend un match (runs/match.mp4, 9:16)

# variantes
python train.py --opp attack      # attaquant seul (pas de self-play)
python render.py --random         # agents aléatoires (test de l'env)
```

## Comment ça marche

- **`env.py`** — terrain 2D minimal (gymnasium). Observation égocentrique *miroir*
  (les deux camps se voient attaquer +x → une seule politique joue les deux côtés).
  Récompenses : potentiel « va vers la balle » + potentiel « avance la balle au
  but » + but/encaissé + petit malus de temps.
- **`train.py`** — PPO (stable-baselines3) avec **curriculum** pour fiabiliser :
  d'abord but ouvert, puis défenseur scripté, puis self-play.
- **`render.py`** — rendu pygame vertical 9:16 (terrain, 2 ronds, balle, score) → ffmpeg.

## Honnêteté

Ce sont de **vrais petits réseaux de neurones** entraînés par renforcement
(PPO) — pas de règles de jeu codées en dur, pas de physique biomécanique : un
modèle 2D abstrait (ronds + balle) où le jeu émerge de l'apprentissage.

---

*Faceless / open-source — [github.com/Gwyrm/Football-AI](https://github.com/Gwyrm/Football-AI)*
