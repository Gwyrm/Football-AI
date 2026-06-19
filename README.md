# ⚽ Football-AI — des mini-IA apprennent le foot

Série *IA × jeu vidéo* : des ronds, une balle, vue de dessus, et des réseaux de
neurones qui apprennent à jouer au foot par **renforcement** (PPO). Aucun geste
n'est codé — tir, dribble et parades *émergent* de l'apprentissage.

> Le grand frère de [Penalty-AI](https://github.com/Gwyrm/Penalty-AI).

## Les épisodes

### 🇫🇷 [`episode-1-senegal/`](episode-1-senegal/) — France vs Sénégal · 1v1
Deux attaquants, un duel **Mbappé vs Mané** avec leurs vraies stats EA. Finding :
en self-play symétrique, les IA convergent d'abord vers un **0-0** (défendre est
plus facile qu'attaquer) ; deux réglages rouvrent le jeu.

### 🏴 [`episode-2-irak/`](episode-2-irak/) — France vs Irak · 2v2 à rôles (4 IA)
Deux attaquants **et deux gardiens**, chacun avec la physique de son vrai joueur
(**Mbappé, Maignan** vs **Ali Al Hamadi, Jalal Hassan**, notes EA FC 26). Angle
**crossover** : un modèle de prédiction maison donne la France à **80 %**, et
quatre IA qui *jouent* le confirment — sur 300 matchs, **la France ne perd jamais**.

Chaque dossier est **autonome** : `pip install -r requirements.txt`, puis
`python train.py` → `python build.py`.

---

*Faceless / open-source — [github.com/Gwyrm/Football-AI](https://github.com/Gwyrm/Football-AI)*
