# Épisode 5 — France × Maroc : le foot par neuroévolution

**Pitch** : croiser le jeu de cellules (Petri) avec le foot. Les attaquants ont
des mini-cerveaux qui **évoluent** génération après génération pour aller
chercher le ballon, le garder, gagner des duels et marquer. Les gardiens sont
une règle simple. Les duels se règlent aux **stats + dé**.

Deux piliers de la niche « jeux et IA » : c'est un jeu **+** c'est *ton* moteur
d'évolution (pas du PPO générique). Anti-fragile : la valeur, c'est le spectacle
de l'IA qui apprend — pas une prédiction qu'on risque de rater.

---

## 1. Le jeu — règles

- **Terrain** : vertical 9:16 (dimensions reprises de l'ép. 1/2).
- **2 contre 2** : chaque équipe = **1 attaquant de champ + 1 gardien**.
- **Possession (dribble)** : le ballon **colle au porteur**, qui avance vers le
  but adverse. C'est le vrai changement vs l'ép. 2 (où le ballon est libre) —
  et c'est ce qui rend le duel-au-dé naturel.
- **Duel** : quand l'attaquant **sans** ballon arrive au contact du porteur →
  **duel stat + dé**. Le vainqueur a/garde le ballon. **50-50 si stats égales.**
- **Tir** : le cerveau du porteur décide de tirer → le ballon quitte le porteur
  vers le but. Le gardien peut l'arrêter.
- **Ballon libre** (après tir raté / arrêt / sortie) : récupéré par le joueur le
  plus proche (petit duel de proximité si les deux arrivent ensemble).
- **But** : le ballon franchit la ligne → but, remise au centre.

## 2. Les stats (le côté « jeu »)

Chaque joueur a des attributs, tirés des **notes EA** (comme ép. 1/2).

- **Attaquant** : `dribble` (garder le ballon en duel offensif), `tacle`
  (récupérer en duel défensif), `vitesse` (déplacement max), `tir`
  (précision/puissance).
- **Gardien** : `réflexe` (vitesse latérale), `allonge` (portée d'arrêt).

**Résolution d'un duel** (porteur P attaqué par défenseur D) :

```
P(P garde le ballon) = sigmoïde( k · (dribble_P − tacle_D) )
→ 0.5 exactement si dribble_P == tacle_D   (même style = 50-50)
tirage aléatoire ~ U(0,1) tranche l'issue
```

Le **cerveau décide *quand* déclencher le duel** (pressing / conservation) ; le
**dé tranche l'issue**. Variance = drama, et les stats « comptent » visiblement.

*Option épice (à trancher)* : remplacer la sigmoïde par un **triangle de styles**
(puncheur ▸ technique ▸ vitesse, type pierre-feuille-ciseaux). Plus lisible en
vidéo, mais moins « continu ». Défaut proposé : **sigmoïde simple**.

Stats concrètes : **France** Mbappé / Maignan (déjà dans le repo) — **Maroc**
En-Nesyri ou Ziyech + Bounou (notes EA à renseigner).

## 3. Le cerveau de l'attaquant (I/O)

Mini-réseau (repère canonique « j'attaque vers le haut », miroir pour l'autre côté).

**Entrées (~16)** — tout normalisé :
- ma position (x, y), ma vitesse (vx, vy)
- ballon : position (x, y), relatif (dx, dy), distance
- ai-je le ballon ? (0/1)
- adversaire de champ : relatif (dx, dy), distance
- gardien adverse : relatif (dx, dy)
- but adverse : offset (dx), aligné/à portée de tir ? (0/1)

**Sorties (3-4)** :
- déplacement 2D `(ax, ay)`
- envie de tirer `shoot ∈ [0,1]` (au-dessus d'un seuil → tir)
- *(option)* agressivité `press ∈ [0,1]` (sinon le duel se déclenche au contact)

## 4. La boucle d'évolution (moteur Petri)

- **Population** de N cerveaux (≈ 40-60).
- Chaque cerveau joue **plusieurs matchs courts** (contre d'autres de la
  population + un adversaire scripté baseline).
- **Fitness** = buts marqués − buts encaissés + bonus (possession, tirs cadrés,
  duels gagnés). C'est elle qui pousse le comportement voulu.
- **Sélection** : on garde le top X %.
- **Reproduction** : **crossover de 2 parents** (mélange des poids, comme Petri)
  + **mutation gaussienne**.
- On répète sur **G générations** ; **lignées colorées** (Petri) pour montrer
  les familles qui progressent.
- On **capture des matchs à gen 1 / gen milieu / gen finale** pour l'arc vidéo.

## 5. Le gardien (règle, pas d'IA)

```
gk_x se rapproche de ball_x à vitesse `réflexe` max, borné à [but_gauche, but_droit]
arrêt si |gk_x − ball_x| < `allonge` au moment où le ballon franchit sa ligne
```

Simple, réaliste, lisible. Le `réflexe`/`allonge` viennent des stats gardien.

## 6. La vidéo — déroulé (short ~45-60 s)

1. **Hook (0-3 s)** — « J'ai croisé mon jeu de cellules avec le foot. France-Maroc. » + une action forte (un but de la gen finale).
2. **Le jeu en 5 s** — porteur qui dribble, duel (le dé stat), tir, gardien gauche-droite.
3. **Gen 1 = le chaos** — les attaquants courent n'importe où, perdent les duels, ratent le cadre. (drôle)
4. **L'évolution** — accéléré des générations, lignées qui montent, fitness qui grimpe.
5. **Gen finale = la maîtrise** — une belle action : va chercher → gagne le duel → tir → but.
6. **Clin d'œil événement** — « Et jeudi, le vrai France-Maroc. » CTA pronostic en commentaire.

## 7. Réutilisé vs à coder

**Réutilisé** : moteur de neuroévolution (Petri) · terrain/rendu/drapeaux (ép. 1/2) ·
gardien latéral (ép. 2) · montage `studio` + export TikTok/Shorts · drapeau Maroc
(étoile via `_star` de l'ép. 1).

**Nouveau** : modèle de possession « porteur + dribble » · résolution de duel
stat + dé · cerveau attaquant (I/O foot) · fitness football · câblage Petri ↔ terrain foot.

## 8. À valider avant de coder

1. **2v2 = 1 attaquant + 1 gardien** par équipe — OK ? (ou 2 attaquants + 1 gardien ?)
2. **Duel** : sigmoïde de stats simple (défaut) — ou triangle de styles ?
3. **Neuroévolution (Petri)** confirmée plutôt que PPO ?
4. **Cible** : TikTok + YouTube Shorts, ~45-60 s ?
