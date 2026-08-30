"""Voix off (XTTS-v2) de la vidéo 5v5 — Football-AI ep3.

Angle : HONNÊTE — apprendre à des IA à jouer en équipe, c'est compliqué.
SEGMENTS = [(nom, texte), ...] ; lus par studio/tts.py.

Génération :
  COQUI_TOS_AGREED=1 ~/Projets/videos/AI-Dream/.venv/bin/python \\
      ~/Projets/videos/tiktok-ia-playbook/studio/tts.py \\
      --config voiceover5v5.py --out runs_team/voice_5v5 --speaker "Damien Black" --force

Style : phrases qui s'enchaînent, PAS de deux-points ni de points de suspension
(XTTS les prononce mal / on entend « point »). Éviter les lettres muettes sur-articulées.
"""

SEGMENTS = [
    ("hook",
     "Peut-on vraiment apprendre à des intelligences artificielles à jouer au foot, en équipe ?"),
    ("reel",
     "Le but, ce serait d'avoir de vrais joueurs qui se placent et qui se passent le ballon."),
    ("probleme",
     "Au début, elles se jetaient toutes sur le ballon, au même endroit. Comme des enfants. On appelle ça le bouchon."),
    ("recette",
     "Alors j'ai mesuré comment se déplacent les vrais joueurs, et donné à chacune un rôle et une zone à tenir."),
    ("match",
     "Au final, elles tiennent une formation et jouent un vrai match. La France contre la Norvège, Mbappé face à Haaland."),
    ("cta",
     "Mais un vrai jeu de passes, même pour une machine, ça reste un sacré défi."),
]
