"""Voix off Football-AI — épisode TikTok IA × jeu (France vs Sénégal).

Règles playbook (tiktok-ia-playbook) : phrases courtes (<=12 mots), chiffres en
toutes lettres, pas d'em-dash, voix built-in "Damien Black". Cadrage HONNÊTE :
une seule IA apprend le foot ; le duel utilise les vraies stats EA des joueurs ;
la France gagne CE match (résultat global ~serré, assumé dans le CTA).

L'intro (but côté France) est un cold-open visuel sans voix ; la voix démarre au hook.

Génération :
    COQUI_TOS_AGREED=1 ~/Projets/videos/AI-Dream/.venv/bin/python \
        ~/Projets/videos/tiktok-ia-playbook/tts.py --config voiceover.py --out runs/voice
"""

SEGMENTS = [
    ("hook",
     "France contre Sénégal. Qui gagne ? "
     "J'ai posé la question à une intelligence artificielle."),

    ("act1",
     "Je lui ai appris le foot sans aucune règle. "
     "Juste des essais, des millions de fois. "
     "Au début, c'est le chaos total."),

    ("act2",
     "Puis elle apprend. Aller chercher la balle, la garder, viser le but. "
     "Et même défendre son camp."),

    ("act3_duel",
     "Je donne à chaque joueur les vraies stats d'une star. "
     "Mbappé pour la France, Mané pour le Sénégal."),

    ("act3_result",
     "Mbappé est plus rapide, quarante kilomètres heure. "
     "Et ce jour-là, c'est la France qui s'impose."),

    ("cta",
     "À talent égal, c'est très serré. "
     "Mais aujourd'hui, allez les Bleus. "
     "Quelle équipe voulez-vous voir, la prochaine fois ?"),
]
