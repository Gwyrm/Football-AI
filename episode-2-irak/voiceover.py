"""Voix off Football-AI v2 — France vs Irak (match 2v2 à rôles, 4 IA).

Angle CROSSOVER (renouvelé vs l'épisode Sénégal) : deux IA de Pierre se
confrontent — celle qui PRÉDIT la Coupe du Monde (modèle Elo/Poisson, France à
80 %) et celle qui JOUE au foot (4 réseaux PPO, vraies stats EA). Verdict de la
simu : la France ne perd jamais (Mbappé clinique, Maignan infranchissable).
Cadrage honnête, le CTA garde la porte de l'exploit ouverte.

Règles playbook : phrases <=12 mots, chiffres en toutes lettres, pas d'em-dash,
voix built-in "Damien Black". L'intro (but de Mbappé) est un cold-open sans voix.

Génération :
    COQUI_TOS_AGREED=1 ~/Projets/AI-Dream/.venv/bin/python \
        ~/Projets/tiktok-ia-playbook/tts.py --config voiceover.py --out runs/voice_match
"""

SEGMENTS = [
    ("hook",
     "J'ai deux intelligences artificielles. "
     "Une qui prédit la Coupe du Monde, une qui joue au foot. "
     "Je les confronte sur France-Irak."),

    ("act1",
     "La première a simulé le tournoi des milliers de fois. "
     "Elle donne la France gagnante à quatre-vingts pour cent."),

    ("act2",
     "À la seconde, j'ai donné quatre joueurs, avec leurs vraies stats. "
     "Mbappé, le gardien Maignan, et l'Irak en face."),

    ("act3_gk",
     "Mbappé fonce, personne ne suit. "
     "Il trompe le gardien irakien. "
     "Mais en face, Maignan repousse tout."),

    ("act3_verdict",
     "Sur trois cents matchs simulés, "
     "la France ne s'est pas inclinée une seule fois."),

    ("cta",
     "Le modèle disait quatre-vingts pour cent. "
     "L'IA qui joue est encore plus tranchée. "
     "Mais au foot, l'exploit existe toujours. "
     "L'Irak peut y croire ?"),
]
