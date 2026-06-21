"""Voix off Football-AI v2 — France vs Irak, « DEUX IA, MÊME VERDICT » (v2 buzz).

Version raccourcie + ouverture OUTCOME-FIRST (plan multi-agents 2026) : on ouvre
sur le chiffre choc « zéro », puis le but. On supprime tout temps mort. Total voix
visé ~45 s (vidéo ~50 s, éligible Shorts).

Angle : deux IA que tout oppose se prononcent sur France-Irak. L'une PRÉDIT (Elo +
Poisson, France à 80%), l'autre JOUE (4 réseaux PPO, vraies notes EA). Verdict
commun (300 matchs réels) : l'Irak n'a jamais marqué, la France n'a jamais perdu.
Détail contre-intuitif citable : 69% de possession pour l'Irak, zéro but.

Règles playbook : phrases <=12 mots, chiffres en toutes lettres, pas d'em-dash,
PAS de sigle « IA » dans la voix (XTTS le bute) -> « intelligences artificielles ».
ANTI LETTRES MUETTES : XTTS-v2 sur-articule parfois les consonnes finales muettes
(coup, tout, suit, fois, joueurs, nombres composés longs). On préfère des mots qui
finissent sur une voyelle / un son prononcé (match commence, rattrape, infranchissable,
fusée). cf [[reference_tiktok_playbook]] table « Mots pièges ».

Génération :
    COQUI_TOS_AGREED=1 ~/Projets/AI-Dream/.venv/bin/python \
        ~/Projets/tiktok-ia-playbook/tts.py --config voiceover.py --out runs/voice_match --force
"""

SEGMENTS = [
    ("hook",
     "Zéro. "
     "L'Irak n'a jamais marqué contre la France. "
     "Deux intelligences artificielles le confirment."),

    ("ia1",
     "La première calcule. "
     "Son verdict, la France gagne à quatre-vingts pour cent."),

    ("ia2",
     "La seconde ne calcule pas, elle joue. "
     "Quatre réseaux, avec les vraies notes du jeu. "
     "Mbappé est une fusée, l'Irak reste loin derrière."),

    ("match",
     "Le match commence. "
     "Mbappé fonce, personne ne le rattrape. "
     "Encore lui. "
     "En face, Maignan reste infranchissable. "
     "L'Irak a le ballon, mais ne marque pas."),

    ("twist",
     "Soixante-neuf pour cent du ballon pour l'Irak. "
     "Et zéro but. "
     "Les deux intelligences sont d'accord. "
     "Avoir le ballon ne suffit pas."),

    ("cta",
     "Une calcule, l'autre joue. "
     "Les deux disent non. "
     "Et vous, laquelle a raison ? "
     "Celle qui calcule, ou celle qui joue ?"),
]
