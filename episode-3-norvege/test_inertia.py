"""Test unitaire de la loi d'inertie (env.py:_integrate_attacker).

Vérifie qu'à pleine vitesse un joueur change de cap BEAUCOUP moins vite qu'à
l'arrêt — la signature mesurée sur le vrai foot (185 deg/s à l'arrêt → 31 en
sprint, ratio ~6x). On lance le joueur à différentes fractions de sa vitesse max,
on lui commande une accélération 100% latérale, et on mesure le taux de virage.
"""
import numpy as np

import env as E


def main():
    e = E.MatchEnv("att", 0, 0)
    e.set_stats([E.ATTACKERS["Mbappé"], E.ATTACKERS["Haaland"]],
                [E.KEEPERS["Maignan"], E.KEEPERS["Nyland"]])
    e._apply_stats()
    pmax = e.att_phys[0][0]
    print(f"pmax Mbappé = {pmax:.3f} (env)  ~{pmax * 44:.0f} km/h\n")

    def turn_rate(frac):
        e.p = [np.array([0.5, 0.31]), np.array([0.5, 0.31])]
        e.v = [np.array([pmax * frac, 0.0]), np.zeros(2)]
        h0 = np.arctan2(e.v[0][1], e.v[0][0])
        e._integrate_attacker(0, np.array([0.0, 1.0]))   # commande 100% latérale
        h1 = np.arctan2(e.v[0][1], e.v[0][0])
        dh = abs(np.arctan2(np.sin(h1 - h0), np.cos(h1 - h0)))
        return np.degrees(dh) / E.DT, float(np.linalg.norm(e.v[0]))

    print("frac_vmax   virage(deg/s)   vitesse_après")
    slow = fast = None
    for f in (0.02, 0.25, 0.5, 0.75, 1.0):
        t, s = turn_rate(f)
        print(f"   {f:.2f}        {t:8.1f}        {s:.3f}")
        if f == 0.02:
            slow = t
        if f == 1.0:
            fast = t
    print(f"\nratio arrêt/sprint = {slow / fast:.1f}x  (cible réelle ~6x)")
    assert np.isfinite(slow) and np.isfinite(fast) and slow > fast, "inertie KO"
    print("[OK] l'inertie bride bien le virage à haute vitesse.")


if __name__ == "__main__":
    main()
