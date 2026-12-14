# Intro : figure early vs late (comportement et neurones)

Script : `figure_early_vs_late.py`

Une figure de cinq panneaux, une valeur par animal et par periode (naive = deux premieres sessions, expert = jours 13 et 14), test t apparie sur les animaux :

1. temps de reaction
2. hits en moins de 1 s (% des essais avec son)
3. ressemblance des appuis (hits en moins de 1 s)
4. % de neurones actives par le mouvement (appui)
5. % de neurones indicatifs (repondent au son seulement sur les hits recompenses ou seulement sur les miss, pas aux deux)

## Donnees
Le script lit uniquement `data/raw/<groupe>/<animal>/Spot */D<jour>_lever.npy` et `D<jour>_2PHData.npy` (dossier ignore par Git).
Si les donnees sont ailleurs, change la ligne `DATA` en haut du script.

## Utilisation
```bash
python src/intro/figure_early_vs_late.py
```
La figure s'ouvre directement dans Python (`plt.show()`), rien n'est sauvegarde. Compte environ deux minutes de calcul.
Paquets requis : numpy, pandas, scipy, matplotlib (deja dans `requirements.txt`).
