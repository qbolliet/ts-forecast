# ts-forecast

[![tests](https://github.com/qbolliet/ts-forecast/actions/workflows/tests.yml/badge.svg)](https://github.com/qbolliet/ts-forecast/actions/workflows/tests.yml)
[![codecov](https://codecov.io/gh/qbolliet/ts-forecast/branch/main/graph/badge.svg)](https://codecov.io/gh/qbolliet/ts-forecast)
[![utils](https://codecov.io/gh/qbolliet/ts-forecast/branch/main/graph/badge.svg?component=utils&label=utils)](https://codecov.io/gh/qbolliet/ts-forecast/components?components%5B0%5D=utils)
[![delays](https://codecov.io/gh/qbolliet/ts-forecast/branch/main/graph/badge.svg?component=delays&label=delays)](https://codecov.io/gh/qbolliet/ts-forecast/components?components%5B0%5D=delays)
[![imputation](https://codecov.io/gh/qbolliet/ts-forecast/branch/main/graph/badge.svg?component=imputation&label=imputation)](https://codecov.io/gh/qbolliet/ts-forecast/components?components%5B0%5D=imputation)
[![base](https://codecov.io/gh/qbolliet/ts-forecast/branch/main/graph/badge.svg?component=base&label=base)](https://codecov.io/gh/qbolliet/ts-forecast/components?components%5B0%5D=base)
[![crossvals](https://codecov.io/gh/qbolliet/ts-forecast/branch/main/graph/badge.svg?component=crossvals&label=crossvals)](https://codecov.io/gh/qbolliet/ts-forecast/components?components%5B0%5D=crossvals)
[![panel](https://codecov.io/gh/qbolliet/ts-forecast/branch/main/graph/badge.svg?component=panel&label=panel)](https://codecov.io/gh/qbolliet/ts-forecast/components?components%5B0%5D=panel)
[![xy](https://codecov.io/gh/qbolliet/ts-forecast/branch/main/graph/badge.svg?component=xy&label=xy)](https://codecov.io/gh/qbolliet/ts-forecast/components?components%5B0%5D=xy)

Tools for pseudo-real time forecasting on time series and panel data

# Objectifs

Ce package poursuit les objectifs suivants :
- Fournir des crossvals in ou out of sample pour des time series et des données de panel
- Appliquer et inverser des délais de publication sur un jeu de données à partir d'un dictionnaire (optionnel) et d'une date / d'un numéro (par exemple de jours) et d'une fréquence (peut être inférée du y). La date en indice est supposée renvoyer toujours à la première date de la période
- Traiter des jeux de données de fréquences différentes en imputant les valeurs des variables de basses fréquences à partir des données à haute fréquence ou en agrégeant à une fréquence plus faible
- Utiliser des régresseurs et des classifieurs sklearn ou cuda
- Calculer des intervalles de confiance par bootstrap de manière efficace
- Permettre l'utilisation de méthodes d'interprétabilité

L'agrégation est traitée dans un package différent.

## Prérequis

Le package requiert Python ≥ 3.13, `pandas>=3.0,<4`, `scikit-learn>=1.9,<2`, `numpy>=2.3.1,<3` et
`joblib>=1.5.1,<2` (voir `pyproject.toml`). Il s'appuie sur le Copy-on-Write de pandas 3, sur son dtype
chaîne `str` et sur sa résolution des dates inférée (`us` par défaut). pandas 2 n'est plus pris en charge.

L'extra `pyarrow` est optionnel (`pip install "ts-forecast[pyarrow]"`, ou `uv sync --extra pyarrow`).
pandas utilise alors pyarrow pour stocker le dtype chaîne `str`. La sémantique est la même
(manquant = `NaN`), et le stockage et les opérations sur les chaînes sont plus rapides. Les sorties
textuelles du paquet (fréquences, unités, origines…) sont en dtype `str` avec ou sans pyarrow. La CI exécute
les tests rapides sous les deux stockages.

## Adapters de modèles tiers

`tsforecast.adapters` enveloppe des packages de prévision tiers en régresseurs scikit-learn. Aucun n'est une
dépendance du cœur. Chacun s'installe par son extra (`pip install "ts-forecast[adapters-sktime]"`, ou
`uv sync --extra adapters-sktime`). L'agrégation d'experts (`tsforecast.ensemble`) n'exige aucun extra.

| Extra | Installe | Classe |
|-------|----------|--------|
| `adapters-sktime` | sktime | `SktimeAdapter` |
| `adapters-darts` | darts (impose `pandas<3.1`) | `DartsAdapter` |
| `adapters-hierarchical` | hierarchicalforecast, utilsforecast | `HierarchicalForecastAdapter` |
| `adapters-chronos` | chronos-forecasting (torch, transformers) | `FoundationModelAdapter`, modèles Chronos |
| `adapters-t0` | tfc-t0 (torch) | `FoundationModelAdapter`, modèles t0 |
| `adapters-light` | sktime, darts et hierarchical, sans torch | |
| `adapters-all` | `adapters-light`, `adapters-chronos` et `adapters-t0` | |

Les extras qui incluent `adapters-darts` (`adapters-light`, `adapters-all`) héritent de son plafond
`pandas<3.1`.

**Timestral** n'a pas d'extra et n'est pas compris dans `adapters-all`. Il n'est pas publié sur PyPI et s'installe
à part, depuis Git.

```bash
pip install "timestral @ git+https://github.com/mistralai/timestral.git@a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff"
```

Le code de timestral est sous Apache-2.0, mais ses poids sont sous licence « Modified MIT » avec une contrainte sur
le chiffre d'affaires de l'entreprise de l'utilisateur, à vérifier avant tout usage.

Documentation : [concept](https://qbolliet.github.io/ts-forecast/concepts/adapters/) et
[tutoriel](https://qbolliet.github.io/ts-forecast/tutorials/adapters/) des adapters.

## Test

Les tests utilisent `pytest`. La couverture (lignes et branches) est mesurée par `pytest-cov`
et publiée par Codecov (badges ci-dessus, un global puis un par paquet). Le seuil visé est de
90 % par module.

### Commandes

```bash
python tests/run_tests.py --mode all          # tous les tests
python tests/run_tests.py --mode unit         # tests unitaires (tests/unit/ et tests/support/)
python tests/run_tests.py --mode integration  # tests d'intégration (tests/integration/)
python tests/run_tests.py --mode fast         # tout sauf les tests marqués slow
python tests/run_tests.py --mode coverage     # suite complète + rapports + contrôle du seuil de 90 %
python tests/run_tests.py --path tests/unit/crossvals/base/   # cible libre (fichier, dossier, node id)
```

Le mode `coverage` produit `coverage.xml`, `coverage.json` et `htmlcov/`, puis échoue en listant
les modules de `tsforecast/{utils,delays,imputation,base,crossvals,panel,xy}` sous 90 %.

### Arborescence

```
tests/
├── unit/         # miroir exact de tsforecast/ : un composant, petites données à valeurs d'or
├── integration/  # plusieurs composants publics enchaînés, ou jeux de données réalistes
├── support/      # jeux de données, fixtures, perturbations et doublures partagés
└── run_tests.py  # lanceur
```

### Intégration continue

`.github/workflows/tests.yml` vérifie que les tests (hors `slow`) passent sur chaque pull
request vers `main`. Sur chaque push sur `main`, il mesure la couverture, l'envoie à Codecov
(secret `CODECOV_TOKEN`) et lance les tests `slow` dans un job séparé. La configuration Codecov
est dans `codecov.yml`.
