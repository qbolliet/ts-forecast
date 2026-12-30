# Tutoriel : ensembles d'entraînement et de test en pseudo temps réel

Ce tutoriel évalue un modèle de prévision comme s'il avait tourné en production. À chaque pli, le
modèle n'apprend que sur ce qui était connu à la date de la prévision. Le tutoriel construit le jeu
de données, déduit le `gap` de l'horizon et du délai de publication de la cible, puis découpe une
série temporelle et un panel avec les splitters de `tsforecast.crossvals`. Il garde enfin les
covariables du `gap` sans leurs cibles, avec `MaskUnpublishedTarget`.

Le [concept](../concepts/cross_validation.md) présente les deux familles de découpage (hors
échantillon, dans l'échantillon) et les variantes de panel.

## Table des matières

- [1. Données](#1-donnees)
- [2. Le jeu de données d'apprentissage](#2-le-jeu-de-donnees-dapprentissage)
- [3. Choisir le `gap`](#3-choisir-le-gap)
- [4. Découper une série : `TSOutOfSampleSplit`](#4-decouper-une-serie-tsoutofsamplesplit)
- [5. Évaluer un modèle](#5-evaluer-un-modele)
- [6. Dans l'échantillon : `TSInSampleSplit`](#6-dans-lechantillon-tsinsamplesplit)
- [7. Panel : `PanelOutOfSampleSplit` et `PanelOutOfSampleSplitPerEntity`](#7-panel-paneloutofsamplesplit-et-paneloutofsamplesplitperentity)
- [8. Covariables connues sur le `gap` : `MaskUnpublishedTarget`](#8-covariables-connues-sur-le-gap-maskunpublishedtarget)
- [9. Erreurs fréquentes](#9-erreurs-frequentes)

## 1. Données

Une production mensuelle (`production`) suit, avec trois mois de retard, un indicateur de climat
des affaires (`climat`), sur dix ans :

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
dates = pd.date_range("2015-01-01", "2024-12-01", freq="MS", name="date")
t = np.arange(len(dates) + 3)
climate = np.sin(2 * np.pi * t / 30) + rng.normal(0, 0.2, len(t))
data = pd.DataFrame({
    "climat": climate[3:],
    "production": 100 + 0.1 * t[3:] + 3 * climate[:-3] + rng.normal(0, 0.5, len(dates)),
}, index=dates)
```

## 2. Le jeu de données d'apprentissage

Deux grandeurs fixent ce qu'un modèle peut connaître dans un contexte d'apprentissage supervisé :

- L'**horizon** est noté `h`. À l'**origine** `t`, date à laquelle la prévision est faite, on prévoit la
  valeur de la période `t + h`. Avec `h = 0`, on estime la période en cours.
- Le **délai de publication** de la cible est noté `d`. La valeur de la période `s` n'est connue qu'à partir
  de l'origine `s + d`. Un indice mensuel publié le 15 du mois suivant a `d = 1` pour des
  prévisions faites le 20 de chaque mois, et `d = 2` pour des prévisions faites le 10.

Le jeu de données d'entraînement associe à chaque origine `t` les covariables connues en `t` et la cible
`y(t + h)`. Ici, `h = 2` et `d = 1` :

```python
h, d = 2, 1
supervised = pd.DataFrame({
    "climat": data["climat"],
    "climat_lag1": data["climat"].shift(1),
    "production_publiee": data["production"].shift(d),   # dernière valeur publiée en t
    "cible": data["production"].shift(-h),               # valeur à prévoir, y(t + h)
}).dropna()
X, y = supervised.drop(columns="cible"), supervised["cible"]
len(X), X.index[0], X.index[-1]
# (117, Timestamp('2015-02-01 00:00:00'), Timestamp('2024-10-01 00:00:00'))
```

- **`shift` décale des lignes**, non des dates. La série doit donc être régulière (un mois par ligne,
  sans trou).
- **Les covariables sont celles connues à l'origine**. La production entre dans `X` décalée de
  `d` mois. Les délais des covariables se traitent en amont avec
  [`PublicationDelayTransformer`](publication_delays.md#6-evaluer-un-modele-avec-delais).

## 3. Choisir le `gap`

À l'origine `T` (première ligne de test d'un pli), une ligne `s` ne peut servir à l'entraînement
que si sa cible `y(s + h)` est publiée, soit `s + h ≤ T − d`. Le splitter laisse `gap` lignes entre
la dernière ligne d'entraînement et `T`. L'écart minimal sans fuite est donc :

$$\text{gap} = h + d - 1$$

![Choisir le gap](../assets/images/crossval_gap_rule.png)

La fonction `leaks` vérifie la règle pli par pli :

```python
from tsforecast.crossvals import TSOutOfSampleSplit

def leaks(splitter, X, h, d):
    """Pour chaque pli : le modèle apprend-il une cible encore inconnue à la première origine de test ?"""
    origins = X.index.to_period("M")
    return [origins[train].max() + h > origins[test].min() - d for train, test in splitter.split(X)]

for gap in range(4):
    print(gap, leaks(TSOutOfSampleSplit(n_splits=4, test_size=6, gap=gap), X, h, d))
# 0 [True, True, True, True]
# 1 [True, True, True, True]
# 2 [False, False, False, False]
# 3 [False, False, False, False]
```

En deçà de `h + d − 1`, chaque pli apprend des cibles encore inconnues à la date de la prévision et
ses scores sont optimistes. Au-delà, le découpage retire des lignes d'entraînement sans nécessité.

## 4. Découper une série : `TSOutOfSampleSplit`

Sans `test_indices`, le splitter produit `n_splits` tests adjacents de `test_size` lignes, et le
dernier se termine à la dernière ligne. L'entraînement va de la première ligne au test, moins
`gap` lignes :

```python
cv = TSOutOfSampleSplit(n_splits=4, test_size=6, gap=h + d - 1)
for train, test in cv.split(X):
    print(f"entraînement {X.index[train[0]]:%Y-%m} → {X.index[train[-1]]:%Y-%m}"
          f" | test {X.index[test[0]]:%Y-%m} → {X.index[test[-1]]:%Y-%m}")
# entraînement 2015-02 → 2022-08 | test 2022-11 → 2023-04
# entraînement 2015-02 → 2023-02 | test 2023-05 → 2023-10
# entraînement 2015-02 → 2023-08 | test 2023-11 → 2024-04
# entraînement 2015-02 → 2024-02 | test 2024-05 → 2024-10
```

`max_train_size` remplace la fenêtre extensible par une fenêtre glissante, pour un modèle qui
oublie le passé lointain :

```python
cv_rolling = TSOutOfSampleSplit(n_splits=4, test_size=6, gap=h + d - 1, max_train_size=36)
[len(train) for train, _ in cv_rolling.split(X)]
# [36, 36, 36, 36]
```

`test_indices` place les tests sur des épisodes choisis. Chaque élément ouvre un pli de
`test_size` lignes, et `get_n_splits()` vaut leur nombre.

```python
cv_dates = TSOutOfSampleSplit(test_indices=["2020-01-01", "2022-07-01"], test_size=12, gap=h + d - 1)
for train, test in cv_dates.split(X):
    print(f"entraînement → {X.index[train[-1]]:%Y-%m} | test {X.index[test[0]]:%Y-%m} → {X.index[test[-1]]:%Y-%m}")
# entraînement → 2019-10 | test 2020-01 → 2020-12
# entraînement → 2022-04 | test 2022-07 → 2023-06
```

Avec un **alias de période** pour `test_size` (`"YE"`, `"QE"`, `"YE-JUN"` pour des exercices de juillet
à juin), chaque pli teste une période calendaire complète, ici une année d'origines. Les dernières
origines s'arrêtent en octobre 2024. L'année 2024 est donc incomplète et n'est ni testée ni apprise.

```python
cv_years = TSOutOfSampleSplit(n_splits=3, test_size="YE", gap=h + d - 1)
for train, test in cv_years.split(X):
    print(f"entraînement → {X.index[train[-1]]:%Y-%m} | test {X.index[test[0]]:%Y-%m} → {X.index[test[-1]]:%Y-%m}")
# entraînement → 2020-10 | test 2021-01 → 2021-12
# entraînement → 2021-10 | test 2022-01 → 2022-12
# entraînement → 2022-10 | test 2023-01 → 2023-12
```

Le `gap` reste compté en lignes. Pour une hiérarchie temporelle (lignes mensuelles, trimestrielles et
annuelles dans un même jeu), `PeriodOutOfSampleSplit` écarte en plus de l'entraînement les agrégats qui
chevauchent le `gap` (voir le [concept](../concepts/cross_validation.md#hierarchies-temporelles-periodoutofsamplesplit)).

<!-- doc-args: tsforecast.crossvals.TSOutOfSampleSplit -->
| Argument | Type | Description |
|----------|------|-------------|
| `n_splits` | `int` | Nombre de plis sans `test_indices` (au moins 2, défaut 5). |
| `test_indices` | positions, dates ou `None` | Débuts de test explicites, chacun ouvrant un pli : positions entières, ou dates (chaînes, `Timestamp`, `datetime`, `date`, `numpy.datetime64`, `Period`) recherchées dans l'index. Une chaîne partielle (`'2024-05'`) doit désigner une seule ligne. Une valeur seule vaut un début. |
| `max_train_size` | `int` ou `None` | Nombre maximal de lignes d'entraînement (fenêtre glissante) ; `None` (défaut) : fenêtre extensible depuis la première ligne. |
| `test_size` | `int`, `str` ou `None` | Nombre de lignes de chaque test. Par défaut, `n_samples // (n_splits + 1)`, ou 1 avec `test_indices` ; un test est coupé à la fin des données. Un alias de période (`"YE"`) teste une période calendaire complète par pli (les `n_splits` dernières, ou celle de chaque `test_indices`). |
| `gap` | `int` | Nombre de lignes retirées entre l'entraînement et le test (défaut 0) : `h + d − 1` (section 3). |
<!-- /doc-args -->

Référence complète : [API `TSOutOfSampleSplit`](../api/crossvals/TSOutOfSampleSplit.md).

Un pli qui n'aurait aucune ligne d'entraînement lève une `ValueError`. `split` renvoie les
positions des lignes de `X` tel qu'il est passé. Un index non trié est trié en interne, avec un
avertissement, et `X.iloc[train]` reste correct.

## 5. Évaluer un modèle

Le splitter se passe en `cv` aux fonctions de scikit-learn :

```python
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_validate

scores = cross_validate(Ridge(), X, y, cv=cv, scoring="neg_mean_absolute_error")
(-scores["test_score"]).round(3)
# array([1.724, 0.918, 1.15 , 2.665])
```

Un pli de `test_size` lignes simule un modèle réentraîné toutes les `test_size` périodes. Les
origines suivantes du test sont prévues sans les données publiées depuis la première. Pour simuler
un réentraînement mensuel sur les deux dernières années, il faut un pli d'une ligne par mois :

```python
monthly = TSOutOfSampleSplit(n_splits=24, test_size=1, gap=h + d - 1)
scores = cross_validate(Ridge(), X, y, cv=monthly, scoring="neg_mean_absolute_error")
print(f"MAE moyenne : {-scores['test_score'].mean():.3f}")
# MAE moyenne : 1.605
```

## 6. Dans l'échantillon : `TSInSampleSplit`

`TSInSampleSplit` produit un seul pli dont l'entraînement **contient** la période de test et
s'arrête à sa dernière ligne. Il mesure la qualité d'un ajustement historique (rétropolation,
estimation révisée d'une période passée), jamais une erreur de prévision. L'exemple évalue une forêt
aléatoire sur les mêmes douze dernières origines, hors échantillon puis dans l'échantillon :

```python
from sklearn.ensemble import RandomForestRegressor
from tsforecast.crossvals import TSInSampleSplit

first_test = X.index[-12]
for name, splitter in {
    "hors échantillon": TSOutOfSampleSplit(test_indices=first_test, test_size=12, gap=h + d - 1),
    "dans l'échantillon": TSInSampleSplit(test_indices=first_test, test_size=12),
}.items():
    scores = cross_validate(RandomForestRegressor(random_state=0), X, y, cv=splitter,
                            scoring="neg_mean_absolute_error")
    print(f"{name:>18} : MAE = {-scores['test_score'][0]:.3f}")
#   hors échantillon : MAE = 2.058
# dans l'échantillon : MAE = 0.541
```

L'écart mesure ce que le modèle a mémorisé de la période de test.

<!-- doc-args: tsforecast.crossvals.TSInSampleSplit -->
| Argument | Type | Description |
|----------|------|-------------|
| `n_splits` | `int` | Fixe seulement la taille de test par défaut, `n_samples // (n_splits + 1)` (au moins 2, défaut 5) ; le découpage a toujours un seul pli. |
| `test_indices` | positions, dates ou `None` | Lignes de test : un élément ouvre `test_size` lignes à partir de lui ; plusieurs éléments désignent exactement leurs lignes, `test_size` n'étant alors pas utilisé. `None` (défaut) : les dernières lignes. |
| `max_train_size` | `int` ou `None` | Nombre maximal de lignes d'entraînement, porté au besoin à l'étendue du test pour que toute ligne de test soit apprise ; `None` (défaut) : tout l'historique. |
| `test_size` | `int`, `str` ou `None` | Nombre de lignes de la période de test (voir `n_splits` et `test_indices` pour les valeurs par défaut). Un alias de période (`"YE"`) teste la dernière période complète, ou celles des `test_indices`. |
<!-- /doc-args -->

Référence complète : [API `TSInSampleSplit`](../api/crossvals/TSInSampleSplit.md).

## 7. Panel : `PanelOutOfSampleSplit` et `PanelOutOfSampleSplitPerEntity`

Le panel porte la même relation pour trois pays aux couvertures différentes. `DE` s'arrête en
septembre 2024 et `IT` commence en 2017. Le jeu supervisé se construit **entité par entité**, car un
`shift` sur tout le panel ferait passer la cible d'une entité dans la ligne d'une autre.

```python
spans = {"FR": ("2015-01-01", "2024-12-01"), "DE": ("2015-01-01", "2024-09-01"),
         "IT": ("2017-01-01", "2024-12-01")}
frames = {}
for seed, (entity, (start, end)) in enumerate(spans.items()):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="MS", name="date")
    t = np.arange(len(idx) + 3)
    climate = np.sin(2 * np.pi * t / 30) + rng.normal(0, 0.2, len(t))
    frames[entity] = pd.DataFrame({
        "climat": climate[3:],
        "production": 100 + 0.1 * t[3:] + 3 * climate[:-3] + rng.normal(0, 0.5, len(idx)),
    }, index=idx)
panel = pd.concat(frames, names=["entity"])        # MultiIndex (entity, date)

by_entity = panel.groupby(level="entity")
panel_supervised = pd.DataFrame({
    "climat": panel["climat"],
    "climat_lag1": by_entity["climat"].shift(1),
    "production_publiee": by_entity["production"].shift(d),
    "cible": by_entity["production"].shift(-h),
}).dropna()
X_panel, y_panel = panel_supervised.drop(columns="cible"), panel_supervised["cible"]
```

### 7.1 Dates de test communes : `PanelOutOfSampleSplit`

Les mêmes dates de test valent pour toutes les entités, et chaque pli les contient toutes. Un
modèle qui mutualise les entités n'apprend donc jamais sur la période de test d'une autre. Les entités
sont lues dans l'index (`groups` est facultatif) :

```python
from tsforecast.crossvals import PanelOutOfSampleSplit

cv_panel = PanelOutOfSampleSplit(n_splits=4, test_size=3, gap=h + d - 1)
scores = cross_validate(Ridge(), X_panel, y_panel, cv=cv_panel, scoring="neg_mean_absolute_error")
# UserWarning: Cannot find test period '2024-08-01 00:00:00' for entity 'DE'; the entity is not tested in this fold
(-scores["test_score"]).round(3)
# array([1.41 , 1.498, 1.866, 2.424])
```

Les tests couvrent les douze dernières origines du panel, de novembre 2023 à octobre 2024. La
dernière origine de `DE` est juillet 2024. Au dernier pli (août à octobre), `DE` n'est donc pas testée,
mais elle reste dans l'entraînement, sur ses origines antérieures au test moins le `gap`.

<!-- doc-args: tsforecast.crossvals.PanelOutOfSampleSplit -->
| Argument | Type | Description |
|----------|------|-------------|
| `n_splits` | `int` | Nombre de plis sans `test_indices` (au moins 2, défaut 5) : les derniers blocs de `test_size` dates du panel. |
| `test_indices` | dates, couples, positions ou `None` | Débuts de test explicites. Une date ouvre un pli pour chaque entité qui la porte ; un couple `(entité, date)` ou une position entière ouvre un pli limité à son entité. |
| `max_train_size` | `int` ou `None` | Nombre maximal de dates d'entraînement par entité ; `None` (défaut) : fenêtre extensible. |
| `test_size` | `int`, `str` ou `None` | Nombre de dates de test par entité et par pli (défaut 1), coupé à la fin de chaque entité. Un alias de période (`"YE"`) teste une période calendaire complète du panel par pli, chaque entité sur les dates qu'elle y porte. |
| `gap` | `int` | Nombre de dates retirées, dans chaque entité, entre l'entraînement et le test (défaut 0). |
<!-- /doc-args -->

Référence complète : [API `PanelOutOfSampleSplit`](../api/crossvals/PanelOutOfSampleSplit.md).

### 7.2 Dates propres à chaque entité : `PanelOutOfSampleSplitPerEntity`

Chaque entité est découpée sur ses propres dernières dates, avec un pli par entité et par
découpage. `DE` est ainsi testée sur ses douze dernières origines. Les arguments sont ceux de
`PanelOutOfSampleSplit`. Le nombre de plis dépend des données, et `get_n_splits` exige `X`.

```python
from tsforecast.crossvals import PanelOutOfSampleSplitPerEntity

cv_entity = PanelOutOfSampleSplitPerEntity(n_splits=4, test_size=3, gap=h + d - 1)
cv_entity.get_n_splits(X_panel)
# 12

scores = cross_validate(Ridge(), X_panel, y_panel, cv=cv_entity, scoring="neg_mean_absolute_error")
entities = [X_panel.index[test[0]][0] for _, test in cv_entity.split(X_panel)]
pd.Series(-scores["test_score"], index=entities).groupby(level=0, sort=False).mean().round(3)
# FR    1.919
# DE    1.111
# IT    2.263
# dtype: float64
```

Les plis viennent découpage par découpage, puis entité par entité. Chaque score porte donc sur une
seule entité. `GridSearchCV` accepte ce splitter tel quel, en lui transmettant les données.

Les variantes dans l'échantillon, `PanelInSampleSplit` et `PanelInSampleSplitPerEntity`, suivent
les règles de `TSInSampleSplit` entité par entité.

## 8. Covariables connues sur le `gap` : `MaskUnpublishedTarget`

À l'origine `T`, les lignes `T − h − d + 1` à `T − 1` portent des covariables connues en `T`, mais
leurs cibles ne sont pas encore publiées. Le `gap` du splitter retire ces lignes de l'entraînement.
Un modèle qui ne lit que la ligne prévue n'y perd rien. Un modèle qui lit `X` à chaque date jusqu'à
celle de la prévision ne peut plus franchir l'écart. C'est le cas de `SARIMAX`, des modèles darts à
covariables futures et des modèles de fondation à covariables connues. De plus, ces observations peuvent être
utiles pour certaines tâches, comme l'imputation des variables à plus haute fréquence.

`MaskUnpublishedTarget(gap=h + d - 1)` garde ces lignes et cache leurs cibles, à l'entraînement
seulement. Placée en première étape d'un `XYPipeline`, elle remplace le `gap` du splitter, qui passe
à 0. Le modèle voit alors `X` jusqu'à `T − 1` et la cible jusqu'à `T − h − d`, comme en production.

Une régression n'apprend que des lignes qui ont une cible. Avec `DropNaNTarget` après le masque, elle
retrouve exactement les scores de la section 5 :

```python
from tsforecast.xy import DropNaNTarget, MaskUnpublishedTarget, XYPipeline

masked = XYPipeline([
    ("masque", MaskUnpublishedTarget(gap=h + d - 1)),
    ("sans_cible", DropNaNTarget()),
    ("modele", Ridge()),
])
cv_no_gap = TSOutOfSampleSplit(n_splits=4, test_size=6)
scores = cross_validate(masked, X, y, cv=cv_no_gap, scoring="neg_mean_absolute_error")
(-scores["test_score"]).round(3)
# array([1.724, 0.918, 1.15 , 2.665])
```

Au dernier pli, le test commence en mai 2024. Le masque cache donc les cibles des deux dernières origines
d'entraînement, mars et avril.

```python
train, test = list(cv_no_gap.split(X))[-1]
_, y_fold = MaskUnpublishedTarget(gap=h + d - 1).fit_transform(X.iloc[train], y.iloc[train])
y_fold.tail(4).round(2)
# date
# 2024-01-01    109.15
# 2024-02-01    107.98
# 2024-03-01       NaN
# 2024-04-01       NaN
# Freq: MS, Name: cible, dtype: float64
```

`transform` et `predict` ne cachent rien. Les cibles observées d'un test restent intactes pour le
score.

**En production**, le jeu de données d'apprentissage supervisé garde toutes les origines dont les covariables sont connues, et
la cible des dernières manque. Le même pipeline s'ajuste sur les origines antérieures à la dernière,
puis prévoit celle-ci. Ici, la dernière origine est décembre 2024. La production de décembre n'est
publiée qu'en janvier (`d = 1`), donc la cible d'octobre (`y` de décembre) est encore inconnue. Le
masque la cache aussi.

```python
live = pd.DataFrame({
    "climat": data["climat"],
    "climat_lag1": data["climat"].shift(1),
    "production_publiee": data["production"].shift(d),
    "cible": data["production"].shift(-h),
}).dropna(subset=["climat_lag1", "production_publiee"])   # cibles manquantes gardées
X_live, y_live = live.drop(columns="cible"), live["cible"]
model = masked.fit(X_live.iloc[:-1], y_live.iloc[:-1])
model["masque"].cutoff_, model.predict(X_live.iloc[[-1]]).round(2)
# (Timestamp('2024-09-01 00:00:00'), array([111.08]))
```

Sur des données réellement extraites en temps réel, les cibles cachées manquent déjà. Le masque ne
change alors rien, et le même code sert à la validation et à la production.

**Sur un panel**, la coupure est commune. C'est la dernière date d'entraînement, moins `gap` dates de la
grille. Toutes les entités perdent les cibles des mêmes dates. Une entité dont les données
s'arrêtent plus tôt garde celles déjà publiées, que le `gap` d'un splitter lui retirerait. Ici,
toutes les entités ont des lignes à la fin de l'entraînement, et les scores sont ceux de la
section 7.1 :

```python
scores = cross_validate(masked, X_panel, y_panel, cv=PanelOutOfSampleSplit(n_splits=4, test_size=3),
                        scoring="neg_mean_absolute_error")
(-scores["test_score"]).round(3)
# array([1.41 , 1.498, 1.866, 2.424])
```

Les modèles qui lisent les lignes du `gap` sans cible comme des covariables connues sont présentés
dans le [tutoriel des adapters](adapters.md#21-serie-temporelle), avec `SARIMAX`.

**Gap du splitter ou masque ?** Les deux montages sont sans fuite. Ils ne diffèrent que pour les
modèles qui lisent `X` à d'autres dates que celle de la ligne prévue :

| Modèle | Splitter avec `gap = h + d − 1` | Masque, splitter à `gap=0` |
|--------|----------------------------------|-----------------------------|
| Régression ligne à ligne : estimateur sklearn, `YfromX`, darts `'row'` | sans perte | mêmes prévisions (`DropNaNTarget` après le masque pour un estimateur sklearn) |
| Modèle qui ne lit pas `X` : dérive, lissage exponentiel, Theta | sans perte | mêmes prévisions |
| Modèle qui lit `X` à chaque date jusqu'à la prévision : `SARIMAX`, darts à covariables, modèle de fondation en mode `'known'` | `ValueError`, ou covariables du `gap` lues comme inconnues, avec un avertissement | covariables du `gap` lues, comme en production |

Le masque n'est donc nécessaire que pour la dernière famille. Pour les autres, il donne les mêmes
prévisions et permet seulement d'employer le même pipeline en validation et en production. Deux
différences de détail subsistent. La première est la fenêtre glissante (`max_train_size`), décrite dans les
limites ci-dessous. La seconde concerne, sur un panel, une entité dont les données s'arrêtent plus tôt. Avec
le masque, elle garde les cibles déjà publiées que le `gap` du splitter lui retire.

Le masque a les limites suivantes :

- **Première étape**. Une étape placée avant le masque lirait, à l'entraînement, les cibles qu'il
  cache. `XYPipeline` le refuse par une `ValueError` qui nomme les étapes fautives. Les étapes
  `'passthrough'` sont admises.
- **`DropNaNTarget` seulement avant une régression**. Placée avant un modèle qui lit les covariables
  du `gap`, elle retire les lignes que le masque garde pour lui.
- **Fenêtre glissante**. Le `max_train_size` d'un splitter sans `gap` compte les lignes masquées.
  `max_train_size=36` avec le masque équivaut à `max_train_size=34` avec `gap=2`.
- **Dates de la grille**. `gap` compte des dates de la grille, détectée sur l'index. Une date
  manquante parmi les dernières réduit le nombre de lignes masquées, comme dans des données
  publiées.

<!-- doc-args: tsforecast.xy.MaskUnpublishedTarget -->
| Argument | Type | Description |
|----------|------|-------------|
| `gap` | `int` | Nombre de dernières dates de la grille d'entraînement dont la cible est cachée (défaut 0 : rien n'est caché). Pour une cible `y(t + h)` publiée avec un délai `d` : `h + d − 1`, le `gap` du splitter que le masque remplace ; `d − 1` pour une cible brute `y(t)` décalée par une étape suivante. |
<!-- /doc-args -->

Référence complète : [API `MaskUnpublishedTarget`](../api/xy/MaskUnpublishedTarget.md).

## 9. Erreurs fréquentes

| Erreur | Effet | Correction |
|--------|-------|------------|
| `gap=0`, ou `gap=h` en oubliant le délai de la cible | le modèle apprend des cibles non encore publiées : scores optimistes | `gap = h + d − 1` |
| Cible non décalée (`y(t)` sur la ligne `t` alors que l'on prévoit `y(t + h)`) | l'évaluation porte sur un autre horizon | `shift(-h)` de la cible |
| Covariable prise à sa valeur finale (`production` non décalée) | le modèle lit une valeur inconnue à l'origine | décaler de son délai, ou `PublicationDelayTransformer` |
| `shift` sur tout un panel | la cible d'une entité passe dans la ligne d'une autre | `groupby(level="entity").shift(...)` |
| Score dans l'échantillon présenté comme une erreur de prévision | erreur fortement sous-estimée | découpage hors échantillon |
| `MaskUnpublishedTarget` avec un splitter qui garde son `gap` | l'entraînement perd `h + d − 1` lignes de plus | splitter sans `gap` |
| Étape placée avant `MaskUnpublishedTarget` | elle lit les cibles cachées (refusé par `XYPipeline`) | masque en première étape |
| `DropNaNTarget` avant un modèle qui lit les covariables du `gap` | les lignes du `gap` disparaissent, le modèle refuse l'écart | `DropNaNTarget` seulement avant une régression |

## Voir aussi

- [Concept : cross-validation temporelle](../concepts/cross_validation.md)
- Notebook `notebooks/3 - Crossvals.ipynb`, qui trace les plis de chaque classe
- API : [TSOutOfSampleSplit](../api/crossvals/TSOutOfSampleSplit.md),
  [TSInSampleSplit](../api/crossvals/TSInSampleSplit.md),
  [PanelOutOfSampleSplit](../api/crossvals/PanelOutOfSampleSplit.md),
  [PanelOutOfSampleSplitPerEntity](../api/crossvals/PanelOutOfSampleSplitPerEntity.md),
  [MaskUnpublishedTarget](../api/xy/MaskUnpublishedTarget.md)
- [Tutoriel : délais de publication](publication_delays.md), pour les délais des covariables
- [Guide de tracking (MLflow)](../guides/mlflow_tracking.md) : `split_summary`
