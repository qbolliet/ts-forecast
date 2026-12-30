# Cross-validation temporelle

## Le problème

La validation croisée classique (`KFold`) répartit les observations au hasard entre entraînement et
test. Sur une série temporelle, le modèle apprend alors sur le futur pour prédire le passé. Ses scores
sont optimistes et ne disent rien de sa performance en production.

`tsforecast.crossvals` fournit des *splitters* qui découpent les données **en respectant leur structure temporelle**.
Hors échantillon, chaque pli reproduit une prévision faite en temps réel. Le modèle n'apprend que
sur des lignes antérieures au test. Un écart (`gap`) retire en plus les lignes dont la cible n'était pas
encore connue à la date de la prévision.

## Deux familles

| Famille | Plis | Le test est… | Usage |
|---------|------|--------------|-------|
| **Hors échantillon** (`TSOutOfSampleSplit`, `PanelOutOfSampleSplit`, `PanelOutOfSampleSplitPerEntity`) | `n_splits`, ou un par élément de `test_indices` | exclu de l'entraînement, qui le précède | estimer l'erreur de prévision |
| **Dans l'échantillon** (`TSInSampleSplit`, `PanelInSampleSplit`, `PanelInSampleSplitPerEntity`) | un seul | inclus dans l'entraînement, qui s'arrête à la dernière ligne de test | mesurer un ajustement historique (rétropolation, estimation révisée d'une période passée) |

![Hors échantillon et dans l'échantillon](../assets/images/crossval_families.png)

Un score dans l'échantillon est toujours plus favorable qu'un score hors échantillon sur la même
période. Il ne sert donc pas à estimer une erreur de prévision.

## Séries temporelles et panels

Chaque famille se décline en trois classes :

- **`TS*Split`** découpe une **série temporelle** unique. Elle est indexée par des dates, des périodes
  ou des nombres, ou c'est un tableau pris dans l'ordre de ses lignes. Un `MultiIndex` est refusé.
- **`Panel*Split`** découpe un **panel**, indexé par un `MultiIndex` dont le dernier niveau porte la date
  et les autres l'entité. Les **mêmes dates de test** valent pour toutes les entités et un pli
  contient toutes les entités. Un modèle apprend donc sur toutes les entités jusqu'à une date donnée et
  prédit pour toutes les entités.
- **`Panel*SplitPerEntity`** découpe chaque entité d'un panel **sur ses propres dates**, avec un pli par
  entité et par découpage. Un modèle est entraîné et évalué indépendamment sur chaque entité.

Sur un panel, `gap`, `test_size` et `max_train_size` se comptent en dates de chaque entité. La
différence entre les deux variantes n'apparaît que sur un panel **déséquilibré**.

![Panel : dates communes ou propres à chaque entité](../assets/images/crossval_panel.png)

Avec des dates communes, une entité qui ne porte pas la première date de test d'un pli n'y est pas
testée (un avertissement le signale) mais reste dans l'entraînement, sur ses dates antérieures au
test moins le `gap`. Une entité testée doit garder au moins une date d'entraînement, sinon le
découpage est refusé. La variante `PerEntity` écarte, avec un avertissement, une entité trop
courte pour un pli.

## Les règles du découpage

Le découpage se fait **par position**, sur les données triées par date (par entité puis par date
pour un panel). `split` renvoie les positions des lignes de `X` tel qu'il est passé.

- **Plis par défaut** (sans `test_indices`). Hors échantillon, les plis sont `n_splits` blocs de test
  adjacents et le dernier se termine à la dernière date, comme le `TimeSeriesSplit` de scikit-learn. Dans
  l'échantillon, le pli unique teste les `test_size` dernières lignes. Sur un panel, ce sont les
  dernières dates du panel (`Panel*Split`) ou de chaque entité (`PerEntity`).
- **`test_size`** est le nombre de lignes (de dates par entité) de chaque test. Il vaut par défaut
  `n_samples // (n_splits + 1)` pour une série, et 1 sur un panel ou lorsque `test_indices` est précisé.
  Un alias de période (`"YE"`) teste des périodes calendaires complètes (section suivante).
- **`gap`** (hors échantillon) est le nombre de lignes retirées entre l'entraînement et le test. Pour un
  horizon `h` et une cible publiée `d` périodes après sa période, l'écart minimal sans fuite est
  `gap = h + d − 1`. Le [tutoriel](../tutorials/pseudo_real_time_forecast.md#3-choisir-le-gap)
  le justifie. Les lignes retirées portent pourtant des covariables connues à l'origine du test. Pour
  un modèle qui les utilise, il faut appliquer `MaskUnpublishedTarget(gap=h + d - 1)` en première étape
  d'un `XYPipeline`, avec un splitter à `gap=0` (voir
  [gap du splitter ou masque](#gap-du-splitter-ou-masque)). Ce transformer conserve les covariables disponibles à l'entraînement et masque la cible.
- **`max_train_size`** plafonne l'entraînement, qui devient une **fenêtre glissante** au lieu
  d'une fenêtre extensible depuis la première date. Dans l'échantillon, la fenêtre couvre au moins
  toute la période de test.
- **`test_indices`** donne des débuts de test explicites. Chacun ouvre un pli hors échantillon de
  `test_size` lignes, coupé à la fin des données ou de l'entité. Un élément est une position
  entière, une date (chaîne, `Timestamp`, `datetime`, `date`, `numpy.datetime64`, `Period`) ou, pour
  un panel, un couple `(entité, date)`. Une date vaut pour toutes les entités qui la portent. Une
  position ou un couple ouvre un pli limité à son entité. Dans l'échantillon, plusieurs éléments
  désignent exactement leurs lignes et `test_size` n'est pas utilisé.

Un index de dates, de périodes ou de nombres non trié est trié avec un avertissement. Un index de
libellés (chaînes) doit déjà être trié, car son ordre alphabétique n'est pas chronologique
(`'02/2024'` précède `'12/2023'`). Il est préférable de le convertir avec `pd.to_datetime`. Une date répétée (un couple
entité-date répété pour un panel) est refusée, comme une configuration qui laisserait un pli sans
entraînement.

### Gap du splitter ou masque

À l'origine `T`, les lignes du `gap` ont des covariables connues mais des cibles non publiées. Deux
montages évitent la fuite :

- Le `gap` du splitter retire ces lignes.
- `MaskUnpublishedTarget(gap=h + d - 1)`, en première étape d'un `XYPipeline` et avec un splitter à
  `gap=0`, garde ces lignes et cache leurs cibles à l'entraînement.

| Modèle | Splitter avec `gap = h + d − 1` | Masque, splitter à `gap=0` |
|--------|----------------------------------|-----------------------------|
| Régression ligne à ligne : estimateur sklearn, `YfromX`, darts `'row'` | sans perte | mêmes prévisions (`DropNaNTarget` après le masque pour un estimateur sklearn) |
| Modèle qui ne lit pas `X` : dérive, lissage exponentiel, Theta | sans perte | mêmes prévisions |
| Modèle qui lit `X` à chaque date jusqu'à la prévision : `SARIMAX`, darts à covariables, modèle de fondation en mode `'known'` | `ValueError`, ou covariables du `gap` lues comme inconnues, avec un avertissement | covariables du `gap` lues, comme en production |

Pour les deux premières familles, le masque ne change rien et le `gap` du splitter suffit. Le
[tutoriel](../tutorials/pseudo_real_time_forecast.md#8-covariables-connues-sur-le-gap-maskunpublishedtarget)
compare les deux montages sur un exemple.

## Périodes calendaires

`test_size` accepte aussi un **alias de période** : `"YE"` (années civiles), `"QE"` (trimestres),
`"2QE"` (semestres), `"YE-JUN"` (exercices de juillet à juin), `"QS-JUL"`... Chaque pli teste alors
toutes les lignes datées dans une période calendaire, quel que soit leur nombre (douze mois, quatre
trimestres, 52 ou 53 semaines). Les règles sont les suivantes :

- **Période d'une ligne**. C'est celle qui contient sa date. Une grille de début (`MS`, `QS`) ou de fin de
  période (`ME`, `QE`) range donc ses lignes dans la même année. Une période multipliée (`"2QE"`) est
  calée sur l'époque Unix, comme pour `get_period_boundaries`.
- **Plis par défaut**. Les plis testent les `n_splits` dernières périodes **complètes**, une par pli. Une
  période au moins doit les précéder pour l'entraînement.
- **Fin incomplète**. Si les données s'arrêtent avant la fin de leur dernière période (dernière date en
  septembre avec `"YE"`), celle-ci n'est **ni testée ni apprise**. La complétude se lit sur la grille
  détectée des dates. La date de grille qui suit la dernière date doit atteindre la fin de la période.
  Une période trouée au milieu des données reste complète.
- **`test_indices`**. Chaque élément ouvre un pli sur la période qui contient sa ligne. Une date vaut
  pour toutes les entités, alors qu'une position ou un couple `(entité, date)` ne vaut que pour son
  entité. Une date dans la période incomplète est refusée.
- **`gap` et `max_train_size`**. Ils restent comptés en lignes (en dates par entité), donc en pas de la
  grille sur des données régulières.
- **Panel**. Les périodes et leur complétude se lisent sur l'ensemble des dates du panel. Une entité
  est testée sur les lignes qu'elle porte dans la période. Une entité qui s'arrête en mai l'est donc de
  janvier à mai. Une entité absente de la période est signalée et ne fait qu'apprendre.
  `PerEntity` juge chaque entité sur ses propres dates et écarte sa dernière année incomplète.
- **Dans l'échantillon**. Le pli unique teste la dernière période complète, ou les périodes des
  `test_indices`.

L'index doit porter des dates (`datetime64`, ou des périodes `Period`). Un tableau ou un index de
nombres est refusé avec un alias.

## Hiérarchies temporelles : `PeriodOutOfSampleSplit`

Une hiérarchie temporelle au format long porte une ligne par nœud et par période de chaque niveau. Une
année compte ainsi douze lignes mensuelles, quatre trimestrielles et une annuelle, et un niveau d'index
donne le niveau temporel de chaque ligne. Les splitters génériques ne conviennent pas à ce format, même
avec `test_size="YE"`, car ils lisent chaque niveau temporel comme une entité :

- `PanelOutOfSampleSplit` lève une `ValueError`, car ces entités ne sont pas sur une grille commune.
- `PanelOutOfSampleSplitPerEntity` découpe chaque niveau à part, si bien qu'aucun pli ne réunit les nœuds
  d'une période.

De plus, un splitter qui ne connaît que la **date** de chaque ligne ne peut pas exclure de l'entraînement
un agrégat daté du début de sa période qui **chevauche le `gap` ou le test**. L'année 2023, datée du
1ᵉʳ janvier, couvre par exemple décembre 2023, qu'un `gap` de deux mois retire pourtant.

`PeriodOutOfSampleSplit(temporal_hierarchy, n_splits=2, test_indices=None, max_train_size=None,
test_periods=1, gap=0, temporal_level=None, temporal_origin=None)` connaît la période couverte par chaque
ligne. Son calendrier est celui de `HierarchicalForecastAdapter`. Il suit les années civiles pour
`{"year": 12, "quarter": 3, "month": 1}` sur une grille mensuelle, ou des périodes calées sur
`temporal_origin`. Ses règles reprennent celles de l'alias de période, comptées en **pas fins** au lieu de
lignes :

- **Plis**. Ce sont `n_splits` blocs adjacents de `test_periods` périodes du niveau le plus agrégé, qui
  finissent à la dernière période complète. Avec `test_indices` (des dates), chaque bloc commence à la
  période de sa date, pour toutes les séries.
- **Périodes incomplètes**. Une série (niveaux d'index hors niveau temporel et date) est complète dans
  une période si elle y porte tous les nœuds des niveaux temporels qu'elle a dans `X`. La dernière
  période de `X` n'est ni testée ni apprise si aucune série ne la couvre entièrement. Dans une période
  testée, une série incomplète est signalée et non testée, puisque la réconciliation refuserait sa
  période.
- **Entraînement**. Il garde les lignes dont le nœud se termine au moins `gap + 1` pas fins avant le
  premier pas du test. Avec `max_train_size`, il ne garde que celles dont le nœud tient entièrement dans
  les `max_train_size` pas fins qui précèdent le `gap`.

Seul le test doit couvrir des périodes complètes. La réconciliation temporelle ne lit aucune ligne
d'entraînement. Elle y accepte donc des années incomplètes.
Le tutoriel des [adapters](../tutorials/adapters.md#49-hierarchies-temporelle-et-cross-temporelle)
l'utilise avec `cross_val_score` et `GridSearchCV`.

## Compatibilité scikit-learn

Les splitters implémentent `split(X, y=None, groups=None)` et `get_n_splits()`, et s'utilisent
partout où sklearn attend un `cv` :

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, cross_validate
from tsforecast.crossvals import TSOutOfSampleSplit

dates = pd.date_range("2020-01-01", periods=60, freq="MS")
X = pd.DataFrame({"x": np.arange(60.0)}, index=dates)
y = 2 * X["x"] + 1

cv = TSOutOfSampleSplit(n_splits=5, test_size=6, gap=1)
cross_validate(Ridge(), X, y, cv=cv, scoring="neg_root_mean_squared_error")
GridSearchCV(Ridge(), {"alpha": [0.1, 1.0, 10.0]}, cv=cv).fit(X, y)
```

- **Nombre de plis**. Comme pour sklearn, `get_n_splits()` se calcule sur les paramètres seuls
  (le nombre de `test_indices` s'il y en a, `n_splits` sinon, 1 dans l'échantillon). Les variantes
  `PerEntity` font exception, car leur nombre de plis dépend des entités et de leurs dates.
  `get_n_splits(X)` exige alors les données et compte exactement les plis produits. `GridSearchCV` les
  lui transmet.
- **Entités**. Les splitters de panel lisent les entités dans l'index. `groups` est facultatif et
  doit les répéter ligne à ligne. Les splitters `TS*` ignorent `groups`, avec un avertissement.
- **Cible**. Un `y` pandas doit avoir l'index de `X`.
- **Clonage**. `get_params` et `set_params` lisent les paramètres du constructeur. `sklearn.base.clone`
  copie donc un splitter, et un `GridSearchCV` muni d'un splitter s'imbrique dans `cross_validate`.

## Pour aller plus loin

- Tutoriel : [Ensembles train/test rigoureux](../tutorials/pseudo_real_time_forecast.md)
- Notebook : `notebooks/3 - Crossvals.ipynb`, qui trace les plis de chaque classe
- API : [TSOutOfSampleSplit](../api/crossvals/TSOutOfSampleSplit.md),
  [TSInSampleSplit](../api/crossvals/TSInSampleSplit.md),
  [PanelOutOfSampleSplit](../api/crossvals/PanelOutOfSampleSplit.md),
  [PanelInSampleSplit](../api/crossvals/PanelInSampleSplit.md),
  [PanelOutOfSampleSplitPerEntity](../api/crossvals/PanelOutOfSampleSplitPerEntity.md),
  [PanelInSampleSplitPerEntity](../api/crossvals/PanelInSampleSplitPerEntity.md),
  [PeriodOutOfSampleSplit](../api/crossvals/PeriodOutOfSampleSplit.md),
  et les classes de base [OutOfSampleSplit](../api/crossvals/OutOfSampleSplit.md),
  [InSampleSplit](../api/crossvals/InSampleSplit.md)
- Délais des covariables : [concept des délais de publication](publication_delays.md)
- Résumé des plis pour le tracking : [`split_summary`](../guides/mlflow_tracking.md)
