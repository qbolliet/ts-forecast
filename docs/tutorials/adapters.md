# Tutoriel : adapters de modèles tiers

Ce tutoriel évalue, sur les mêmes données et avec les mêmes découpages, des modèles de sktime, de
darts, de hierarchicalforecast et des modèles de fondation, puis combine leurs prévisions avec
l'agrégateur d'experts de `tsforecast`. Le [concept](../concepts/adapters.md) énonce les règles que
ces classes appliquent.

## Table des matières

- [1. Données](#1-donnees)
- [2. sktime : `SktimeAdapter`](#2-sktime-sktimeadapter)
- [3. darts : `DartsAdapter`](#3-darts-dartsadapter)
- [4. Réconciliation : `HierarchicalForecastAdapter`](#4-reconciliation-hierarchicalforecastadapter)
- [5. Modèles de fondation : `FoundationModelAdapter`](#5-modeles-de-fondation-foundationmodeladapter)
- [6. Agrégation d'experts : `OnlineAggregator`](#6-agregation-dexperts-onlineaggregator)

Les sections s'exécutent dans l'ordre, car chacune réutilise les données et les objets des précédentes.

## 1. Données

Un panel mensuel de trois pays porte une variable de production (`production`), qui suit avec trois mois de retard
un indicateur de climat des affaires (`climat`). L'Italie commence un an plus tard. On prévoit la
production à l'horizon `h = 2` mois, et la cible est publiée avec un délai `d = 1` mois. La ligne
d'origine `t` porte donc les covariables connues en `t` et la cible `y(t + h)`. Le jeu supervisé se
construit **entité par entité**, comme dans le
[tutoriel pseudo temps réel](pseudo_real_time_forecast.md#7-panel-paneloutofsamplesplit-et-paneloutofsamplesplitperentity).

```python
import numpy as np
import pandas as pd

h, d = 2, 1                                      # horizon et délai de publication de la cible
starts = {"FR": "2019-01-01", "DE": "2019-01-01", "IT": "2020-01-01"}
frames = {}
for seed, (country, start) in enumerate(starts.items()):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, "2024-12-01", freq="MS", name="date")
    t = np.arange(len(dates) + 3)
    climate = np.sin(2 * np.pi * t / 30) + rng.normal(0, 0.2, len(t))
    frames[country] = pd.DataFrame({
        "climat": climate[3:],
        "production": 100 + 0.1 * t[3:] + 3 * climate[:-3] + rng.normal(0, 0.5, len(dates)),
    }, index=dates)
panel = pd.concat(frames, names=["country"])     # MultiIndex (country, date)

by_country = panel.groupby(level="country")
supervised = pd.DataFrame({
    "climat": panel["climat"],
    "production_publiee": by_country["production"].shift(d),   # dernière valeur publiée en t
    "cible": by_country["production"].shift(-h),               # valeur à prévoir, y(t + h)
}).dropna()
X_panel, y_panel = supervised.drop(columns="cible"), supervised["cible"]
X, y = X_panel.loc["FR"], y_panel.loc["FR"]      # la série temporelle : la France
X_panel.groupby(level="country", sort=False).size()
# country
# FR    69
# DE    69
# IT    57
# dtype: int64
```

Les deux découpages laissent `gap = h + d − 1 = 2` lignes entre l'entraînement et le test
([pourquoi](pseudo_real_time_forecast.md#3-choisir-le-gap)). Le dernier pli de chacun sert aux exemples
d'ajustement et de prévision.

```python
from tsforecast.crossvals import PanelOutOfSampleSplit, TSOutOfSampleSplit

cv = TSOutOfSampleSplit(n_splits=3, test_size=3, gap=h + d - 1)
cv_panel = PanelOutOfSampleSplit(n_splits=3, test_size=3, gap=h + d - 1)

train, test = list(cv.split(X))[-1]
X_train, y_train, X_test, y_test = X.iloc[train], y.iloc[train], X.iloc[test], y.iloc[test]
train, test = list(cv_panel.split(X_panel))[-1]
Xp_train, yp_train = X_panel.iloc[train], y_panel.iloc[train]
Xp_test, yp_test = X_panel.iloc[test], y_panel.iloc[test]
f"{X_train.index[-1]:%Y-%m}", [f"{date:%Y-%m}" for date in X_test.index]
# ('2024-05', ['2024-08', '2024-09', '2024-10'])
```

La première ligne de test est à `h + d = 3` mois de la dernière ligne d'entraînement. Aucun adapter
ne reçoit ce nombre. Il le lit dans les index.

### 1.1 Préparer une grille régulière

Le panel ci-dessus est déjà sur une grille régulière, car chaque valeur mensuelle est datée du premier jour
de son mois. Des données brutes le sont rarement. Ici, la France date chaque valeur de son jour de
publication et l'Allemagne de la fin du mois. sktime, darts et les modèles de fondation refusent ces
dates. `diagnose_grid` décrit le problème, entité par entité :

```python
from tsforecast.utils.frequency import diagnose_grid, snap_to_grid

dates = panel.index.get_level_values("date")
country = panel.index.get_level_values("country")
release_day = np.random.default_rng(0).integers(2, 10, len(panel))      # publication du 3 au 10
raw_dates = (dates
             .where(country != "FR", dates + pd.to_timedelta(release_day, unit="D"))
             .where(country != "DE", dates + pd.offsets.MonthEnd(0)))
raw = panel.set_axis(pd.MultiIndex.from_arrays([country, raw_dates]), axis=0)

diagnosis = diagnose_grid(raw)
diagnosis.entities[["frequency", "n_dates", "n_missing", "n_off_grid"]]
#         frequency  n_dates  n_missing  n_off_grid
# country
# FR              M       72         71          72
# DE             ME       72          0           0
# IT             MS       60          0           0
diagnosis.frequency, diagnosis.is_regular
# (None, False)
```

L'Allemagne et l'Italie sont chacune sur une grille complète, mais pas la même (`ME` et `MS`). Aucune
grille n'est donc commune (`frequency` vaut `None`). Les dates de la France n'ont pas de position dans le
mois (`M`). Aucune n'est sur la grille de fin de mois que pandas associe à `M`.

`snap_to_grid` donne à chaque date l'étiquette de sa période sur la grille demandée. C'est le premier jour du
mois sur une grille `MS`. Les valeurs et l'ordre des lignes ne changent pas. Deux lignes d'un même pays
dans un même mois seraient refusées, car le recalage n'agrège jamais.

```python
snapped = snap_to_grid(raw, "MS")
diagnose_grid(snapped).is_regular, snapped.equals(panel)
# (True, True)
```

La préparation se fait sur les données brutes, **avant** de construire le jeu supervisé, et de la même
façon pour les lignes à prévoir. Ce n'est pas une étape de pipeline. `predict` doit en effet rendre une
prévision par ligne reçue, ce qu'une étape qui déplace, ajoute ou retire des lignes romprait
([concept](../concepts/adapters.md#preparer-une-grille-reguliere)). Un pays trimestriel parmi des pays
mensuels relève d'un changement de fréquence (`FrequencyConverter`, `RollingAggregator`). Des trous
se comblent par des lignes `NaN` avec `regularize(data, freq="MS")` si le modèle les refuse.

## 2. sktime : `SktimeAdapter`

```bash
uv pip install -e ".[adapters-sktime]"
```

### 2.1 Série temporelle

L'adapter enveloppe un forecaster sktime non ajusté. Un `NaiveForecaster` de dérive ignore `X` et
prolonge la série des cibles. `YfromX` régresse la cible sur `X`, ligne à ligne.

```python
from sklearn.linear_model import Ridge
from sktime.forecasting.compose import YfromX
from sktime.forecasting.naive import NaiveForecaster
from tsforecast.adapters import SktimeAdapter

drift = SktimeAdapter(NaiveForecaster(strategy="drift")).fit(X_train, y_train)
regression = SktimeAdapter(YfromX(Ridge())).fit(X_train, y_train)
pd.DataFrame({
    "observé": y_test,
    "dérive": drift.predict(X_test),
    "YfromX": regression.predict(X_test),
}, index=X_test.index).round(2)
#             observé  dérive  YfromX
# date
# 2024-08-01   108.89  111.32  110.12
# 2024-09-01   109.75  111.45  110.16
# 2024-10-01   109.09  111.59  109.81
```

Aucun horizon n'est passé, car `predict` demande à sktime les dates des lignes de `X`. La dérive prévoit
ici à 3, 4 et 5 pas, et une ligne demandée seule reçoit la même valeur que dans le lot. `YfromX` donne
la prévision de la régression sklearn ajustée sur les mêmes lignes. Le forecaster passé au
constructeur n'est jamais ajusté.

```python
drift.predict(X_test.iloc[[2]]).round(2)
# array([111.59])
np.allclose(regression.predict(X_test), Ridge().fit(X_train, y_train).predict(X_test))
# True
drift.forecaster.is_fitted, drift.forecaster_.is_fitted
# (False, True)
```

Un forecaster qui exige `X` à toutes les dates jusqu'à la date prévue ne peut pas franchir un `gap`
absent de `X`. L'adapter n'invente aucune valeur :

```python
from sktime.forecasting.sarimax import SARIMAX

try:
    SktimeAdapter(SARIMAX(order=(0, 0, 0), trend="c")).fit(X_train, y_train).predict(X_test)
except ValueError as error:
    print(str(error).split(";")[0])
# SARIMAX needs X on every date between the end of training and the forecast date, but X has no row on '2024-06-01 00:00:00', '2024-07-01 00:00:00'
```

Les covariables de juin et juillet sont pourtant connues à la date de la prévision. Seules leurs
cibles ne sont pas publiées. `MaskUnpublishedTarget`, en première étape d'un `XYPipeline`, garde ces
lignes à l'entraînement et cache leurs cibles. Le splitter passe alors à `gap=0`
([tutoriel pseudo temps réel](pseudo_real_time_forecast.md#8-covariables-connues-sur-le-gap-maskunpublishedtarget)).
L'adapter lit les dernières lignes sans cible comme les covariables connues des premiers pas. SARIMAX
apprend donc la cible jusqu'en mai et lit `X` jusqu'à la date prévue. Les tests du splitter sans `gap` sont
ceux de `cv`.

```python
from tsforecast.xy import MaskUnpublishedTarget, XYPipeline

cv_no_gap = TSOutOfSampleSplit(n_splits=3, test_size=3)
known, _ = list(cv_no_gap.split(X))[-1]
X_known, y_known = X.iloc[known], y.iloc[known]      # entraînement jusqu'en juillet
sarimax = XYPipeline([
    ("masque", MaskUnpublishedTarget(gap=h + d - 1)),
    ("modele", SktimeAdapter(SARIMAX(order=(0, 0, 0), trend="c"))),
])
sarimax.fit(X_known, y_known).predict(X_test).round(2)
# array([110.05, 110.09, 109.74])
```

Un forecaster qui ne lit pas `X` ignore ces lignes. La dérive masquée prévoit donc comme la dérive ajustée
avec le `gap` du splitter.

```python
masked_drift = XYPipeline([
    ("masque", MaskUnpublishedTarget(gap=h + d - 1)),
    ("modele", SktimeAdapter(NaiveForecaster(strategy="drift"))),
])
np.allclose(masked_drift.fit(X_known, y_known).predict(X_test), drift.predict(X_test))
# True
```

### 2.2 Panel

Le panel est passé à sktime dans son format natif. Un forecaster sans support de panel, comme
`YfromX`, est ajusté **une fois par pays** :

```python
panel_regression = SktimeAdapter(YfromX(Ridge())).fit(Xp_train, yp_train)
panel_regression.forecaster_.forecasters_.index.tolist()
# ['DE', 'FR', 'IT']
pooled = Ridge().fit(Xp_train, yp_train)
pd.DataFrame({
    "par pays": panel_regression.predict(Xp_test),
    "mutualisée": pooled.predict(Xp_test),
}, index=Xp_test.index).groupby(level="country", sort=False).head(1).round(2)
#                     par pays  mutualisée
# country date
# FR      2024-08-01    110.12      109.68
# DE      2024-08-01    109.94      109.84
# IT      2024-08-01    102.93      103.17
```

Le modèle est local, donc un pays absent de l'entraînement ne peut pas être prévu :

```python
france_only = SktimeAdapter(YfromX(Ridge())).fit(Xp_train.loc[["FR"]], yp_train.loc[["FR"]])
try:
    france_only.predict(Xp_test)
except ValueError as error:
    print(error)
# Entities unknown at fit: ('DE',), ('IT',)
```

Sur un panel, sktime lit la fréquence de chaque entité sur ses dates d'entraînement. Il a besoin d'au moins
trois observations pour le faire. Si le forecaster échoue alors qu'une entité en a moins, `fit` ou `predict` lève une `ValueError`
qui la nomme.

### 2.3 `cross_val_score`

```python
from sklearn.model_selection import cross_val_score

models = {
    "dérive": SktimeAdapter(NaiveForecaster(strategy="drift")),
    "YfromX": SktimeAdapter(YfromX(Ridge())),
}
for name, model in models.items():
    series = cross_val_score(model, X, y, cv=cv, scoring="neg_mean_absolute_error")
    panels = cross_val_score(model, X_panel, y_panel, cv=cv_panel, scoring="neg_mean_absolute_error")
    print(f"{name:<7} série {(-series).round(2)}  panel {(-panels).round(2)}")
# dérive  série [1.83 3.67 2.21]  panel [1.5  2.54 1.3 ]
# YfromX  série [1.21 2.47 0.79]  panel [1.39 2.34 0.94]
```

### 2.4 `GridSearchCV`

Les paramètres du forecaster se règlent par `forecaster__<paramètre>`, ceux d'un estimateur imbriqué
par un préfixe de plus.

```python
from sklearn.model_selection import GridSearchCV

search = GridSearchCV(
    SktimeAdapter(YfromX(Ridge())),
    {"forecaster__estimator__alpha": [0.1, 1.0, 10.0]},
    cv=cv_panel, scoring="neg_mean_absolute_error",
).fit(X_panel, y_panel)
search.best_params_, (-search.cv_results_["mean_test_score"]).round(3)
# ({'forecaster__estimator__alpha': 1.0}, array([1.557, 1.556, 1.572]))
```

Le forecaster lui-même est un paramètre. La recherche peut ainsi comparer des familles de modèles.

```python
candidates = [NaiveForecaster(strategy="last"), NaiveForecaster(strategy="drift"), YfromX(Ridge())]
search = GridSearchCV(
    SktimeAdapter(NaiveForecaster()), {"forecaster": candidates},
    cv=cv, scoring="neg_mean_absolute_error",
).fit(X, y)
search.best_params_
# {'forecaster': YfromX(estimator=Ridge())}
```

### 2.5 Dans un `XYPipeline`

`DropNaNTarget` retire les lignes sans cible avant l'ajustement, ce qui peut créer des trous et des irrégularités dans la
grille. `YfromX` les accepte. Un forecaster qui ne gère pas les valeurs manquantes est refusé avec
une `ValueError`.

```python
from tsforecast.xy import DropNaNTarget, XYPipeline

y_missing = y_train.copy()
y_missing.iloc[[10, 30]] = np.nan                # deux cibles manquantes
pipe = XYPipeline([("drop", DropNaNTarget()), ("model", SktimeAdapter(YfromX(Ridge())))])
pipe.fit(X_train, y_missing).predict(X_test).round(2)
# array([110.17, 110.2 , 109.86])
```

Des trous restent sur la grille. Des dates hors de toute grille commune, comme celles du panel brut de la
[section 1.1](#11-preparer-une-grille-reguliere), sont refusées avec un renvoi vers les fonctions de
préparation :

```python
try:
    SktimeAdapter(YfromX(Ridge())).fit(raw[["climat"]], raw["production"])
except ValueError as error:
    print(error)
# The entities are not on a common time grid: detected frequencies ['M', 'ME', 'MS']; diagnose the dates with tsforecast.utils.frequency.diagnose_grid, snap them onto their grid with snap_to_grid, and harmonize start / end positions with tsforecast.utils.position.convert_position (FrequencyConverter changes the frequency of an entity)
```

### 2.6 Arguments

<!-- doc-args: tsforecast.adapters.SktimeAdapter -->
| Argument | Type | Description |
|----------|------|-------------|
| `forecaster` | forecaster sktime | Forecaster non ajusté, jamais modifié : `fit` ajuste un clone. Les forecasters qui exigent l'horizon à l'ajustement (réductions directes) sont refusés. |
<!-- /doc-args -->

Après `fit`, les attributs sont `forecaster_` (clone ajusté), `target_names_`, `layout_` (entités, dates et
fréquence d'entraînement), `n_features_in_` et `feature_names_in_`.

Référence complète : [API `SktimeAdapter`](../api/adapters/SktimeAdapter.md).

## 3. darts : `DartsAdapter`

```bash
uv pip install -e ".[adapters-darts]"
```

### 3.1 Série temporelle : trois modes

La configuration du modèle darts choisit le mode de prévision, enregistré dans `mode_`. En mode `'row'`,
chaque ligne est prévue depuis ses seules covariables. En modes `'local'` et `'global'`, la série des
cibles est prolongée jusqu'aux dates des lignes.

```python
from darts.models import LinearRegressionModel, NaiveDrift
from tsforecast.adapters import DartsAdapter

configurations = {
    "ligne à ligne": LinearRegressionModel(lags_future_covariates=[0]),
    "dérive": NaiveDrift(),
    "autorégressif": LinearRegressionModel(lags=3),
}
fitted = {name: DartsAdapter(model).fit(X_train, y_train) for name, model in configurations.items()}
{name: adapter.mode_ for name, adapter in fitted.items()}
# {'ligne à ligne': 'row', 'dérive': 'local', 'autorégressif': 'global'}
pd.DataFrame(
    {name: adapter.predict(X_test) for name, adapter in fitted.items()}, index=X_test.index
).round(2)
#             ligne à ligne  dérive  autorégressif
# date
# 2024-08-01         110.12  111.32         110.81
# 2024-09-01         110.15  111.45         110.92
# 2024-10-01         109.81  111.59         110.96
np.allclose(fitted["dérive"].predict(X_test), drift.predict(X_test))
# True
```

La dérive de darts et celle de sktime donnent les mêmes prévisions à travers le même `gap`. En mode
`'row'`, la distance à l'entraînement ne compte pas, et une ligne d'entraînement se prévoit aussi. Un
modèle qui extrapole ne prévoit que l'après.

```python
fitted["ligne à ligne"].predict(X_train.iloc[:2]).round(2)
# array([102.3 , 103.37])
try:
    fitted["dérive"].predict(X_train.iloc[:2])
except ValueError as error:
    print(str(error).split(" (")[0])
# NaiveDrift extrapolates the target history: it cannot predict rows at or before the last training date of their entity
```

Un modèle qui extrapole **et** lit des covariables les exige à chaque date depuis la fin de
l'entraînement, donc sur le `gap` :

```python
autoregressive = DartsAdapter(LinearRegressionModel(lags=3, lags_future_covariates=[0]))
try:
    autoregressive.fit(X_train, y_train).predict(X_test)
except ValueError as error:
    print(str(error).split(";")[0])
# LinearRegressionModel reads covariates on every date between the end of training and the forecast date, but X has no row on '2024-06-01 00:00:00', '2024-07-01 00:00:00'
```

Avec le masque et le splitter sans `gap` de la [section 2.1](#21-serie-temporelle), la série des
cibles s'arrête en mai, et les covariables de juin et juillet couvrent l'écart :

```python
masked_autoregressive = XYPipeline([
    ("masque", MaskUnpublishedTarget(gap=h + d - 1)),
    ("modele", DartsAdapter(LinearRegressionModel(lags=3, lags_future_covariates=[0]))),
])
masked_autoregressive.fit(X_known, y_known).predict(X_test).round(2)
# array([110.12, 110.02, 109.88])
```

### 3.2 Panel

Le panel devient une série darts par pays, sans covariable partagée entre pays. En mode `'row'`, le
modèle est **mutualisé**. Il équivaut à une régression sklearn sur toutes les lignes, et prévoit un
pays absent de l'entraînement.

```python
from sklearn.linear_model import LinearRegression

row_model = LinearRegressionModel(lags_future_covariates=[0])
panel_row = DartsAdapter(row_model).fit(Xp_train, yp_train)
np.allclose(panel_row.predict(Xp_test), LinearRegression().fit(Xp_train, yp_train).predict(Xp_test))
# True
without_italy = DartsAdapter(row_model).fit(
    Xp_train.drop(index="IT", level="country"), yp_train.drop(index="IT", level="country")
)
without_italy.predict(Xp_test.loc[["IT"]]).round(2)
# array([103.26, 103.7 , 105.06])
```

Un modèle local de darts est ajusté une fois par pays. Les entités inconnues sont alors refusées.

```python
panel_drift = DartsAdapter(NaiveDrift()).fit(Xp_train, yp_train)
len(panel_drift.entity_models_), panel_drift.layout_.entities
# (3, (('FR',), ('DE',), ('IT',)))
```

### 3.3 `cross_val_score`

```python
for name, model in configurations.items():
    adapter = DartsAdapter(model)
    series = cross_val_score(adapter, X, y, cv=cv, scoring="neg_mean_absolute_error")
    panels = cross_val_score(adapter, X_panel, y_panel, cv=cv_panel, scoring="neg_mean_absolute_error")
    print(f"{name:<14} série {(-series).round(2)}  panel {(-panels).round(2)}")
# ligne à ligne  série [1.18 2.44 0.78]  panel [1.33 2.34 0.74]
# dérive         série [1.83 3.67 2.21]  panel [1.5  2.54 1.3 ]
# autorégressif  série [2.73 4.02 1.65]  panel [2.08 3.09 0.72]
```

### 3.4 `GridSearchCV`

`model__<paramètre>` règle le modèle darts et `model__model__<paramètre>` l'estimateur sklearn qu'il
enveloppe.

```python
from darts.models import SKLearnModel

search = GridSearchCV(
    DartsAdapter(SKLearnModel(model=Ridge(), lags_future_covariates=[0])),
    {"model__model__alpha": [0.1, 1.0, 10.0]},
    cv=cv_panel, scoring="neg_mean_absolute_error",
).fit(X_panel, y_panel)
search.best_params_, (-search.cv_results_["mean_test_score"]).round(3)
# ({'model__model__alpha': 0.1}, array([1.472, 1.473, 1.49 ]))
search = GridSearchCV(
    DartsAdapter(LinearRegressionModel(lags=3)), {"model__lags": [1, 3, 12]},
    cv=cv, scoring="neg_mean_absolute_error",
).fit(X, y)
search.best_params_, (-search.cv_results_["mean_test_score"]).round(3)
# ({'model__lags': 12}, array([2.859, 2.802, 1.862]))
```

### 3.5 Arguments

<!-- doc-args: tsforecast.adapters.DartsAdapter -->
| Argument | Type | Description |
|----------|------|-------------|
| `model` | modèle darts | Modèle de prévision non ajusté, jamais modifié : `fit` en construit des copies non entraînées. Sa configuration fixe le mode (`'row'`, `'global'`, `'local'`). Les classifieurs sont refusés. |
<!-- /doc-args -->

Après `fit`, les attributs sont `mode_`, `model_` (modes `'row'` et `'global'`) ou `entity_models_` (mode
`'local'`), `layout_`, `target_names_`, `n_features_in_` et `feature_names_in_`.

Référence complète : [API `DartsAdapter`](../api/adapters/DartsAdapter.md).

## 4. Réconciliation : `HierarchicalForecastAdapter`

```bash
uv pip install -e ".[adapters-hierarchical]"
```

Cet adapter ne construit pas de prévision à proprement parler. Il **réconcilie** des prévisions de base produites en amont, pour que
chaque agrégat égale la somme de ses composantes. `X` porte ces prévisions (une colonne par modèle de
base) et `y` les réalisations, à raison d'une ligne par nœud et par date.

### 4.1 Données et prévisions de base

L'exemple porte sur les ventes mensuelles de trois pays et leur total, cohérentes à chaque date.
`stack_nodes` passe du format large (une colonne par nœud) au format long attendu.

```python
from tsforecast.adapters import stack_nodes, unstack_nodes

months = pd.date_range("2018-01-01", "2023-12-01", freq="MS", name="date")


def monthly_sales(seed, scale=1.0):
    """Ventes mensuelles de trois pays et leur total, une colonne par nœud."""
    rng = np.random.default_rng(seed)
    steps = np.arange(len(months))
    shape = 0.2 * steps + 5 * np.sin(2 * np.pi * steps / 12)
    wide = pd.DataFrame({
        country: scale * (level + shape) + rng.normal(0, 1, len(months))
        for country, level in {"FR": 100, "DE": 150, "IT": 80}.items()
    }, index=months)
    wide["Total"] = wide.sum(axis=1)
    return wide


wide = monthly_sales(seed=0)
sales = stack_nodes(wide).rename("ventes").sort_index()     # MultiIndex (node, date)
sales.head(3).round(2)
# node  date
# DE    2018-01-01    151.00
#       2018-02-01    152.08
#       2018-03-01    156.55
# Name: ventes, dtype: float64
```

Les réconciliateurs qui apprennent les erreurs d'entraînement exigent des prévisions de base **hors
échantillon**. Elles se produisent pli par pli avec un splitter de `tsforecast`
(`cross_val_predict` refuse un découpage qui ne teste pas toutes les lignes). Ici, chaque ligne est
datée de la période **prévue**, à trois mois. Les deux modèles de base sont une régression sur les valeurs
de `t − 3` et `t − 12` et une prévision naïve saisonnière.

```python
from sklearn.model_selection import cross_validate


def base_forecasts(y):
    """Prévisions de base hors échantillon, à trois mois, de chaque série de y."""
    by_series = y.groupby(level=list(range(y.index.nlevels - 1)))
    features = pd.DataFrame({"lag_3": by_series.shift(3), "lag_12": by_series.shift(12)}).dropna()
    splitter = PanelOutOfSampleSplit(n_splits=36, test_size=1, gap=2)
    folds = cross_validate(
        Ridge(), features, y.loc[features.index], cv=splitter, return_estimator=True, return_indices=True
    )
    ridge = pd.Series(np.nan, index=features.index)
    for estimator, rows in zip(folds["estimator"], folds["indices"]["test"]):
        ridge.iloc[rows] = estimator.predict(features.iloc[rows])
    return pd.DataFrame({"ridge": ridge, "saisonnier": features["lag_12"]}).dropna()


X_nodes = base_forecasts(sales)
y_nodes = sales.loc[X_nodes.index]
X_nodes.shape, f"{X_nodes.index.get_level_values('date').min():%Y-%m}"
# ((144, 2), '2021-01')
```

### 4.2 Série temporelle : un arbre de nœuds

Un dictionnaire `{parent: [enfants]}` décrit la hiérarchie sur le niveau d'index des nœuds. Une série
hiérarchique a un niveau de nœuds. Son index est donc un `MultiIndex`, à découper avec un splitter de
**panel**.

```python
from hierarchicalforecast.methods import BottomUp, MinTrace
from tsforecast.adapters import HierarchicalForecastAdapter

tree = {"Total": ["FR", "DE", "IT"]}
cv_nodes = PanelOutOfSampleSplit(n_splits=3, test_size=3, gap=2)
train, test = list(cv_nodes.split(X_nodes))[-1]

ols = HierarchicalForecastAdapter(tree, MinTrace(method="ols"), forecast_columns=["ridge"])
ols = ols.fit(X_nodes.iloc[train], y_nodes.iloc[train])
ols.summing_matrix()
# node    FR   DE   IT
# node
# Total  1.0  1.0  1.0
# FR     1.0  0.0  0.0
# DE     0.0  1.0  0.0
# IT     0.0  0.0  1.0
```

La matrice de sommation a une ligne par nœud et une colonne par feuille. Avant la réconciliation, le
total prévu s'écarte de la somme des pays. Après, l'écart est nul.

```python
def incoherence(forecasts):
    """Écart absolu maximal entre le total et la somme des pays."""
    nodes = unstack_nodes(forecasts)
    return float((nodes["Total"] - nodes[["FR", "DE", "IT"]].sum(axis=1)).abs().max().round(6))


base = X_nodes["ridge"].iloc[test]
reconciled = pd.Series(ols.predict(X_nodes.iloc[test]), index=base.index)
incoherence(base), incoherence(reconciled)
# (0.509332, 0.0)
unstack_nodes(reconciled).round(2)
# node            DE      FR     IT   Total
# date
# 2023-10-01  158.62  109.48  87.76  355.86
# 2023-11-01  159.54  108.45  87.68  355.67
# 2023-12-01  162.77  110.89  91.84  365.50
```

### 4.3 Panel : copies de la hiérarchie, ou niveaux d'index

Les niveaux d'index qui ne portent pas la hiérarchie identifient des **copies** indépendantes,
réconciliées chacune avec ses propres statistiques. L'exemple en compte deux, une par gamme de produits :

```python
products = pd.concat({
    "neuf": sales,
    "occasion": stack_nodes(monthly_sales(seed=1, scale=0.4)).sort_index(),
}, names=["product"]).rename("ventes")
X_products = base_forecasts(products)
y_products = products.loc[X_products.index]
train, test = list(cv_nodes.split(X_products))[-1]

copies = HierarchicalForecastAdapter(tree, MinTrace(method="ols"), forecast_columns=["ridge"])
copies = copies.fit(X_products.iloc[train], y_products.iloc[train])
copies.copies_
# (('neuf',), ('occasion',))
copies.reconcile(X_products.iloc[test]).groupby(level=["product", "node"]).head(1).round(2)
#                            ridge/MinTrace_method-ols
# product  node  date
# neuf     DE    2023-10-01                     158.66
#          FR    2023-10-01                     109.54
#          IT    2023-10-01                      87.81
#          Total 2023-10-01                     356.00
# occasion DE    2023-10-01                      63.44
#          FR    2023-10-01                      43.54
#          IT    2023-10-01                      37.39
#          Total 2023-10-01                     144.36
```

La seconde forme de hiérarchie est une liste de listes de niveaux d'index, comme la `spec` de
hierarchicalforecast. Une ligne d'agrégat porte `aggregate_label` (`"Total"` par défaut) sur les niveaux qu'elle
agrège. Aucune liste ne peut être vide. Un total général passe donc par un niveau commun à toutes les lignes,
ici `zone`. La même hiérarchie peut être écrite sous cette forme :

```python
X_levels = pd.concat({"Europe": X_nodes}, names=["zone"]).rename_axis(index={"node": "country"})
y_levels = pd.Series(y_nodes.to_numpy(), index=X_levels.index, name="ventes")
train, test = list(cv_nodes.split(X_levels))[-1]

by_levels = HierarchicalForecastAdapter(
    [["zone"], ["zone", "country"]], MinTrace(method="ols"), forecast_columns=["ridge"]
)
by_levels = by_levels.fit(X_levels.iloc[train], y_levels.iloc[train])
by_levels.hierarchy_levels_
# ('zone', 'zone/country')
np.allclose(by_levels.predict(X_levels.iloc[test]), reconciled)
# True
```

### 4.4 `cross_val_score`

Le score par défaut (`R²`) est dominé par les écarts de niveau entre nœuds. Il est ainsi préférable d'utiliser une erreur
absolue. La première ligne est la référence, c'est-à-dire les prévisions de base non réconciliées. La dernière
sortie porte sur le panel des deux gammes.

```python
base_errors = [
    np.abs(X_nodes["ridge"].iloc[rows] - y_nodes.iloc[rows]).mean() for _, rows in cv_nodes.split(X_nodes)
]
print(f"{'base':<22}", np.round(base_errors, 3))
# base                   [1.402 1.253 1.353]
for reconciler in (BottomUp(), MinTrace(method="ols"), MinTrace(method="mint_shrink")):
    adapter = HierarchicalForecastAdapter(tree, reconciler, forecast_columns=["ridge"])
    scores = cross_val_score(adapter, X_nodes, y_nodes, cv=cv_nodes, scoring="neg_mean_absolute_error")
    name = f"{type(reconciler).__name__} {getattr(reconciler, 'method', '')}"
    print(f"{name:<22}", (-scores).round(3))
# BottomUp               [1.301 1.123 1.313]
# MinTrace ols           [1.426 1.256 1.396]
# MinTrace mint_shrink   [1.351 1.197 1.357]
scores = cross_val_score(copies, X_products, y_products, cv=cv_nodes, scoring="neg_mean_absolute_error")
(-scores).round(3)
# array([1.553, 1.282, 1.377])
```

La réconciliation garantit la cohérence, pas une erreur plus faible. Sur ces données, seule la somme
ascendante fait mieux que la base à chaque pli.

### 4.5 Plusieurs modèles de base

Plusieurs colonnes de prévisions peuvent être combinées avant la réconciliation. Il est possible de passer
`model_combination="mean"`, ou un modèle par niveau de la hiérarchie, désigné par les noms de
`hierarchy_levels_`.

```python
by_depth = {"depth_0": "ridge", "depth_1": "saisonnier"}
combined = HierarchicalForecastAdapter(tree, BottomUp(), model_combination=by_depth)
train, test = list(cv_nodes.split(X_nodes))[-1]
combined = combined.fit(X_nodes.iloc[train], y_nodes.iloc[train])
combined.hierarchy_levels_
# ('depth_0', 'depth_1')
combined.reconcile(X_nodes.iloc[test]).columns.tolist()
# ['ridge/BottomUp', 'saisonnier/BottomUp', 'combined/BottomUp']
```

La combinaison peut aussi s'apprendre avec un régresseur scikit-learn, ajusté sur les colonnes de
prévisions de base des lignes d'entraînement, index intact. `OnlineAggregator` en `passthrough` apprend
ainsi, avec `pooling="per_entity"`, des poids **par nœud**. `combiner_` en est le clone ajusté :

```python
from tsforecast.ensemble import OnlineAggregator

online = OnlineAggregator("passthrough", pooling="per_entity")
per_node = HierarchicalForecastAdapter(tree, MinTrace(method="mint_shrink"), model_combination=online)
per_node = per_node.fit(X_nodes.iloc[train], y_nodes.iloc[train])
per_node.combiner_.entity_weights_.round(3)
#        ridge  saisonnier
# node
# DE     0.840       0.160
# FR     0.936       0.064
# IT     0.978       0.022
# Total  0.967       0.033
```

`mint_shrink` lit les erreurs des lignes d'entraînement, donc leur prévision combinée doit être hors
échantillon du combinateur. L'agrégateur la donne avec les poids d'avant chaque date
(`weights_history_`). Tout autre régresseur est refusé dans ce cas.

```python
try:
    HierarchicalForecastAdapter(tree, MinTrace(method="mint_shrink"), model_combination=Ridge()).fit(
        X_nodes.iloc[train], y_nodes.iloc[train]
    )
except ValueError as error:
    print(str(error).split(" (")[0])
# MinTrace learns from in-sample errors, so the combined forecasts of these rows must be out of sample of the model_combination regressor
```

### 4.6 `GridSearchCV`

La recherche porte sur le réconciliateur, remplacé en entier, et sur la combinaison des modèles. Les
réconciliateurs n'exposent pas leurs paramètres, et `reconciler__method` n'existe donc pas.

```python
grid = {
    "reconciler": [BottomUp(), MinTrace(method="ols"), MinTrace(method="mint_shrink")],
    "model_combination": ["mean", by_depth],
}
search = GridSearchCV(
    HierarchicalForecastAdapter(tree), grid, cv=cv_nodes, scoring="neg_mean_absolute_error"
).fit(X_nodes, y_nodes)
best = search.best_params_
type(best["reconciler"]).__name__, getattr(best["reconciler"], "method", None), best["model_combination"]
# ('MinTrace', 'ols', {'depth_0': 'ridge', 'depth_1': 'saisonnier'})
```

Les paramètres d'un régresseur combinateur se règlent par `model_combination__<paramètre>` :

```python
search = GridSearchCV(
    per_node, {"model_combination__aggregation": ["BOA", "MLpol"]}, cv=cv_nodes, scoring="neg_mean_absolute_error"
).fit(X_nodes, y_nodes)
search.best_params_, (-search.cv_results_["mean_test_score"]).round(3)
# ({'model_combination__aggregation': 'BOA'}, array([1.502, 1.657]))
```

### 4.7 Comparer des réconciliateurs : `reconcile` et `diagnose`

`reconcile` applique un ou plusieurs réconciliateurs à chaque modèle de base, avec des intervalles à la
demande. La sortie est indexée comme `X`. `diagnose` mesure la cohérence niveau par niveau. Les
méthodes `'bootstrap'`, `'permbu'` et `'conformal'` lisent les lignes d'entraînement.

```python
detail = ols.reconcile(
    X_nodes.iloc[test], [MinTrace(method="mint_shrink")], level=[80], intervals_method="bootstrap", seed=0
)
detail.columns.tolist()
# ['ridge/MinTrace_method-mint_shrink', 'ridge/MinTrace_method-mint_shrink-lo-80', 'ridge/MinTrace_method-mint_shrink-hi-80']
detail.set_axis(["moyenne", "bas", "haut"], axis=1).head(3).round(2)
#                  moyenne     bas    haut
# node date
# DE   2023-10-01   158.68  155.58  159.54
#      2023-11-01   159.60  156.80  161.23
#      2023-12-01   162.82  160.02  163.88
report = ols.diagnose(X_nodes.iloc[test])
report[report["metric"].str.startswith("coherence_residual_mae")].round(3)
#       level                         metric  ridge/MinTrace_method-ols
# 0   depth_0  coherence_residual_mae_before                      0.503
# 2   depth_0   coherence_residual_mae_after                      0.000
# 12  depth_1  coherence_residual_mae_before                      0.000
# 14  depth_1   coherence_residual_mae_after                      0.000
# 24  Overall  coherence_residual_mae_before                      0.126
# 26  Overall   coherence_residual_mae_after                      0.000
```

### 4.8 Agrégat à plusieurs décompositions

Un agrégat peut se construire de plusieurs manières. Le PIB est par exemple la somme des revenus (salaires,
profits, impôts) et celle des emplois (consommation, investissement, solde extérieur). Les feuilles des
deux décompositions sont des séries distinctes. Ce n'est donc pas une structure groupée, dont les
feuilles se croisent (région × produit), mais une contrainte entre feuilles. On a ici salaires + profits +
impôts = consommation + investissement + solde. Dans l'arbre, le parent reçoit une liste de listes
d'enfants, une par décomposition, et un enfant peut lui-même se décomposer.

Les données publiées s'égalisent rarement exactement, et un **écart statistique** sépare les deux
approches. On l'ajoute comme feuille d'une décomposition (`ecart`, ici côté revenus). Son historique est
l'écart observé, et sa prévision de base se produit comme celle des autres séries. Les données
d'entraînement redeviennent ainsi cohérentes. Sans cette feuille, les prévisions réconciliées s'égalisent
quand même, et l'écart des données se reporte sur les autres séries.

```python
def national_accounts(seed):
    """PIB mensuel par la demande et par les revenus, une colonne par série."""
    rng = np.random.default_rng(seed)
    steps = np.arange(len(months))
    season = np.sin(2 * np.pi * steps / 12)
    wide = pd.DataFrame({
        "consommation": 300 + 0.5 * steps + 6 * season + rng.normal(0, 2, len(months)),
        "investissement": 120 + 0.2 * steps + 3 * season + rng.normal(0, 2, len(months)),
        "solde": 20 + rng.normal(0, 2, len(months)),
    }, index=months)
    wide["PIB"] = wide.sum(axis=1)                                # PIB par la demande
    wide["salaires"] = 0.55 * wide["PIB"] + rng.normal(0, 2, len(months))
    wide["profits"] = 0.30 * wide["PIB"] + rng.normal(0, 2, len(months))
    wide["ecart"] = rng.normal(0, 1, len(months))                 # écart statistique publié
    wide["impots"] = wide["PIB"] - wide["salaires"] - wide["profits"] - wide["ecart"]
    return wide


accounts = stack_nodes(national_accounts(seed=3)).rename("valeur").sort_index()
X_accounts = base_forecasts(accounts)
y_accounts = accounts.loc[X_accounts.index]
train, test = list(cv_nodes.split(X_accounts))[-1]

two_sides = {"PIB": [["salaires", "profits", "impots", "ecart"], ["consommation", "investissement", "solde"]]}
gdp = HierarchicalForecastAdapter(two_sides, MinTrace(method="mint_shrink"), forecast_columns=["ridge"])
gdp = gdp.fit(X_accounts.iloc[train], y_accounts.iloc[train])
gdp.summing_matrix().astype(int)
# node            salaires  profits  impots  ecart  consommation  investissement
# node
# PIB                    1        1       1      1             0               0
# solde                  1        1       1      1            -1              -1
# salaires               1        0       0      0             0               0
# profits                0        1       0      0             0               0
# impots                 0        0       1      0             0               0
# ecart                  0        0       0      1             0               0
# consommation           0        0       0      0             1               0
# investissement         0        0       0      0             0               1
```

La matrice de sommation a une colonne par **série libre**. Chaque décomposition supplémentaire rend
dépendante une de ses feuilles. C'est ici le solde extérieur, dernier enfant de la seconde décomposition. Il
vaut salaires + profits + impôts + écart − consommation − investissement, d'où les −1. Les
prévisions réconciliées vérifient les deux décompositions :

```python
forecasts = unstack_nodes(pd.Series(gdp.predict(X_accounts.iloc[test]), index=X_accounts.iloc[test].index))
income = forecasts[["salaires", "profits", "impots", "ecart"]].sum(axis=1)
demand = forecasts[["consommation", "investissement", "solde"]].sum(axis=1)
np.allclose(forecasts["PIB"], income), np.allclose(forecasts["PIB"], demand)
# (True, True)
```

Le choix des séries libres n'est qu'une écriture. `MinTrace` projette les prévisions de base sur les
prévisions cohérentes avec toutes les décompositions, quelles que soient les séries libres. Lister les
décompositions dans l'autre ordre change la matrice, pas les prévisions :

```python
reordered = {"PIB": two_sides["PIB"][::-1]}
other = HierarchicalForecastAdapter(reordered, MinTrace(method="mint_shrink"), forecast_columns=["ridge"])
other = other.fit(X_accounts.iloc[train], y_accounts.iloc[train])
(
    other.summing_matrix().columns.tolist(),
    np.allclose(other.predict(X_accounts.iloc[test]), gdp.predict(X_accounts.iloc[test])),
)
# (['consommation', 'investissement', 'solde', 'salaires', 'profits', 'impots'], True)
```

`diagnose` ajoute, pour chaque décomposition, l'écart `parent − Σ enfants` avant et après la
réconciliation. Les lignes par niveau comparent chaque nœud aux séries libres qui le composent. Pour le
solde, c'est l'écart entre la demande et les revenus.

```python
report = gdp.diagnose(X_accounts.iloc[test])
mae = report[report["metric"].str.startswith("coherence_residual_mae")]
mae.set_index(["level", "metric"])["ridge/MinTrace_method-mint_shrink"].round(3)
# level                                        metric
# depth_0                                      coherence_residual_mae_before    0.171
#                                              coherence_residual_mae_after     0.000
# depth_1                                      coherence_residual_mae_before    0.008
#                                              coherence_residual_mae_after     0.000
# PIB = salaires + profits + impots + ecart    coherence_residual_mae_before    0.171
#                                              coherence_residual_mae_after     0.000
# PIB = consommation + investissement + solde  coherence_residual_mae_before    0.114
#                                              coherence_residual_mae_after     0.000
# Overall                                      coherence_residual_mae_before    0.029
#                                              coherence_residual_mae_after     0.000
# Name: ridge/MinTrace_method-mint_shrink, dtype: float64
```

Seuls les réconciliateurs indépendants du choix des séries libres sont acceptés. Ce sont `MinTrace` avec
`'ols'`, `'wls_var'`, `'mint_shrink'` ou `'mint_cov'`, et `ERM(method='closed')`. Les autres, dont la
somme ascendante par défaut, sont refusés avec leur raison :

```python
try:
    HierarchicalForecastAdapter(two_sides, BottomUp(), forecast_columns=["ridge"]).fit(
        X_accounts.iloc[train], y_accounts.iloc[train]
    )
except ValueError as error:
    print(str(error).split(":")[0])
# A node of the hierarchy has several decompositions and BottomUp (the default reconciler) sums the free leaves, which are one choice among others
```

### 4.9 Hiérarchies temporelle et cross-temporelle

`temporal_hierarchy` donne le nombre de pas de la grille fine couverts par chaque niveau temporel.
L'index porte ce niveau juste avant la date, et chaque agrégat est daté du **premier** pas qu'il couvre
sur une grille de début de période (`MS`), du dernier sur une grille de fin de période (`ME`). Les
prévisions de base sont ici simulées pour l'exemple.

```python
temporal = {"year": 12, "quarter": 3, "month": 1}


def temporal_rows(monthly):
    """Une série mensuelle à chaque niveau temporel, les agrégats datés de leur premier mois."""
    return pd.concat({
        "year": monthly.resample("YS").sum(),
        "quarter": monthly.resample("QS").sum(),
        "month": monthly,
    }, names=["level", "date"])


y_cross = pd.concat(
    {node: temporal_rows(wide.loc["2021":, node]) for node in wide}, names=["node"]
).rename("ventes")
noise = np.random.default_rng(2).normal(0, 3, len(y_cross))
X_cross = (y_cross + noise).to_frame("modele")             # (node, level, date)
X_time, y_time = X_cross.loc["Total"], y_cross.loc["Total"]  # (level, date)
```

**Série temporelle.** Sans `hierarchy`, la réconciliation est temporelle. Une période du niveau le plus
agrégé doit être complète à la prévision. `PeriodOutOfSampleSplit` de `tsforecast.crossvals` teste des
périodes entières et n'entraîne que sur les lignes dont la période couverte s'achève avant le `gap`. Un
splitter générique, même avec `test_size="YE"`, ne convient pas à ce format long. Il lit chaque niveau
temporel comme une entité de grille différente (`ValueError`) et ne connaît pas la période que couvre
chaque ligne.

```python
from tsforecast.crossvals import PeriodOutOfSampleSplit

train, test = next(PeriodOutOfSampleSplit(temporal, n_splits=1).split(X_time))
in_time = HierarchicalForecastAdapter(None, MinTrace(method="ols"), temporal_hierarchy=temporal)
in_time = in_time.fit(X_time.iloc[train], y_time.iloc[train])
in_time.temporal_freq_, in_time.summing_matrix().shape
# ('MS', (17, 12))
time_forecasts = pd.Series(in_time.predict(X_time.iloc[test]), index=X_time.iloc[test].index)
time_forecasts.groupby(level="level", sort=False).sum().round(2)
# level
# year       4441.76
# quarter    4441.76
# month      4441.76
# dtype: float64
```

L'année prévue égale la somme de ses trimestres et de ses mois.

**Panel.** Sans `hierarchy`, tout autre niveau d'index identifie une série réconciliée à part. Les quatre
nœuds forment ici quatre copies.

```python
folds = PeriodOutOfSampleSplit(temporal, n_splits=2, gap=2)
scores = cross_val_score(in_time, X_cross, y_cross, cv=folds, scoring="neg_mean_absolute_error")
(-scores).round(3)
# array([1.708, 1.868])
search = GridSearchCV(
    in_time, {"reconciler": [BottomUp(), MinTrace(method="ols"), MinTrace(method="wls_struct")]},
    cv=folds, scoring="neg_mean_absolute_error",
).fit(X_cross, y_cross)
(-search.cv_results_["mean_test_score"]).round(3)
# array([2.828, 1.788, 1.997])
```

**Cross-temporel.** Avec les deux hiérarchies, les prévisions deviennent cohérentes à la fois entre les
nœuds et entre les niveaux temporels :

```python
cross = HierarchicalForecastAdapter(tree, MinTrace(method="ols"), temporal_hierarchy=temporal)
train, test = next(PeriodOutOfSampleSplit(temporal, n_splits=1).split(X_cross))
cross = cross.fit(X_cross.iloc[train], y_cross.iloc[train])
cross.hierarchy_levels_
# ('depth_0//year', 'depth_0//quarter', 'depth_0//month', 'depth_1//year', 'depth_1//quarter', 'depth_1//month')
cross.summing_matrix().shape
# (68, 36)
both = pd.Series(cross.predict(X_cross.iloc[test]), index=X_cross.iloc[test].index)
annual = both.xs("year", level="level").droplevel("date")
months_sum = both.xs("month", level="level").groupby(level="node").sum()
np.allclose(annual, months_sum.loc[annual.index])
# True
np.allclose(annual["Total"], annual[["FR", "DE", "IT"]].sum())
# True
```

**Lignes indexées par origine.** Les périodes agrègent les dates de l'index. Une ligne datée de son
origine `t` porte la cible `y(t + h)`. Pour réconcilier les années civiles **des cibles**, les périodes
d'origines commencent donc `h` pas plus tôt, sans paramètre d'horizon. On prend
`temporal_origin` = début d'une période cible − `h` pas de la grille fine. Avec `h = 2` mois (section 1),
les origines de novembre à octobre couvrent les cibles de janvier à décembre. `PeriodOutOfSampleSplit`
reçoit le même `temporal_origin`.

```python
origin = pd.Timestamp("2021-01-01") - pd.DateOffset(months=h)      # début d'une année cible − h mois
by_origin = X_time.index.set_levels(X_time.index.levels[-1] - pd.DateOffset(months=h), level="date")
X_origin, y_origin = X_time.set_axis(by_origin), y_time.set_axis(by_origin)   # lignes datées de l'origine
shifted = HierarchicalForecastAdapter(
    None, MinTrace(method="ols"), temporal_hierarchy=temporal, temporal_origin=origin
)
train, test = next(PeriodOutOfSampleSplit(temporal, n_splits=1, temporal_origin=origin).split(X_origin))
shifted = shifted.fit(X_origin.iloc[train], y_origin.iloc[train])
f"{origin:%Y-%m-%d}", np.allclose(shifted.predict(X_origin.iloc[test]), time_forecasts)
# ('2020-11-01', True)
```

Les prévisions réconciliées égalent celles des lignes indexées par date cible (`X_time`, calendrier par
défaut). Indexer par date cible en amont est donc équivalent **pour la seule réconciliation**, car le `gap`
en lignes du splitter reste le même. Les adapters de prévision, eux, attendent l'index par origine.

**Entraînement en périodes incomplètes.** Seul le test doit couvrir des périodes complètes. La
réconciliation temporelle ne lit aucune ligne d'entraînement (les réconciliateurs et les intervalles qui
en lisent sont refusés), et `fit` accepte une première ou une dernière année incomplète.

### 4.10 Arguments

<!-- doc-args: tsforecast.adapters.HierarchicalForecastAdapter -->
**Hiérarchie et réconciliation**

| Argument | Type | Description |
|----------|------|-------------|
| `hierarchy` | liste de listes de niveaux, ou `dict` | `[[niveau], [niveau, sous-niveau]]` sur les niveaux d'index, ou `{parent: [enfants]}` sur les étiquettes d'un niveau (`{parent: [[enfants], [enfants]]}` pour un agrégat à plusieurs décompositions). `None` (défaut) : admis avec `temporal_hierarchy` seulement. |
| `reconciler` | réconciliateur hierarchicalforecast | Réconciliateur de `predict` (`BottomUp()`, `MinTrace(...)`...), copié au `fit`. `None` (défaut) : `BottomUp()`. |
| `node_level` | nom ou position | Forme `dict` : niveau d'index portant les nœuds. `None` (défaut) : le niveau qui précède la date (ou le niveau temporel). |
| `aggregate_label` | étiquette | Forme liste : étiquette des niveaux qu'une ligne d'agrégat agrège (défaut `"Total"`). |

**Prévisions de base**

| Argument | Type | Description |
|----------|------|-------------|
| `model_combination` | `None`, `'mean'`, `dict` ou régresseur | Passage de plusieurs colonnes à une prévision : aucune combinaison (défaut, une seule colonne), moyenne, `{niveau: colonne}` couvrant tous les niveaux, ou régresseur scikit-learn appris sur les colonnes de prévisions de base et commun à tous les nœuds (cloné au `fit`, réglé par `model_combination__<paramètre>`). Un réconciliateur ou des intervalles qui lisent l'entraînement n'acceptent comme régresseur qu'`OnlineAggregator("passthrough")`. |
| `forecast_columns` | `list` ou `None` | Colonnes de prévisions de base. `None` (défaut) : toutes, sauf les colonnes d'intervalle `<colonne>-lo-<niveau>` et `-hi-<niveau>`. Les autres colonnes sont ignorées. |

**Hiérarchie temporelle**

| Argument | Type | Description |
|----------|------|-------------|
| `temporal_hierarchy` | `dict` ou `None` | `{niveau: nombre de pas fins}` : un niveau à 1 pas, chaque nombre divisant le plus grand. `None` (défaut) : réconciliation cross-section. |
| `temporal_level` | nom ou position | Niveau d'index portant le niveau temporel de chaque ligne. `None` (défaut) : celui qui précède la date. |
| `temporal_origin` | date ou `None` | Début d'une période du niveau le plus agrégé (exercice décalé, semaines, lignes indexées par origine). `None` (défaut) : calage sur l'époque Unix, soit les années civiles pour une grille mensuelle. |
<!-- /doc-args -->

Après `fit`, les attributs sont `reconciler_`, `hierarchy_levels_`, `copies_`, `forecast_columns_`,
`temporal_freq_`, `n_features_in_` et `feature_names_in_`. Une combinaison par régresseur ajoute
`combiner_`, le régresseur ajusté.

Arguments de la méthode `reconcile` :

<!-- doc-args: tsforecast.adapters.HierarchicalForecastAdapter.reconcile -->
| Argument | Type | Description |
|----------|------|-------------|
| `X` | `DataFrame` | Prévisions de base des lignes à réconcilier, comme pour `predict`. |
| `reconcilers` | réconciliateur, liste ou `None` | Réconciliateurs à appliquer. `None` (défaut) : `reconciler_`. |
| `level` | liste de niveaux ou `None` | Niveaux de confiance des intervalles (`[80, 95]`). `None` (défaut) : prévisions ponctuelles. |
| `intervals_method` | `str` | `'normality'` (défaut, lit les colonnes d'intervalle de `X`), `'bootstrap'`, `'permbu'` ou `'conformal'` (lisent l'entraînement ; refusées en temporel). `'permbu'` est refusée pour un agrégat à plusieurs décompositions. |
| `num_samples` | `int` | Nombre de trajectoires cohérentes tirées par ligne, avec `level` (défaut -1 : aucune). |
| `seed` | `int` | Graine des intervalles et des tirages (défaut 0). |
<!-- /doc-args -->

Arguments de `PeriodOutOfSampleSplit` (`tsforecast.crossvals`), splitter utilisable en `cv` dont
`split(X)` découpe des données indexées comme l'entrée de l'adapter, `(..., niveau temporel, date)` :

<!-- doc-args: tsforecast.crossvals.PeriodOutOfSampleSplit -->
| Argument | Type | Description |
|----------|------|-------------|
| `temporal_hierarchy` | `dict` | Hiérarchie temporelle de l'adapter. |
| `n_splits` | `int` | Nombre de plis sans `test_indices` (défaut 2, 1 admis) : blocs adjacents finissant à la dernière période complète. |
| `test_indices` | dates ou `None` | Dates ouvrant chacune un pli sur la période qui la contient, pour toutes les séries. `None` (défaut) : plis par défaut. |
| `max_train_size` | `int` ou `None` | Nombre maximal de pas fins couverts par l'entraînement (fenêtre glissante avant le `gap`) ; un agrégat qui en déborde n'entre pas. `None` (défaut) : fenêtre extensible. |
| `test_periods` | `int` | Nombre de périodes testées par pli (défaut 1). |
| `gap` | `int` | Nombre de pas fins laissés entre l'entraînement et le test (défaut 0). Un agrégat qui chevauche cet écart n'entre pas dans l'entraînement. |
| `temporal_level` | nom ou position | Comme pour l'adapter (défaut `None`). |
| `temporal_origin` | date ou `None` | Comme pour l'adapter (défaut `None`). |
<!-- /doc-args -->

Arguments de `stack_nodes` (format large vers format long) :

<!-- doc-args: tsforecast.adapters.stack_nodes -->
| Argument | Type | Description |
|----------|------|-------------|
| `data` | `DataFrame` | Une colonne par nœud, ou des colonnes `(variable, nœud)`, indexé par les dates ou par `(entités..., date)`. |
| `node_level` | nom | Nom du niveau d'index créé, placé avant la date (défaut `'node'`). |
<!-- /doc-args -->

Arguments de `unstack_nodes` (conversion inverse) :

<!-- doc-args: tsforecast.adapters.unstack_nodes -->
| Argument | Type | Description |
|----------|------|-------------|
| `data` | `Series` ou `DataFrame` | Données au format long. |
| `node_level` | nom ou position | Niveau d'index des nœuds, passé en colonnes (défaut `'node'`). |
<!-- /doc-args -->

Référence complète : [API `HierarchicalForecastAdapter`](../api/adapters/HierarchicalForecastAdapter.md),
[API `stack_nodes`](../api/adapters/stack_nodes.md),
[API `unstack_nodes`](../api/adapters/unstack_nodes.md),
[API `PeriodOutOfSampleSplit`](../api/crossvals/PeriodOutOfSampleSplit.md).

## 5. Modèles de fondation : `FoundationModelAdapter`

```bash
uv pip install -e ".[adapters-chronos]"
```

!!! note "Téléchargement des poids"
    Les exemples de cette section téléchargent des modèles depuis Hugging Face au premier lancement
    (environ 35 Mo pour `amazon/chronos-bolt-tiny`, 110 Mo pour `autogluon/chronos-2-small`), puis les
    exécutent sur CPU. Les valeurs en commentaire peuvent différer légèrement d'une machine ou d'une
    version des poids à l'autre.

### 5.1 Série temporelle

Un modèle de fondation n'apprend rien. `fit` charge le modèle et mémorise l'historique de la cible, que
`predict` prolonge jusqu'à la date de chaque ligne. Chronos-Bolt ne lit aucune covariable.

```python
from tsforecast.adapters import FoundationModelAdapter

bolt = FoundationModelAdapter("amazon/chronos-bolt-tiny").fit(X_train, y_train)
bolt.backend_name_, bolt.covariates_, bolt.context_[0].shape
# ('chronos', None, (1, 64))
bolt.predict(X_test).round(1)
# array([110.7, 110.5, 110.2])
```

`predict` rend la médiane (`quantile=0.5`). `predict_quantiles` rend plusieurs niveaux, dans la
plage apprise par le modèle (de 0,1 à 0,9 pour Chronos-Bolt).

```python
bolt.predict_quantiles(X_test, quantile_levels=[0.1, 0.5, 0.9]).round(1)
# quantile      0.1    0.5    0.9
# date
# 2024-08-01  107.2  110.7  115.1
# 2024-09-01  106.6  110.5  115.6
# 2024-10-01  105.9  110.2  115.9
```

### 5.2 Panel

Chaque pays a son propre contexte. Les séries qui demandent le même nombre de pas partent dans un
même appel du modèle, par lots d'au plus `batch_size`.

```python
panel_bolt = FoundationModelAdapter("amazon/chronos-bolt-tiny", batch_size=8).fit(Xp_train, yp_train)
panel_forecasts = pd.Series(panel_bolt.predict(Xp_test), index=Xp_test.index)
panel_forecasts.groupby(level="country", sort=False).head(1).round(1)
# country  date
# FR       2024-08-01    110.7
# DE       2024-08-01    110.7
# IT       2024-08-01    104.7
# dtype: float64
```

### 5.3 `cross_val_score`

Le modèle est chargé une fois par processus et partagé par les plis.

```python
series = cross_val_score(bolt, X, y, cv=cv, scoring="neg_mean_absolute_error")
panels = cross_val_score(bolt, X_panel, y_panel, cv=cv_panel, scoring="neg_mean_absolute_error")
(-series).round(2), (-panels).round(2)
# (array([2.66, 3.9 , 1.24]), array([2.19, 2.6 , 0.69]))
```

### 5.4 `GridSearchCV`

Comme rien n'est appris, la recherche ne règle que l'inférence, par exemple la longueur du contexte.

```python
search = GridSearchCV(
    FoundationModelAdapter("amazon/chronos-bolt-tiny"), {"context_length": [12, 24, None]},
    cv=cv, scoring="neg_mean_absolute_error",
).fit(X, y)
search.best_params_, (-search.cv_results_["mean_test_score"]).round(3)
# ({'context_length': 24}, array([2.776, 2.39 , 2.602]))
```

### 5.5 Covariables

Chronos-2 lit les colonnes de `X`. Sous `covariates="auto"`, elles sont **connues**. Le modèle lit donc
`X` sur le contexte et jusqu'à la date prévue. Avec le `gap` du splitter, les lignes du `gap` ne sont
ni dans l'entraînement ni dans le test, et leurs covariables manquent au modèle. Avec
`covariates=None`, les covariables sont ignorées.

```python
with_covariates = FoundationModelAdapter("autogluon/chronos-2-small").fit(X_train, y_train)
with_covariates.covariates_
# 'known'
for covariates in ("auto", None):
    adapter = FoundationModelAdapter("autogluon/chronos-2-small", covariates=covariates)
    scores = cross_val_score(adapter, X, y, cv=cv, scoring="neg_mean_absolute_error")
    print(f"{covariates!s:<4}", (-scores).round(2))
# UserWarning: The known covariates have no value on 2 date(s) between the last observed target of an entity and a row to predict ('2023-12-01 00:00:00', '2024-01-01 00:00:00'): the model reads them as unknown. If they are known at the forecast origin (rows of a splitter gap), keep these rows in training with their target hidden (MaskUnpublishedTarget, first step of an XYPipeline) and validate with a splitter without gap
# (de même aux deux autres plis : mars et avril, puis juin et juillet 2024)
# auto [0.96 1.75 2.28]
# None [1.12 2.11 2.21]
```

Ici, la covariable réduit l'erreur sur deux plis et pas sur le troisième. Sous `"auto"`, chaque pli
avertit que les deux dates de son `gap` n'ont aucune covariable. Le modèle les lit comme inconnues,
alors qu'elles sont connues à la date de la prévision. Un modèle qui refuse les valeurs manquantes
lèverait une `ValueError` au même endroit.

Avec le masque et le splitter sans `gap`, le modèle lit aussi les covariables du `gap`. Au dernier
pli, ce sont celles de juin et juillet. Le contexte des cibles s'arrête toujours en mai, et aucun
avertissement n'est émis.

```python
masked_chronos = XYPipeline([
    ("masque", MaskUnpublishedTarget(gap=h + d - 1)),
    ("modele", FoundationModelAdapter("autogluon/chronos-2-small")),
])
scores = cross_val_score(masked_chronos, X, y, cv=cv_no_gap, scoring="neg_mean_absolute_error")
(-scores).round(2)
# array([0.94, 1.72, 1.97])
```

Les tests sont ceux de `cv` et l'erreur baisse sur les trois plis.

### 5.6 Brancher son propre modèle

`CallableBackend` ajoute une fonction qui reçoit une requête (contextes de longueurs libres, nombre
de pas, niveaux de quantiles) et rend un tableau `(séries, cibles, pas, niveaux)`. Comme il n'a pas de poids
à télécharger, il sert aussi à vérifier une chaîne de traitement. L'exemple programme la dérive et retrouve
les prévisions de sktime :

```python
from tsforecast.adapters import CallableBackend, clear_model_cache, register_backend


def drift_forecast(request):
    """Dernière valeur plus la variation moyenne du contexte, identique à tous les niveaux."""
    steps = np.arange(1, request.prediction_length + 1)
    paths = []
    for context in request.context:                      # (cibles, pas)
        slope = (context[:, -1] - context[:, 0]) / max(context.shape[1] - 1, 1)
        path = context[:, -1:] + slope[:, None] * steps  # (cibles, horizon)
        paths.append(np.repeat(path[:, :, None], len(request.quantile_levels), axis=2))
    return np.stack(paths)


custom = FoundationModelAdapter(backend=CallableBackend(drift_forecast), covariates=None)
np.allclose(custom.fit(X_train, y_train).predict(X_test), drift.predict(X_test))
# True
```

`register_backend` associe une fonction de chargement à des préfixes d'identifiants. Le modèle se
choisit alors par `model_id`, comme les modèles fournis. `clear_model_cache` libère les modèles chargés
et rend leur nombre.

```python
def load_drift(model_id, *, device):
    return CallableBackend(drift_forecast, past_covariates=False, known_covariates=False)


register_backend("derive", load_drift, prefixes=("local/derive",))
FoundationModelAdapter("local/derive-v1").fit(X_train, y_train).backend_name_
# 'derive'
clear_model_cache()
# 3
```

### 5.7 Timestral et t0

Les autres familles fournies s'utilisent de la même façon, en changeant l'extra et `model_id` :

| Famille | Extra | Exemple de `model_id` | Covariables | Licence des poids |
|---------|-------|-----------------------|-------------|-------------------|
| Timestral | aucun : installation à part, depuis Git ([dépendances optionnelles](../concepts/adapters.md#dependances-optionnelles)) | `mistralai/Timestral-5M` | selon le modèle | « Modified MIT » : aucun droit si l'entreprise de l'utilisateur dépasse 20 M$ de chiffre d'affaires mensuel |
| t0 | `adapters-t0` | `theforecastingcompany/t0-gamma` (environ 1 Go) | passées et connues | Apache-2.0 |

### 5.8 Arguments

<!-- doc-args: tsforecast.adapters.FoundationModelAdapter -->
**Modèle**

| Argument | Type | Description |
|----------|------|-------------|
| `model_id` | `str` ou `None` | Identifiant Hugging Face, ou chemin local avec `backend=<nom>`. `None` avec un objet backend. |
| `backend` | `None`, `str` ou objet | `None` (défaut) : déduit du préfixe de `model_id` ; nom d'un backend enregistré ; ou objet (`capabilities` et `predict`), utilisé tel quel. |
| `device` | `str` | Périphérique d'un backend enregistré (défaut `'cpu'`). |
| `backend_kwargs` | `dict` ou `None` | Options de chargement (`revision`, `dtype`, `max_context`...), de valeurs hachables. |

**Prévision**

| Argument | Type | Description |
|----------|------|-------------|
| `context_length` | `int` ou `None` | Nombre de pas les plus récents passés au modèle. `None` (défaut) : tout l'historique, dans la limite du modèle. |
| `quantile` | `float` | Niveau rendu par `predict`, dans `]0, 1[` (défaut 0,5). |
| `covariates` | `'auto'`, `'known'`, `'past'` ou `None` | Usage des colonnes de `X` : connues, passées, ignorées, ou `'auto'` (défaut) : connues si le modèle les accepte, sinon passées, sinon ignorées. Un usage demandé et non pris en charge est refusé. |
| `batch_size` | `int` ou `None` | Nombre maximal de séries par appel du modèle (défaut : aucun). |
| `predict_kwargs` | `dict` ou `None` | Options passées au backend à chaque appel. |
<!-- /doc-args -->

Après `fit`, les attributs sont `backend_name_`, `capabilities_`, `covariates_`, `context_length_`,
`context_`, `context_covariates_`, `layout_`, `target_names_`, `n_features_in_` et `feature_names_in_`.

Arguments de `CallableBackend`, dont les capacités déclarées guident les requêtes de l'adapter :

<!-- doc-args: tsforecast.adapters.CallableBackend -->
| Argument | Type | Description |
|----------|------|-------------|
| `function` | `Callable` ou `None` | Fonction `requête -> tableau (séries, cibles, pas, niveaux)`, sans état entre deux appels. |
| `past_covariates` | `bool` | Lit des covariables connues sur le contexte seul (défaut `True`). |
| `known_covariates` | `bool` | Lit des covariables connues sur le contexte et l'horizon (défaut `True`). |
| `missing_values` | `bool` | Accepte les `NaN` du contexte et des covariables (défaut `True`). |
| `multivariate` | `bool` | Prévoit ensemble plusieurs cibles (défaut `True`). |
| `max_context` | `int` ou `None` | Contexte le plus long, tronqué par l'adapter. |
| `max_prediction_length` | `int` ou `None` | Prévision la plus longue ; au-delà, l'adapter refuse la ligne. |
| `quantile_levels` | suite ou `None` | Niveaux appris. `None` (défaut) : tout niveau. |
| `interpolates_quantiles` | `bool` | Rend tout niveau compris entre ses niveaux appris (défaut `True`) ; sinon l'adapter interpole. |
<!-- /doc-args -->

Arguments de `register_backend` :

<!-- doc-args: tsforecast.adapters.register_backend -->
| Argument | Type | Description |
|----------|------|-------------|
| `name` | `str` | Nom du backend, passé en `backend=name`. |
| `load` | `Callable` | Fonction `(model_id, *, device, **options)` rendant un backend. |
| `prefixes` | `tuple` de `str` | Préfixes d'identifiants servis, sans tenir compte de la casse ; le plus long l'emporte. |
| `package` | `str` ou `None` | Module importé par le backend, dont l'absence est signalée au chargement. |
| `extra` | `str` ou `None` | Extra de `ts-forecast` qui installe ce module. |
| `requirement` | `str` ou `None` | Exigence qui installe ce module hors de `ts-forecast` (référence Git d'un package absent de PyPI) ; prioritaire sur `extra`. |
| `replace` | `bool` | Remplace un backend de même nom (défaut `False`). |
<!-- /doc-args -->

Référence complète : [API `FoundationModelAdapter`](../api/adapters/FoundationModelAdapter.md),
[API `CallableBackend`](../api/adapters/CallableBackend.md),
[protocole des backends](../api/adapters/backend_protocol.md),
[registre et cache des modèles](../api/adapters/backend_registry.md),
backends [Chronos](../api/adapters/ChronosBackend.md),
[Timestral](../api/adapters/TimestralBackend.md),
[t0](../api/adapters/T0Backend.md).

## 6. Agrégation d'experts : `OnlineAggregator`

`OnlineAggregator` fait partie de `tsforecast.ensemble` et n'exige aucun extra. Seuls les experts
choisis ont leurs dépendances. Il pondère les prévisions de plusieurs experts avec des poids appris
date après date.

### 6.1 Série temporelle : méta-estimateur

Les experts sont des régresseurs sklearn, adapters compris. `fit` produit leurs prévisions hors
échantillon par des plis internes, apprend les poids, puis réajuste chaque expert.

```python
from tsforecast.ensemble import OnlineAggregator

experts = [
    ("ridge", Ridge()),
    ("derive", SktimeAdapter(NaiveForecaster(strategy="drift"))),
    ("autoregressif", DartsAdapter(LinearRegressionModel(lags=3))),
]
aggregator = OnlineAggregator(experts).fit(X_train, y_train)
aggregator.weights_.round(3)
# ridge            0.999
# derive           0.000
# autoregressif    0.000
# Name: weight, dtype: float64
aggregator.oos_predictions_.shape
# (50, 3)
forecasts = pd.DataFrame(
    {name: expert.predict(X_test) for name, expert in zip(aggregator.expert_names_, aggregator.experts_)},
    index=X_test.index,
)
forecasts.assign(agrégat=aggregator.predict(X_test)).round(2)
#              ridge  derive  autoregressif  agrégat
# date
# 2024-08-01  110.12  111.32         110.81   110.12
# 2024-09-01  110.16  111.45         110.92   110.16
# 2024-10-01  109.81  111.59         110.96   109.81
np.allclose(aggregator.predict(X_test), forecasts @ aggregator.weights_)
# True
```

Les plis internes d'un `cv` entier n'ont pas de `gap`. Un splitter de `tsforecast`, avec l'écart de la
tâche, reproduit l'ancienneté des prévisions en conditions réelles :

```python
internal = TSOutOfSampleSplit(n_splits=12, test_size=3, gap=h + d - 1)
OnlineAggregator(experts, cv=internal).fit(X_train, y_train).weights_.round(3)
# ridge            0.793
# derive           0.147
# autoregressif    0.060
# Name: weight, dtype: float64
```

### 6.2 Panel : une agrégation par entité

`pooling="per_entity"` apprend des poids par pays, en plus des poids globaux (`weights_`) qui servent
aux pays inconnus. Avec `cv=3`, la première fenêtre interne compte assez de mois italiens pour le
forecaster sktime, qui en demande trois. Avec les cinq plis par défaut, elle n'en compte que deux et
`fit` lève une `ValueError`.

```python
panel_aggregator = OnlineAggregator(experts, pooling="per_entity", cv=3).fit(Xp_train, yp_train)
panel_aggregator.entity_weights_.round(3)
#          ridge  derive  autoregressif
# country
# FR       0.950   0.045          0.006
# DE       0.903   0.090          0.007
# IT       0.991   0.003          0.006
panel_aggregator.weights_.round(3)
# ridge            0.992
# derive           0.007
# autoregressif    0.001
# Name: weight, dtype: float64
```

### 6.3 Mode `passthrough`

Avec `passthrough` les colonnes de `X` sont considérées comme déjà des prévisions d'experts. Les prévisions hors échantillon de
l'agrégateur ajusté permettent ainsi d'essayer un autre algorithme sans réajuster aucun expert.

```python
oos = aggregator.oos_predictions_
OnlineAggregator("passthrough", aggregation="MLpol").fit(oos, y_train.loc[oos.index]).weights_.round(3)
# ridge            1.0
# derive           0.0
# autoregressif    0.0
# Name: weight, dtype: float64
```

### 6.4 `partial_fit`

`partial_fit` poursuit la séquence avec des lignes postérieures, sans réajuster les experts. En
`passthrough`, il donne les mêmes poids qu'un ajustement sur toutes les lignes.

```python
first, rest = oos.iloc[:-6], oos.iloc[-6:]
online = OnlineAggregator("passthrough").fit(first, y_train.loc[first.index])
online = online.partial_fit(rest, y_train.loc[rest.index])
batch = OnlineAggregator("passthrough").fit(oos, y_train.loc[oos.index])
np.allclose(online.weights_, batch.weights_)
# True
```

### 6.5 `cross_val_score`

L'agrégateur se compare à ses experts avec le même découpage externe.

```python
series_models = [*experts, ("agrégat", OnlineAggregator(experts))]
panel_models = [*experts, ("agrégat", OnlineAggregator(experts, cv=3))]
for (name, series_model), (_, panel_model) in zip(series_models, panel_models):
    series = cross_val_score(series_model, X, y, cv=cv, scoring="neg_mean_absolute_error")
    panels = cross_val_score(panel_model, X_panel, y_panel, cv=cv_panel, scoring="neg_mean_absolute_error")
    print(f"{name:<14} série {(-series).round(2)}  panel {(-panels).round(2)}")
# ridge          série [1.21 2.47 0.79]  panel [1.33 2.35 0.74]
# derive         série [1.83 3.67 2.21]  panel [1.5  2.54 1.3 ]
# autoregressif  série [2.73 4.02 1.65]  panel [2.08 3.09 0.72]
# agrégat        série [1.32 2.47 0.79]  panel [1.34 2.35 0.73]
```

Sur quelques plis, l'agrégat n'est pas nécessairement meilleur que le meilleur expert, car ses poids
suivent les performances passées.

### 6.6 `GridSearchCV`

La recherche porte sur l'agrégation et, par `experts__<nom>__<paramètre>`, sur les experts.

```python
search = GridSearchCV(
    OnlineAggregator(experts),
    {"aggregation": ["BOA", "MLpol"], "experts__ridge__alpha": [0.1, 10.0]},
    cv=cv, scoring="neg_mean_absolute_error",
).fit(X, y)
search.best_params_, (-search.cv_results_["mean_test_score"]).round(3)
# ({'aggregation': 'MLpol', 'experts__ridge__alpha': 0.1}, array([1.496, 1.844, 1.471, 1.612]))
```

Chaque candidat réajuste chaque expert sur chaque pli interne. Pour ne régler que `aggregation`,
`loss` ou `pooling`, le mode `passthrough` sur des prévisions hors échantillon calculées une fois évite
ces ajustements.

### 6.7 Oracles et regret

`oracle_report()` compare l'agrégation, sur sa séquence d'entraînement, à trois combinaisons fixes
choisies **a posteriori**. Ce sont le meilleur expert (`expert`), la meilleure combinaison convexe (`convex`,
poids positifs de somme 1) et la meilleure combinaison linéaire (`linear`, poids réels sans constante).
Ces oracles voient toute la séquence. Ils servent de repères et ne sont pas des prévisions réalisables.

```python
report = aggregator.oracle_report()
report.weights.round(3)
#         ridge  derive  autoregressif
# oracle
# expert  1.000   0.000           0.00
# convex  0.951   0.049           0.00
# linear  1.293   1.881          -2.17
report.losses.iloc[-1].round(2)
# aggregation    167.04
# expert         166.38
# convex         165.56
# linear          68.62
# Name: 2024-05-01 00:00:00, dtype: float64
report.regrets.iloc[-1].round(2)
# expert     0.66
# convex     1.49
# linear    98.42
# Name: 2024-05-01 00:00:00, dtype: float64
```

Les pertes sont cumulées date par date. Le regret est la perte de l'agrégation moins celle de l'oracle.
Il est négatif quand des poids qui varient battent la combinaison fixe. Ici, sur 50 dates, l'agrégation
perd 0,66 sur le meilleur expert (`ridge`). L'oracle linéaire, très en dessous, doit sa perte à des poids
ajustés sur toute la séquence (1,29 ; 1,88 ; −2,17). C'est une borne, pas un modèle à viser. Avec
`loss_gradient=True` (défaut), l'agrégation vise la meilleure combinaison convexe. Son regret contre
`convex` croît alors moins vite que le nombre de dates. Avec `False`, elle vise le meilleur expert.

En `pooling="per_entity"`, chaque entité a ses oracles et ses regrets, indexés par `(pays, date)` :

```python
panel_report = panel_aggregator.oracle_report()
panel_report.regrets.groupby(level="country").last().round(2)
#          expert  convex  linear
# country
# DE        61.02   65.58  174.17
# FR        24.08   26.72  149.95
# IT         1.24    1.24   24.89
```

La fonction `oracle_report` de `tsforecast.ensemble` fait le même calcul sur des prévisions quelconques,
par exemple pour mesurer le regret d'un agrégateur `mse` en perte absolue :

```python
from tsforecast.ensemble import oracle_report

history = aggregator.weights_history_
prediction = (oos.loc[history.index] * history).sum(axis=1)
oracle_report(oos, y_train.loc[oos.index], prediction, loss="mae").regrets.iloc[-1].round(2)
# expert     0.27
# convex     2.14
# linear    32.40
# Name: 2024-05-01 00:00:00, dtype: float64
```

Les oracles se calculent exactement pour `'mse'` (moindres carrés) et pour `'mae'` / `'pinball'`
(programme linéaire). Une perte `Loss` passe par une optimisation numérique, exacte pour une perte
convexe et dérivable.

<!-- doc-args: tsforecast.ensemble.oracle_report -->
| Argument | Type | Description |
|----------|------|-------------|
| `forecasts` | `DataFrame` | Prévisions des experts, une colonne par expert, indexées par date ou par `(entité..., date)`. |
| `y` | `Series` ou tableau | Valeurs observées, sur les mêmes lignes. |
| `prediction` | `Series`, tableau ou `None` | Prévisions de l'agrégation sur ces lignes ; sans elles, aucun regret (`regrets=None`). |
| `loss` | `'mse'`, `'mae'`, `'pinball'` ou `Loss` | Perte des oracles (défaut `'mse'`). |
| `quantile` | `float` | Niveau de la perte `'pinball'` (défaut 0,5). |
| `pooling` | `'global'` ou `'per_entity'` | Une séquence pour tout le panel, les lignes d'une date comptant pour un tour (défaut), ou une par entité. |
<!-- /doc-args -->

### 6.8 Arguments

<!-- doc-args: tsforecast.ensemble.OnlineAggregator -->
**Experts**

| Argument | Type | Description |
|----------|------|-------------|
| `experts` | liste de `(nom, estimateur)` ou `'passthrough'` | Experts ajustés par l'agrégateur, ou colonnes de `X` tenues pour leurs prévisions. |
| `cv` | `int` ou splitter | Plis internes du méta-estimateur : nombre de blocs de dates communs aux entités, sans `gap` (défaut 5), ou splitter dont les tests ne se chevauchent pas. Inutilisé en `passthrough`. |
| `n_jobs` | `int` ou `None` | Ajustements des experts en parallèle (joblib). |

**Agrégation**

| Argument | Type | Description |
|----------|------|-------------|
| `aggregation` | `'BOA'` ou `'MLpol'` | Algorithme de pondération (défaut `'BOA'`). |
| `loss` | `'mse'`, `'mae'`, `'pinball'` ou `Loss` | Perte à réduire (défaut `'mse'`) ; `Loss` fournit une perte et son gradient. |
| `loss_gradient` | `bool` | Linéarise la perte au point du mélange (défaut `True`) : comparaison à la meilleure combinaison des experts ; sinon au meilleur expert. |
| `quantile` | `float` | Niveau de la perte `'pinball'` (défaut 0,5). |
| `init_weights` | `'uniform'` ou poids | Poids a priori, strictement positifs, un par expert. |
| `pooling` | `'global'` ou `'per_entity'` | Une agrégation pour tout le panel (défaut), ou une par entité en plus de la globale. |
<!-- /doc-args -->

Après `fit`, les attributs sont `weights_`, `entity_weights_` (par entité), `weights_history_` (poids de
chaque ligne avant sa cible), `target_history_` (cible de ces lignes), `oos_predictions_` (prévisions
agrégées des experts), `experts_` (méta-estimateur), `expert_names_` et `last_date_`.

Référence complète : [API `OnlineAggregator`](../api/ensemble/OnlineAggregator.md),
[API `Loss`](../api/ensemble/Loss.md),
[API `oracle_report`](../api/ensemble/oracle_report.md),
[API `OracleReport`](../api/ensemble/OracleReport.md).

## Voir aussi

- [Concept : adapters de modèles tiers](../concepts/adapters.md)
- Notebook : `notebooks/5 - Adapters.ipynb`
- [Tutoriel : ensembles train/test rigoureux](pseudo_real_time_forecast.md), pour le jeu supervisé et le `gap`
- [Tutoriel : extensions de scikit-learn](sklearn_extensions.md), pour `XYPipeline` et `DropNaNTarget`
