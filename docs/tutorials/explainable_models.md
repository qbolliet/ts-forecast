# Tutoriel : modèles explicables

Ce tutoriel explique des modèles ajustés sur un panel mensuel dont les moteurs sont connus. Il
calcule des importances globales et locales, remonte les importances d'un pipeline vers ses colonnes
d'origine, réutilise une explication SHAP et montre les limites des méthodes. Le
[concept](../concepts/explainable_models.md) énonce les règles que ces classes appliquent.

`native` et `permutation` ne demandent que scikit-learn. SHAP et LIME demandent des extras.

```bash
uv pip install -e ".[explain-all]"
```

## Table des matières

- [1. Données](#1-donnees)
- [2. Envelopper et ajuster un modèle](#2-envelopper-et-ajuster-un-modele)
- [3. Importances globales](#3-importances-globales)
- [4. Étapes d'un pipeline et colonnes d'origine](#4-etapes-dun-pipeline-et-colonnes-dorigine)
- [5. Importances locales](#5-importances-locales)
- [6. Classifieur](#6-classifieur)
- [7. Intégration avec scikit-learn](#7-integration-avec-scikit-learn)
- [8. Expliquer un modèle déjà ajusté sans l'envelopper](#8-expliquer-un-modele-deja-ajuste-sans-lenvelopper)
- [9. Panels et modèles de prévision](#9-panels-et-modeles-de-prevision)

Les sections s'exécutent dans l'ordre. Chacune réutilise les données et les objets des précédentes.

## 1. Données

Le panel porte trois entités observées chaque mois de 2015 à 2024. La cible dépend de trois
variables. `x_lin` agit linéairement et son amplitude décroît de l'entité `A` à l'entité `C`. `x_nl`
agit par son carré. La colonne textuelle `mois` ajoute un effet en hiver. `bruit` n'a aucun effet.
Les deux dernières années forment le test.

```python
import numpy as np
import pandas as pd

MONTHS = ["jan", "fév", "mar", "avr", "mai", "juin", "juil", "août", "sep", "oct", "nov", "déc"]

rng = np.random.default_rng(0)
dates = pd.date_range("2015-01-01", periods=120, freq="MS", name="date")
index = pd.MultiIndex.from_product([["A", "B", "C"], dates], names=["entity", "date"])
n = len(index)

month = np.array(MONTHS)[index.get_level_values("date").month - 1]
X = pd.DataFrame({
    "x_lin": np.repeat([2.0, 1.0, 0.5], len(dates)) * rng.normal(size=n),
    "x_nl": rng.uniform(-2, 2, n),
    "bruit": rng.normal(size=n),
    "mois": pd.array(month, dtype="str"),
}, index=index)
winter = X["mois"].isin(["déc", "jan", "fév"])
y = 2 * X["x_lin"] + 1.5 * X["x_nl"] ** 2 + 3 * winter + rng.normal(0, 0.5, n)

is_train = index.get_level_values("date") < "2023-01-01"
X_train, y_train = X[is_train], y[is_train]
X_test, y_test = X[~is_train], y[~is_train]
X_train.shape, X_test.shape
# ((288, 4), (72, 4))
```

## 2. Envelopper et ajuster un modèle

Le modèle à expliquer est un `Pipeline`. Il encode le mois en indicatrices puis ajuste une forêt
aléatoire. `FeatureImportanceRegressor` l'enveloppe et reçoit les méthodes d'importance. Une méthode
se désigne par son nom (`"permutation"`) ou par un calculateur paramétré
(`SHAPGlobalCalculator(algorithm="tree")`).

```python
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from tsforecast.explain import FeatureImportanceRegressor
from tsforecast.explain.importance import SHAPGlobalCalculator, SHAPLocalCalculator

NUMERIC = ["x_lin", "x_nl", "bruit"]


def make_pipeline():
    encode = ColumnTransformer([("num", "passthrough", NUMERIC), ("cat", OneHotEncoder(), ["mois"])])
    forest = RandomForestRegressor(n_estimators=50, random_state=0)
    return Pipeline([("encode", encode), ("forest", forest)])


explained = FeatureImportanceRegressor(
    make_pipeline(),
    global_importance_methods=["native", "permutation", SHAPGlobalCalculator(algorithm="tree")],
    local_importance_methods=SHAPLocalCalculator(algorithm="tree"),
    n_background=100,
    random_state=0,
).fit(X_train, y_train)
round(explained.score(X_test, y_test), 3)
# 0.888
```

Le `fit` ajuste une copie du pipeline, `estimator_`, et laisse l'objet reçu intact. Il mémorise les
noms des colonnes et un échantillon de lignes de référence. Il ne calcule aucune importance.

```python
hasattr(explained.estimator, "n_features_in_"), hasattr(explained.estimator_, "n_features_in_")
# (False, True)
list(explained.feature_names_in_), explained.background_.shape
# (['x_lin', 'x_nl', 'bruit', 'mois'], (100, 4))
```

### 2.1 Arguments

`FeatureImportanceClassifier` prend les mêmes arguments.

<!-- doc-args: tsforecast.explain.FeatureImportanceRegressor -->
**Modèle**

| Argument | Type | Description |
|----------|------|-------------|
| `estimator` | estimateur | Régresseur ou classifieur sklearn, `Pipeline`, `XYPipeline`, adapter ou `FrozenEstimator`. |

**Méthodes et niveau**

| Argument | Type | Description |
|----------|------|-------------|
| `global_importance_methods` | `str`, calculateur, liste ou `None` | Méthodes globales parmi `"native"`, `"permutation"` et `"shap"` (défaut `"permutation"`). |
| `local_importance_methods` | `str`, calculateur, liste ou `None` | Méthodes locales parmi `"shap"` et `"lime"` (défaut `None`). |
| `importance_step` | `str` ou `None` | Niveau expliqué par défaut. `None` vaut `"final"`. Accepte aussi `"original"` ou le nom d'une étape. |

**Référence et graine**

| Argument | Type | Description |
|----------|------|-------------|
| `n_background` | `int` | Nombre de lignes de `X` gardées comme référence de SHAP et de LIME (défaut 100). |
| `random_state` | `int`, générateur ou `None` | Graine du tirage de ces lignes. Elle est aussi donnée aux méthodes désignées par leur nom. Un calculateur passé en instance garde la sienne. |
<!-- /doc-args -->

Référence complète dans l'[API du régresseur](../api/explain/FeatureImportanceRegressor.md) et
l'[API du classifieur](../api/explain/FeatureImportanceClassifier.md).

## 3. Importances globales

`get_global_importance` rend un `DataFrame` indexé par les variables, avec une colonne par méthode.
`aggregate_to="original"` ramène les douze indicatrices à la colonne `mois`.

```python
explained.get_global_importance(X_test, y_test, aggregate_to="original").round(3)
#          native  permutation  permutation_std   shap
# feature
# x_lin     0.633        1.357            0.124  1.965
# x_nl      0.238        0.344            0.031  1.108
# bruit     0.027        0.002            0.004  0.049
# mois      0.102        0.163            0.016  0.555
```

Les trois méthodes retrouvent les moteurs et écartent `bruit`. Leurs échelles diffèrent, car elles
ne mesurent pas la même chose.

- `native` répartit la baisse d'impureté de la forêt. Ses valeurs somment à 1.
- `permutation` mesure la baisse du `R²` quand une variable est mélangée. `permutation_std` est son
  écart type sur les répétitions.
- `shap` est la moyenne des valeurs absolues des contributions, dans l'unité de la cible.

Un calculateur paramétré change le nombre de répétitions ou le score. La fonction
`global_importance` s'applique ici au modèle ajusté, sans refaire le `fit`.

```python
from tsforecast.explain import global_importance
from tsforecast.explain.importance import PermutationImportanceCalculator

permutation = PermutationImportanceCalculator(
    n_repeats=30, scoring="neg_mean_absolute_error", random_state=0
)
global_importance(
    explained.estimator_, X_test, y_test, methods=permutation, aggregate_to="original"
).round(3)
#          permutation  permutation_std
# feature
# x_lin          2.153            0.156
# x_nl           0.901            0.105
# bruit         -0.012            0.014
# mois           0.492            0.060
```

Les importances sont rendues en valeurs brutes. Une part s'obtient par une division.

```python
shap_importance = explained.get_global_importance(X_test, y_test, aggregate_to="original")["shap"]
(shap_importance / shap_importance.sum()).round(3)
# feature
# x_lin    0.534
# x_nl     0.301
# bruit    0.013
# mois     0.151
# Name: shap, dtype: float64
```

### 3.1 Arguments

<!-- doc-args: tsforecast.explain.FeatureImportanceRegressor.get_global_importance -->
**Données**

| Argument | Type | Description |
|----------|------|-------------|
| `X` | `DataFrame`, tableau ou `None` | Lignes d'évaluation. Requis par `"permutation"`, et par `"shap"` sans `explanation`. |
| `y` | `Series`, tableau ou `None` | Cible alignée sur `X`, requise par `"permutation"`. Les lignes sans cible sont écartées. |

**Niveaux**

| Argument | Type | Description |
|----------|------|-------------|
| `step` | `str` ou `None` | Niveau expliqué. `None` reprend `importance_step`. |
| `aggregate_to` | `str` ou `None` | Niveau de rendu, antérieur ou égal à `step`. `None` vaut `step`. |
| `lineage` | `dict` ou `None` | Filiations fournies par étape, `{étape: {sortie: entrée}}`. |

**Réutilisation**

| Argument | Type | Description |
|----------|------|-------------|
| `explanation` | `shap.Explanation` ou `None` | Explication des colonnes de `step`, lue par `"shap"` sans appeler le modèle. |
<!-- /doc-args -->

<!-- doc-args: tsforecast.explain.importance.NativeImportanceCalculator -->
**`NativeImportanceCalculator`**

| Argument | Type | Description |
|----------|------|-------------|
| `importance_type` | `str` ou `None` | Score d'un booster XGBoost (`"weight"`, `"gain"`, `"cover"`, `"total_gain"`, `"total_cover"`). `None` lit `feature_importances_`. |
<!-- /doc-args -->

<!-- doc-args: tsforecast.explain.importance.PermutationImportanceCalculator -->
**`PermutationImportanceCalculator`**

| Argument | Type | Description |
|----------|------|-------------|
| `n_repeats` | `int` | Nombre de mélanges de chaque variable (défaut 10). |
| `scoring` | `str`, fonction ou `None` | Score unique du modèle. `None` utilise sa méthode `score`. |
| `n_jobs` | `int` ou `None` | Nombre de tâches parallèles sur les variables. |
| `random_state` | `int`, générateur ou `None` | Graine des mélanges. |
| `within_entity` | `bool` | Mélange chaque variable à l'intérieur de chaque entité d'un panel (défaut `False`). |
<!-- /doc-args -->

<!-- doc-args: tsforecast.explain.importance.SHAPGlobalCalculator -->
**`SHAPGlobalCalculator`**

| Argument | Type | Description |
|----------|------|-------------|
| `algorithm` | `str` | Algorithme de `shap.Explainer` parmi `"auto"` (défaut), `"exact"`, `"permutation"`, `"partition"`, `"tree"` et `"linear"`. |
| `max_evals` | `int` ou `None` | Nombre d'évaluations du modèle par ligne. `None` garde le défaut. |
| `random_state` | `int`, générateur ou `None` | Graine posée avant chaque appel de l'explainer. |
<!-- /doc-args -->

Référence complète dans l'[API des calculateurs](../api/explain/calculators.md).

## 4. Étapes d'un pipeline et colonnes d'origine

Par défaut, l'explication porte sur l'entrée de l'estimateur final (`"final"`). La forêt reçoit ici
quinze colonnes.

```python
explained.get_global_importance(X_test, y_test).round(3).head(6)
#                 native  permutation  permutation_std   shap
# feature
# num__x_lin       0.633        1.357            0.124  1.965
# num__x_nl        0.238        0.344            0.031  1.108
# num__bruit       0.027        0.002            0.004  0.049
# cat__mois_août   0.003       -0.001            0.002  0.009
# cat__mois_avr    0.002       -0.000            0.001  0.010
# cat__mois_déc    0.027        0.046            0.010  0.213
```

`feature_lineage` donne la colonne d'origine de chaque colonne expliquée. C'est cette filiation qui
permet la somme demandée par `aggregate_to`.

```python
from tsforecast.explain import feature_lineage

lineage = feature_lineage(explained.estimator_)
lineage.head(6)
# feature
# num__x_lin        x_lin
# num__x_nl          x_nl
# num__bruit        bruit
# cat__mois_août     mois
# cat__mois_avr      mois
# cat__mois_déc      mois
# Name: original, dtype: str
lineage.value_counts()
# original
# mois     12
# x_lin     1
# x_nl      1
# bruit     1
# Name: count, dtype: int64
```

`step="original"` explique le pipeline entier à partir des colonnes de `X`. La permutation s'y
applique à toute colonne. SHAP et LIME fabriquent des lignes à partir des valeurs des colonnes et
refusent le texte. L'appel suivant échoue donc, car `"shap"` fait partie des méthodes demandées.

```python
try:
    explained.get_global_importance(X_test, y_test, step="original")
except ValueError as error:
    print(str(error).replace(". ", ".\n"))
# SHAP replaces column values by those of background rows, which needs numeric columns, and 'mois' is not numeric.
# Explain the input of the final estimator (step='final') and aggregate to the original columns (aggregate_to='original'), or use the 'permutation' importance at step='original'.
```

Une projection mêle les colonnes et n'a pas de filiation exacte. La remontée est alors refusée.

```python
from sklearn.decomposition import PCA

projected = Pipeline([
    ("pca", PCA(n_components=2)),
    ("forest", RandomForestRegressor(n_estimators=50, random_state=0)),
]).fit(X_train[NUMERIC], y_train)
try:
    global_importance(projected, methods="native", aggregate_to="original")
except ValueError as error:
    print(str(error).replace(". ", ".\n"))
# Step 'pca' (PCA) mixes its input columns: no exact lineage from its outputs to its inputs.
# Pass lineage={'pca': {output: input}} to aggregate anyway, or use the 'permutation' importance at the level you want.
```

`lineage` impose une filiation, étape par étape. Chaque sortie de l'étape doit avoir une colonne
d'entrée. Une colonne sans sortie reçoit 0. Cette filiation est une hypothèse de l'utilisateur, que
le paquet ne vérifie pas.

```python
given = {"pca": {"pca0": "x_lin", "pca1": "x_nl"}}
global_importance(projected, methods="native", aggregate_to="original", lineage=given).round(3)
#          native
# feature
# x_lin     0.626
# x_nl      0.374
# bruit     0.000
```

### 4.1 Arguments de `feature_lineage`

<!-- doc-args: tsforecast.explain.feature_lineage -->
| Argument | Type | Description |
|----------|------|-------------|
| `model` | estimateur | Estimateur ou pipeline ajusté. |
| `step` | `str` | Niveau de départ, `"final"` par défaut. |
| `aggregate_to` | `str` | Niveau d'arrivée, antérieur ou égal, `"original"` par défaut. |
| `lineage` | `dict` ou `None` | Filiations fournies par étape. |
<!-- /doc-args -->

Référence complète dans l'[API des fonctions](../api/explain/functions.md).

## 5. Importances locales

`get_local_importance` rend un dictionnaire qui associe à chaque méthode un `DataFrame` indexé comme
`X`. Chaque valeur est la contribution d'une variable à la prédiction d'une ligne.

```python
local = explained.get_local_importance(X_test, aggregate_to="original")["shap"]
local.head(3).round(3)
# feature            x_lin   x_nl  bruit   mois
# entity date
# A      2023-01-01  1.477  0.018  0.008  1.369
#        2023-02-01 -2.179 -1.290 -0.042  1.558
#        2023-03-01 -4.447  0.396 -0.058 -0.208
```

L'index `(entity, date)` est conservé. Les contributions se résument donc par entité ou par date.
L'importance de `x_lin` décroît de `A` à `C`, comme dans les données.

```python
local.abs().groupby(level="entity").mean().round(3)
# feature  x_lin   x_nl  bruit   mois
# entity
# A        2.957  0.931  0.046  0.539
# B        2.065  1.276  0.045  0.553
# C        0.873  1.118  0.056  0.572
```

### 5.1 L'explication SHAP

`get_shap_explanation` rend un objet `shap.Explanation`. La valeur de base ajoutée aux contributions
d'une ligne redonne sa prédiction.

```python
explanation = explained.get_shap_explanation(X_test, aggregate_to="original")
explanation.values.shape, round(float(explanation.base_values[0]), 3)
# ((72, 4), 2.289)
np.allclose(explanation.base_values + explanation.values.sum(axis=1), explained.predict(X_test))
# True
```

L'objet se trace avec `shap.plots`, le paquet ne fournissant aucune fonction de graphique. La colonne
`mois` est textuelle. Ses valeurs sont dans `display_data` et valent `NaN` dans `data`.

```python
import matplotlib.pyplot as plt
import shap

shap.plots.waterfall(explanation[0], show=False)
plt.show()
shap.plots.bar(explanation, show=False)
plt.show()
```

### 5.2 Réutiliser une explication

Une explication calculée au niveau expliqué se passe en `explanation=`. L'importance SHAP globale et
les importances locales en sont déduites sans nouvel appel du modèle.

```python
explanation_final = explained.get_shap_explanation(X_test)
reused = explained.get_local_importance(
    X_test, aggregate_to="original", explanation=explanation_final
)["shap"]
np.allclose(reused, local)
# True
explained.get_global_importance(
    X_test, y_test, aggregate_to="original", explanation=explanation_final
)["shap"].round(3)
# feature
# x_lin    1.965
# x_nl     1.108
# bruit    0.049
# mois     0.555
# Name: shap, dtype: float64
```

Les arbres donnent aussi des valeurs d'interaction, une matrice par ligne.

```python
encoded = explained.estimator_[:-1].transform(X_test.head(3))
SHAPLocalCalculator().compute_interactions(explained.estimator_["forest"], encoded).shape
# (3, 15, 15)
```

### 5.3 Arguments

<!-- doc-args: tsforecast.explain.FeatureImportanceRegressor.get_local_importance -->
**`get_local_importance`**

| Argument | Type | Description |
|----------|------|-------------|
| `X` | `DataFrame` ou tableau | Lignes à expliquer. |
| `step` | `str` ou `None` | Niveau expliqué. `None` reprend `importance_step`. |
| `aggregate_to` | `str` ou `None` | Niveau de rendu, antérieur ou égal à `step`. |
| `lineage` | `dict` ou `None` | Filiations fournies par étape. |
| `background` | `DataFrame`, tableau ou `None` | Lignes de référence. `None` prend `background_` et réutilise l'explainer en cache. |
| `classes` | étiquette, liste ou `None` | Classes expliquées d'un classifieur. `None` prend la classe prédite de chaque ligne. |
| `explanation` | `shap.Explanation` ou `None` | Explication des lignes de `X` au niveau `step`, lue par `"shap"`. |
<!-- /doc-args -->

<!-- doc-args: tsforecast.explain.FeatureImportanceRegressor.get_shap_explanation -->
**`get_shap_explanation`**

| Argument | Type | Description |
|----------|------|-------------|
| `X` | `DataFrame` ou tableau | Lignes à expliquer. |
| `step` | `str` ou `None` | Niveau expliqué. `None` reprend `importance_step`. |
| `aggregate_to` | `str` ou `None` | Niveau de rendu, antérieur ou égal à `step`. |
| `lineage` | `dict` ou `None` | Filiations fournies par étape. |
| `background` | `DataFrame`, tableau ou `None` | Lignes de référence. `None` prend `background_`. |
<!-- /doc-args -->

<!-- doc-args: tsforecast.explain.importance.SHAPLocalCalculator -->
**`SHAPLocalCalculator`**

| Argument | Type | Description |
|----------|------|-------------|
| `algorithm` | `str` | Algorithme de `shap.Explainer`. `"auto"` (défaut) énumère les coalitions jusqu'à dix variables et les échantillonne au-delà. `"tree"` et `"linear"` lisent un estimateur seul. |
| `max_evals` | `int` ou `None` | Nombre d'évaluations du modèle par ligne. |
| `random_state` | `int`, générateur ou `None` | Graine posée avant chaque appel de l'explainer. |
<!-- /doc-args -->

Référence complète dans l'[API du régresseur](../api/explain/FeatureImportanceRegressor.md) et
l'[API des calculateurs](../api/explain/calculators.md).

## 6. Classifieur

La cible devient textuelle. Elle vaut `hausse` au-dessus de la médiane d'entraînement et `baisse`
sinon. `FeatureImportanceClassifier` expose `classes_` et `predict_proba` comme le classifieur
enveloppé. Le calculateur LIME est ici une instance, qui reçoit sa propre graine.

```python
from sklearn.ensemble import RandomForestClassifier

from tsforecast.explain import FeatureImportanceClassifier
from tsforecast.explain.importance import LIMELocalCalculator

direction = pd.Series(
    np.where(y > y_train.median(), "hausse", "baisse"), index=y.index, dtype="str"
)
classifier = FeatureImportanceClassifier(
    make_pipeline().set_params(forest=RandomForestClassifier(n_estimators=50, random_state=0)),
    local_importance_methods=[
        SHAPLocalCalculator(algorithm="tree"),
        LIMELocalCalculator(num_samples=1000, random_state=0),
    ],
    n_background=100,
    random_state=0,
).fit(X_train, direction[is_train])
classifier.classes_.tolist(), round(classifier.score(X_test, direction[~is_train]), 3)
# (['baisse', 'hausse'], 0.917)
```

SHAP et LIME expliquent la probabilité d'une classe. Sans `classes`, c'est la classe prédite de
chaque ligne.

```python
rows = X_test.iloc[:3]
classifier.predict(rows).tolist()
# ['hausse', 'baisse', 'baisse']
by_method = classifier.get_local_importance(rows, aggregate_to="original")
by_method["shap"].round(3)
# feature            x_lin   x_nl  bruit   mois
# entity date
# A      2023-01-01  0.138 -0.033  0.007  0.248
#        2023-02-01  0.272  0.138  0.001 -0.212
#        2023-03-01  0.249 -0.044 -0.012  0.066
by_method["lime"].round(3)
# feature            x_lin   x_nl  bruit   mois
# entity date
# A      2023-01-01  0.020  0.183  0.007 -0.124
#        2023-02-01  0.339  0.146  0.004 -0.001
#        2023-03-01  0.342 -0.141 -0.008  0.525
```

Les deux méthodes ne répondent pas à la même question. SHAP répartit l'écart entre la probabilité de
la ligne et la valeur de base. LIME donne les poids d'un modèle linéaire ajusté autour de la ligne.
Leurs valeurs ne se comparent donc pas terme à terme.

`classes` fixe la classe expliquée. Une liste donne un bloc de colonnes par classe. Les deux classes
d'un classifieur binaire ont des contributions opposées.

```python
both = classifier.get_local_importance(
    rows, aggregate_to="original", classes=["baisse", "hausse"]
)["shap"]
both["hausse"].round(3)
# feature            x_lin   x_nl  bruit   mois
# entity date
# A      2023-01-01  0.138 -0.033  0.007  0.248
#        2023-02-01 -0.272 -0.138 -0.001  0.212
#        2023-03-01 -0.249  0.044  0.012 -0.066
np.allclose(both["baisse"], -both["hausse"])
# True
```

`get_lime_explanations` rend les objets `lime.explanation.Explanation`, un par ligne. Ils portent les
conditions du modèle local et se tracent avec `as_pyplot_figure()`.

```python
explanations = classifier.get_lime_explanations(rows, classes="hausse")
[(condition, round(float(weight), 3)) for condition, weight in explanations.iloc[0].as_list()[:3]]
# [('cat__mois_déc=0', -0.319), ('cat__mois_fév=0', -0.225), ('cat__mois_jan=1', 0.197)]
```

### 6.1 Arguments

<!-- doc-args: tsforecast.explain.FeatureImportanceRegressor.get_lime_explanations -->
**`get_lime_explanations`**

| Argument | Type | Description |
|----------|------|-------------|
| `X` | `DataFrame` ou tableau | Lignes à expliquer. |
| `step` | `str` ou `None` | Niveau expliqué. `None` reprend `importance_step`. |
| `background` | `DataFrame`, tableau ou `None` | Lignes de référence. `None` prend `background_`. |
| `classes` | étiquette, liste ou `None` | Classes expliquées d'un classifieur. |
<!-- /doc-args -->

<!-- doc-args: tsforecast.explain.importance.LIMELocalCalculator -->
**`LIMELocalCalculator`, modèle local**

| Argument | Type | Description |
|----------|------|-------------|
| `num_features` | `int` ou `None` | Nombre de variables du modèle local. `None` les garde toutes. |
| `num_samples` | `int` | Nombre de lignes tirées autour de chaque ligne (défaut 5000). |
| `model_regressor` | régresseur ou `None` | Modèle local. `None` prend la régression ridge de LIME. |

**Variables catégorielles**

| Argument | Type | Description |
|----------|------|-------------|
| `discretize_continuous` | `bool` | Découpe les variables continues en quartiles (défaut `True`). |
| `categorical_features` | liste ou `None` | Positions ou noms des variables catégorielles. |
| `categorical_names` | `dict` ou `None` | Noms des valeurs de chaque variable catégorielle, par position. |
| `auto_detect_categorical` | `bool` | Traite comme catégorielles les colonnes à peu de valeurs distinctes (défaut `True`). |
| `categorical_threshold` | `int` | Nombre maximal de valeurs distinctes d'une colonne détectée (défaut 10). |

**Graine**

| Argument | Type | Description |
|----------|------|-------------|
| `random_state` | `int`, générateur ou `None` | Graine de l'explainer de chaque ligne. |
<!-- /doc-args -->

Référence complète dans l'[API du classifieur](../api/explain/FeatureImportanceClassifier.md) et
l'[API des calculateurs](../api/explain/calculators.md).

## 7. Intégration avec scikit-learn

### 7.1 Importances par pli d'une validation croisée temporelle

`cross_validate` rend l'estimateur ajusté et les lignes de test de chaque pli. La dispersion des
importances entre les plis mesure leur stabilité.

```python
from sklearn.model_selection import GridSearchCV, cross_validate

from tsforecast.crossvals import PanelOutOfSampleSplit

cv = PanelOutOfSampleSplit(n_splits=3, test_size=12)
folds = cross_validate(
    FeatureImportanceRegressor(make_pipeline(), random_state=0), X, y, cv=cv,
    return_estimator=True, return_indices=True,
)
per_fold = pd.DataFrame({
    f"pli {number}": fitted.get_global_importance(
        X.iloc[test], y.iloc[test], aggregate_to="original"
    )["permutation"]
    for number, (fitted, test) in enumerate(
        zip(folds["estimator"], folds["indices"]["test"]), start=1
    )
})
per_fold.round(3)
#          pli 1  pli 2  pli 3
# feature
# x_lin    1.555  1.474  1.134
# x_nl     0.545  0.378  0.287
# bruit    0.009  0.002 -0.002
# mois     0.218  0.226  0.141
```

### 7.2 Recherche d'hyperparamètres

Les paramètres du modèle enveloppé se nomment `estimator__<étape>__<paramètre>`. Le meilleur
estimateur est lui-même un prédicteur explicable.

```python
search = GridSearchCV(
    FeatureImportanceRegressor(make_pipeline(), random_state=0),
    {"estimator__forest__max_depth": [3, 8]},
    cv=cv,
).fit(X_train, y_train)
search.best_params_
# {'estimator__forest__max_depth': 8}
search.best_estimator_.get_global_importance(X_test, y_test, aggregate_to="original").round(3)
#          permutation  permutation_std
# feature
# x_lin          1.315            0.123
# x_nl           0.321            0.033
# bruit          0.000            0.003
# mois           0.154            0.013
```

### 7.3 `XYPipeline`

Pour expliquer à partir des colonnes brutes, le prédicteur enveloppe le pipeline **entier**. Ici, les
cibles des deux derniers mois d'entraînement ne sont pas publiées. `DropNaNTarget` écarte ces lignes
à l'ajustement. L'explication ne retire aucune ligne de `X`.

```python
from tsforecast.xy import DropNaNTarget, XYPipeline

y_published = y_train.mask(y_train.index.get_level_values("date") >= "2022-11-01")
xy_pipeline = XYPipeline([("drop", DropNaNTarget()), *make_pipeline().steps])
explained_xy = FeatureImportanceRegressor(
    xy_pipeline, local_importance_methods=SHAPLocalCalculator(algorithm="tree"), random_state=0
).fit(X_train, y_published)
int(y_published.isna().sum()), len(explained_xy.get_local_importance(X_test)["shap"]) == len(X_test)
# (6, True)
```

### 7.4 Modèle déjà ajusté

`FrozenEstimator` signale à scikit-learn qu'un modèle est ajusté. Le `fit` du prédicteur ne le
réentraîne pas. Il mémorise seulement les noms de colonnes et les lignes de référence.

```python
from sklearn.frozen import FrozenEstimator

model = make_pipeline().fit(X_train, y_train)
frozen = FeatureImportanceRegressor(FrozenEstimator(model), random_state=0).fit(X_train, y_train)
np.allclose(frozen.predict(X_test), model.predict(X_test))
# True
```

## 8. Expliquer un modèle déjà ajusté sans l'envelopper

Les fonctions du module reçoivent le modèle ajusté. SHAP et LIME demandent en plus des lignes de
référence, prises ici dans l'entraînement.

```python
from tsforecast.explain import lime_explanations, local_importance, shap_explanation

background = X_train.sample(100, random_state=0).sort_index()
rows = X_test.iloc[:2]
local_importance(model, rows, background, aggregate_to="original", random_state=0)["shap"].round(3)
# feature            x_lin   x_nl  bruit   mois
# entity date
# A      2023-01-01  1.475  0.009  0.006  1.384
#        2023-02-01 -2.195 -1.281 -0.039  1.564
shap_explanation(model, rows, background, algorithm="tree").values.shape
# (2, 15)
lime_explanations(
    model, rows, background, calculator=LIMELocalCalculator(num_samples=1000, random_state=0)
).index.tolist()
# [('A', Timestamp('2023-01-01 00:00:00')), ('A', Timestamp('2023-02-01 00:00:00'))]
```

### 8.1 Arguments

<!-- doc-args: tsforecast.explain.global_importance -->
**`global_importance`**

| Argument | Type | Description |
|----------|------|-------------|
| `model` | estimateur | Estimateur ou pipeline ajusté. |
| `X` | `DataFrame`, tableau ou `None` | Lignes d'évaluation, aux colonnes vues à l'ajustement. |
| `y` | `Series`, tableau ou `None` | Cible alignée sur `X`, requise par `"permutation"`. |
| `methods` | `str`, calculateur ou liste | Méthodes globales (défaut `"permutation"`). |
| `step` | `str` | Niveau expliqué (défaut `"final"`). |
| `aggregate_to` | `str` ou `None` | Niveau de rendu, antérieur ou égal à `step`. |
| `lineage` | `dict` ou `None` | Filiations fournies par étape. |
| `background` | `DataFrame`, tableau ou `None` | Lignes de référence de SHAP. |
| `explanation` | `shap.Explanation` ou `None` | Explication des colonnes de `step`, lue par `"shap"`. |
| `random_state` | `int`, générateur ou `None` | Graine des méthodes désignées par leur nom. |
<!-- /doc-args -->

<!-- doc-args: tsforecast.explain.local_importance -->
**`local_importance`**

| Argument | Type | Description |
|----------|------|-------------|
| `model` | estimateur | Estimateur ou pipeline ajusté. |
| `X` | `DataFrame` ou tableau | Lignes à expliquer. |
| `background` | `DataFrame`, tableau ou `None` | Lignes de référence. `None` n'est accepté que si SHAP lit `explanation`. |
| `methods` | `str`, calculateur ou liste | Méthodes locales (défaut `"shap"`). |
| `step` | `str` | Niveau expliqué (défaut `"final"`). |
| `aggregate_to` | `str` ou `None` | Niveau de rendu, antérieur ou égal à `step`. |
| `lineage` | `dict` ou `None` | Filiations fournies par étape. |
| `classes` | étiquette, liste ou `None` | Classes expliquées d'un classifieur. |
| `explanation` | `shap.Explanation` ou `None` | Explication des lignes de `X`, lue par `"shap"`. |
| `random_state` | `int`, générateur ou `None` | Graine des méthodes désignées par leur nom. |
<!-- /doc-args -->

<!-- doc-args: tsforecast.explain.shap_explanation -->
**`shap_explanation`**

| Argument | Type | Description |
|----------|------|-------------|
| `model` | estimateur | Estimateur ou pipeline ajusté. |
| `X` | `DataFrame` ou tableau | Lignes à expliquer. |
| `background` | `DataFrame`, tableau ou `None` | Lignes de référence, inutiles avec `explainer`. |
| `step` | `str` | Niveau expliqué (défaut `"final"`). |
| `aggregate_to` | `str` ou `None` | Niveau de rendu, antérieur ou égal à `step`. |
| `lineage` | `dict` ou `None` | Filiations fournies par étape. |
| `algorithm` | `str` | Algorithme de `shap.Explainer` (défaut `"auto"`). |
| `max_evals` | `int` ou `None` | Nombre d'évaluations du modèle par ligne. |
| `explainer` | explainer SHAP ou `None` | Explainer du modèle au niveau `step`, utilisé tel quel. |
| `random_state` | `int`, générateur ou `None` | Graine posée avant chaque appel de l'explainer. |
<!-- /doc-args -->

<!-- doc-args: tsforecast.explain.lime_explanations -->
**`lime_explanations`**

| Argument | Type | Description |
|----------|------|-------------|
| `model` | estimateur | Estimateur ou pipeline ajusté. |
| `X` | `DataFrame` ou tableau | Lignes à expliquer. |
| `background` | `DataFrame` ou tableau | Lignes de référence. |
| `step` | `str` | Niveau expliqué (défaut `"final"`). |
| `classes` | étiquette, liste ou `None` | Classes expliquées d'un classifieur. |
| `calculator` | `LIMELocalCalculator` ou `None` | Réglages de LIME. `None` crée un calculateur par défaut. |
| `random_state` | `int`, générateur ou `None` | Graine du calculateur par défaut. |
<!-- /doc-args -->

Référence complète dans l'[API des fonctions](../api/explain/functions.md).

## 9. Panels et modèles de prévision

### 9.1 Permutation à l'intérieur des entités

Mélanger une variable sur tout le panel échange des valeurs entre entités. `within_entity=True`
mélange chaque variable à l'intérieur de chaque entité. Une variable constante dans chaque entité a
alors une importance nulle.

```python
from sklearn.linear_model import LinearRegression

sized = X[["x_lin"]].assign(taille=np.repeat([3.0, 2.0, 1.0], len(dates)))
target = 2 * sized["x_lin"] + 3 * sized["taille"]
linear = LinearRegression().fit(sized[is_train], target[is_train])
pd.concat({
    name: global_importance(
        linear, sized[~is_train], target[~is_train],
        methods=PermutationImportanceCalculator(random_state=0, within_entity=within),
    )["permutation"]
    for name, within in [("tout le panel", False), ("par entité", True)]
}, axis=1).round(3)
#          tout le panel  par entité
# feature
# x_lin            1.256       1.105
# taille           0.904       0.000
```

### 9.2 Adapters

SHAP et LIME évaluent le modèle sur des lignes fabriquées. Un [adapter](../concepts/adapters.md) les
accepte seulement s'il prévoit chaque ligne à partir de ses variables et de ses étiquettes, ce que
déclare sa méthode `predict_rowwise`. C'est le cas de `DartsAdapter` en mode `"row"`.

```bash
uv pip install -e ".[adapters-darts]"
```

```python
from darts.models import LinearRegressionModel

from tsforecast.adapters import DartsAdapter

adapter = FeatureImportanceRegressor(
    DartsAdapter(LinearRegressionModel(lags_future_covariates=[0])),
    local_importance_methods="shap",
    n_background=40,
    random_state=0,
).fit(X_train[NUMERIC], y_train)
adapter.estimator_.mode_
# 'row'
adapter.get_local_importance(X_test[NUMERIC].iloc[:3])["shap"].round(3)
# feature            x_lin   x_nl  bruit
# entity date
# A      2023-01-01  1.345  0.105  0.019
#        2023-02-01 -1.606  0.042  0.003
#        2023-03-01 -4.592 -0.102  0.001
```

Avec des retards de la cible, le modèle prolonge un historique. SHAP et LIME sont refusés avant tout
calcul. La permutation reste disponible.

```python
recursive = FeatureImportanceRegressor(
    DartsAdapter(LinearRegressionModel(lags=2, lags_future_covariates=[0])),
    local_importance_methods="shap",
    n_background=40,
    random_state=0,
).fit(X_train[NUMERIC], y_train)
recursive.estimator_.mode_
# 'global'
try:
    recursive.get_local_importance(X_test[NUMERIC].iloc[:3])
except ValueError as error:
    print(str(error).split(". ")[-1])
# Use the 'permutation' global importance, which keeps the index of X.
recursive.get_global_importance(X_test[NUMERIC], y_test).round(3)
#          permutation  permutation_std
# feature
# x_lin          1.365            0.209
# x_nl           0.005            0.004
# bruit          0.000            0.000
```

## Pour aller plus loin

- Concept [Modèles explicables](../concepts/explainable_models.md)
- Notebook `notebooks/6 - Explainable models.ipynb`, avec les graphiques et la comparaison à la
  vérité
- API : [FeatureImportanceRegressor](../api/explain/FeatureImportanceRegressor.md),
  [FeatureImportanceClassifier](../api/explain/FeatureImportanceClassifier.md),
  [calculateurs](../api/explain/calculators.md), [fonctions](../api/explain/functions.md)
