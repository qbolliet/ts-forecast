# Modèles explicables

## Le problème

Un modèle entraîné renvoie des prévisions, mais il ne dit pas quelles variables les sous-tendent. scikit-learn,
SHAP et LIME répondent chacun à une partie de la question, avec leurs propres formats. Sur des séries
temporelles et des panels, trois difficultés s'ajoutent.

- L'index `(entité, date)` se perd dans les jeux de données que ces outils manipulent.
- Les importances portent sur les colonnes que voit le dernier estimateur, souvent différentes des
  colonnes d'origine après un preprocessing.
- Certains modèles ont besoin de l'index pour prédire, alors que SHAP et LIME fabriquent des lignes
  qui n'en ont pas.

`tsforecast.explain` enveloppe un estimateur quelconque dans un méta-estimateur. Celui-ci prédit
comme le modèle et calcule en plus des importances de variables, indexées comme les données.

## Vue d'ensemble

| Besoin | Outil | Extra |
|--------|-------|-------|
| Prédire et expliquer un régresseur | `FeatureImportanceRegressor` | selon les méthodes |
| Prédire et expliquer un classifieur | `FeatureImportanceClassifier` | selon les méthodes |
| Expliquer un modèle déjà ajusté sans l'envelopper | `global_importance`, `local_importance`, `shap_explanation`, `lime_explanations` | selon les méthodes |
| Connaître la colonne d'origine de chaque colonne | `feature_lineage` | aucun |
| Paramétrer une méthode | les calculateurs de `tsforecast.explain.importance` | selon la méthode |

Les **importances globales** classent les variables sur un jeu de données entier. Les **importances
locales** attribuent chaque prédiction aux variables. Tout s'importe depuis `tsforecast.explain`.

![Prédire et expliquer](../assets/images/models_principle.png)

## Les deux méta-estimateurs

`FeatureImportanceRegressor` et `FeatureImportanceClassifier` prennent le même constructeur. Le
modèle enveloppé peut être un estimateur scikit-learn, un `Pipeline`, un
[`XYPipeline`](sklearn_extensions.md#pipeline-xy), un [adapter](adapters.md) ou un modèle déjà
ajusté. Ce sont des estimateurs scikit-learn ordinaires.

- Le constructeur ne fait que stocker ses arguments. `clone`, `get_params`, `GridSearchCV` et
  `cross_validate` s'appliquent sans précaution particulière.
- `predict` et `score` délèguent au modèle ajusté. `predict_proba`, `predict_log_proba` et
  `decision_function` n'existent que si le modèle enveloppé les possède.
- Les paramètres du `fit`, comme `sample_weight`, sont transmis au modèle enveloppé, y compris avec
  le routage des métadonnées.
- `X` peut être un tableau numpy. Les variables se nomment alors `x0`, `x1` et ainsi de suite.

### Ce que fait le `fit`

Le `fit` entraîne une copie du modèle et mémorise ce que les explications demanderont. Il ne calcule
aucune importance.

| Attribut | Contenu |
|----------|---------|
| `estimator_` | Copie ajustée du modèle. L'objet passé au constructeur reste intact. |
| `feature_names_in_` | Noms des colonnes de `X`, quand ce sont toutes des chaînes. |
| `n_features_in_` | Nombre de colonnes de `X`. |
| `classes_` | Classes d'un classifieur. |
| `background_` | Au plus `n_background` lignes de `X`, tirées avec `random_state`, dans leur ordre et avec leurs étiquettes. |

`background_` sert de référence à SHAP et à LIME. Une contribution mesure toujours un écart à ces
lignes. Elles viennent de l'entraînement et ne créent donc pas de fuite.

### Un modèle déjà ajusté

La convention `sklearn.frozen.FrozenEstimator` suffit. `clone` rend l'objet tel quel et son `fit` ne
fait rien. Le `fit` du méta-estimateur mémorise alors les noms et les lignes de référence, sans
réentraîner le modèle. Les fonctions du module s'appliquent aussi directement à un modèle ajusté.

### Place dans un pipeline

Le méta-estimateur est une étape finale ordinaire de `Pipeline` ou de `XYPipeline`. Les explications
portent alors sur le seul modèle qu'il enveloppe. Pour expliquer à partir des colonnes brutes, il
faut envelopper le pipeline **entier**.

## Les méthodes

| Méthode | Portée | Ce qu'elle mesure | Données demandées | Extra |
|---------|--------|-------------------|-------------------|-------|
| `native` | globale | Ce que l'estimateur final a appris | aucune | aucun |
| `permutation` | globale | La perte de score quand une variable est mélangée | `X`, `y` | aucun |
| `shap` | globale et locale | La part de chaque variable dans l'écart d'une prédiction à la valeur de base | `X`, lignes de référence | `explain-shap` |
| `lime` | locale | Les poids d'un modèle linéaire ajusté autour d'une ligne | `X`, lignes de référence | `explain-lime` |

Une méthode se désigne par son nom ou par une instance de calculateur paramétrée. Un calculateur créé
par son nom reçoit le `random_state` du prédicteur. Une instance garde le sien.

Les valeurs sont rendues brutes, sans normalisation. Les échelles des méthodes diffèrent et leurs
valeurs ne se comparent pas directement.

### Importances natives

`native` lit `feature_importances_` de l'estimateur final, ou le score d'un booster XGBoost choisi
par `importance_type`. Elle ne demande aucune donnée. Elle reflète la façon dont le modèle a été
construit sur l'entraînement, et non sa performance sur de nouvelles données. Un estimateur sans
importances, comme une régression ridge, lève une `ValueError` à l'explication.

### Importance par permutation

`permutation` mélange les valeurs d'une variable et mesure la baisse du score sur `(X, y)`. Elle
reprend `sklearn.inspection.permutation_importance` et rend la moyenne et l'écart type des
répétitions (`permutation` et `permutation_std`). Une valeur négative est conservée. Elle signale que
le mélange améliore le score, ce qui arrive pour une variable sans effet.

Le modèle reçoit `X` avec son index. Tout modèle ajusté peut donc être évalué, adapters compris. Les
lignes sans cible sont écartées, et un `y` pandas doit avoir l'index de `X`.

### SHAP

La valeur de base est la prédiction moyenne sur les lignes de référence. Les contributions d'une
ligne, ajoutées à cette valeur, redonnent sa prédiction. L'importance globale est la moyenne des
valeurs absolues des contributions.

SHAP appelle `predict` d'un régresseur et `predict_proba` d'un classifieur. L'argument `algorithm`
choisit le calcul.

| `algorithm` | Calcul |
|-------------|--------|
| `"auto"` | Exact jusqu'à dix variables, par échantillonnage au-delà. |
| `"exact"`, `"permutation"`, `"partition"` | Algorithme imposé, sur la fonction de prédiction. |
| `"tree"`, `"linear"` | Lecture directe d'un estimateur seul. Un pipeline est refusé à ces algorithmes. Un boosting ou une régression logistique sont expliqués sur leurs marges et non sur leurs probabilités. |

`SHAPLocalCalculator.compute_interactions` donne en plus les interactions d'un modèle à arbres.

### LIME

LIME tire des lignes autour de la ligne expliquée, les fait prédire et ajuste un modèle linéaire
local. Ses poids décrivent ce modèle local. Ils ne s'additionnent pas jusqu'à la prédiction. Chaque
ligne a son propre explainer, avec la même graine, si bien que son résultat ne dépend pas des autres
lignes. Une variable absente du modèle local pèse 0.

### Classification

SHAP et LIME expliquent la probabilité d'une classe. L'argument `classes` la choisit.

| `classes` | Résultat |
|-----------|----------|
| `None` | La classe prédite de chaque ligne. |
| une étiquette | Cette classe pour toutes les lignes. |
| une liste | Un bloc de colonnes par classe, en `MultiIndex` `("class", "feature")`. |

Un classifieur sans `predict_proba`, un classifieur multi-étiquettes et une régression à plusieurs
cibles sont refusés par SHAP et LIME.

## Le coût de chaque méthode

Le coût se compte en lignes prédites. `n` est le nombre de lignes évaluées ou expliquées, `f` le
nombre de variables du niveau, `b` le nombre de lignes de référence.

| Méthode | Lignes prédites | Paramètre qui agit |
|---------|-----------------|--------------------|
| `native` | aucune | |
| `permutation` | `n × (1 + f × n_repeats)` | `n_repeats`, `n_jobs` |
| `shap` exact | environ `n × 2^f × b` | `n_background` |
| `shap` par échantillonnage | environ `n × max_evals × b`, avec `max_evals = max(500, 2f + 1)` par défaut | `max_evals`, `n_background` |
| `shap` `"tree"` ou `"linear"` | aucune, le calcul lit le modèle | `n_background` |
| `lime` | `n × num_samples` (5000 par défaut) | `num_samples` |

Un encodage en indicatrices augmente `f`, donc le coût de SHAP. Sur un modèle lent à prédire, il vaut
mieux expliquer peu de lignes, réduire le fond ou choisir un algorithme qui lit le modèle.

## Preprocessing et remontée exacte

### Les niveaux d'un pipeline

Les explications se placent à un **niveau** du modèle ajusté.

| Niveau | Colonnes | Modèle expliqué |
|--------|----------|-----------------|
| `"original"` | celles de `X` | le pipeline entier |
| nom d'une étape | la sortie de l'étape | les étapes suivantes |
| `"final"` | l'entrée de l'estimateur final | l'estimateur final seul |

`step` choisit le niveau expliqué. Sa valeur par défaut est `importance_step`, puis `"final"`.
`aggregate_to` choisit le niveau de rendu, antérieur ou égal à `step`. Le nom de l'estimateur final
est refusé, puisque sa sortie est la prédiction.

Une tranche de pipeline garde sa classe, `XYPipeline` compris. Elle transforme `X` seul et ne retire
aucune ligne. `X` n'est transformé qu'une fois par appel.

![Niveaux d'un pipeline et remontée exacte](../assets/images/models_pipeline_steps.png)

### La remontée vers un niveau antérieur

La remontée suit la **filiation** des colonnes, c'est-à-dire la colonne mère de chacune. Chaque
méthode l'applique à sa façon, sans approximation.

| Méthode | Règle |
|---------|-------|
| `permutation` | La colonne du niveau de rendu est mélangée à travers la suite du pipeline. Mélanger chaque indicatrice séparément créerait des lignes impossibles. |
| `native` | Les importances des colonnes filles sont sommées. Les moyennes par coupure de XGBoost (`gain`, `cover`) sont refusées, leur somme n'ayant pas de sens. |
| `shap`, `lime` | Les contributions des colonnes filles sont sommées ligne à ligne. La valeur de base ne change pas. L'importance SHAP globale est calculée après la somme. |

### Les filiations connues

| Transformateur | Filiation |
|----------------|-----------|
| `ColumnTransformer` | colonnes de chaque branche, y compris `"passthrough"`, `"drop"` et `remainder` |
| `OneHotEncoder` | une indicatrice par catégorie, rattachée à sa colonne |
| `KBinsDiscretizer`, `SplineTransformer`, `TargetEncoder` | un bloc de sorties par colonne |
| Sélecteurs, `SimpleImputer`, `MissingIndicator` | colonnes gardées, puis indicatrices |
| Échelles, `Binarizer`, `OrdinalEncoder`, `FunctionTransformer` colonne à colonne, `DropNaNTarget`, `MaskUnpublishedTarget` | identité |
| `RollingAggregator` | chaque agrégat est rattaché à sa colonne |
| `Pipeline` et `XYPipeline` imbriqués | composition |
| ACP et autres projections, `PolynomialFeatures`, `Normalizer`, `KNNImputer`, `IterativeImputer`, transformateur inconnu | aucune, la remontée lève une `ValueError` |

Une colonne écartée par le pipeline reçoit 0. Pour une étape sans filiation, `lineage` en fournit une,
par exemple `{"pca": {"pca0": "x1", "pca1": "x2"}}`. C'est alors une hypothèse de l'utilisateur.
`feature_lineage` rend la filiation composée entre deux niveaux.

## Réutiliser une explication

Un calcul coûteux n'est fait qu'une fois.

- `get_shap_explanation` rend l'objet `shap.Explanation` d'un jeu de lignes. Passé en
  `explanation=`, il donne l'importance SHAP globale et les importances locales sans nouvel appel du
  modèle. Ses variables doivent être celles du niveau `step`.
- Le prédicteur garde l'explainer SHAP de chaque niveau et de chaque algorithme. Le cache est vidé à
  chaque `fit` et n'est pas sérialisé avec le modèle. Un `background=` donné à l'appel ne le
  réutilise pas.
- La fonction `shap_explanation` accepte un `explainer=` déjà construit.
- `get_lime_explanations` rend une `Series` d'explications LIME indexée comme `X`.

Le paquet ne trace rien. L'objet SHAP se trace avec `shap.plots`, y compris sur une tranche booléenne
qui isole une entité. Une explication LIME se trace avec `as_pyplot_figure()`. Les `DataFrame`
d'importances se tracent avec pandas.

### Formats de sortie

| Sortie | Forme |
|--------|-------|
| Importances globales | `DataFrame` indexé par `feature`, une colonne par méthode dans l'ordre demandé |
| Importances locales | dictionnaire méthode → `DataFrame` indexé comme `X`, une colonne par variable |
| `shap.Explanation` | `values` `(n, f)` ou `(n, f, k)`, `base_values`, `data`, `feature_names`, `output_names` |
| `feature_lineage` | `Series` indexée par les colonnes de `step`, qui donne leur colonne mère |

Après une remontée vers une colonne textuelle, `data` vaut `NaN` et la valeur d'origine est dans
`display_data`.

## Compatibilité et limites

![Quelle méthode pour quel modèle](../assets/images/models_compatibility.png)

### Adapters et modèles qui lisent l'index

SHAP et LIME évaluent le modèle sur des lignes fabriquées, sans index de dates. Avant tout calcul, un
appel d'essai détecte un modèle qui ne le supporte pas. Le message d'erreur propose alors la
permutation.

Un modèle dont la prédiction d'une ligne ne dépend que de ses variables et de ses étiquettes (entité,
date) déclare `predict_rowwise`. SHAP et LIME l'expliquent ligne à ligne, chaque variante gardant les
étiquettes de la ligne expliquée. La valeur de base peut alors changer d'une ligne à l'autre.
[`DartsAdapter`](adapters.md#dartsadapter) en mode `"row"` et `OnlineAggregator` le déclarent.

Les modèles qui prolongent un historique ou qui combinent des lignes entre elles ne peuvent pas le
faire. C'est le cas de darts en modes `"global"` et `"local"`, de sktime, des modèles de fondation et
de la réconciliation hiérarchique. La permutation reste calculable sur eux. Elle ne mesure que leur
dépendance aux covariables qu'ils lisent.

### Colonnes textuelles au niveau brut

SHAP et LIME demandent des colonnes numériques. Au niveau `"original"`, une colonne textuelle est
refusée. Deux voies restent ouvertes.

- Expliquer à `step="final"`, après l'encodage, puis remonter avec `aggregate_to="original"`.
- Utiliser la permutation à `step="original"`.

### Valeurs manquantes

LIME refuse les valeurs manquantes. SHAP les accepte seulement si le modèle les accepte. Sinon, il
faut les imputer dans le pipeline, avant le niveau expliqué.

### Variables corrélées

Quand deux variables portent la même information, le modèle se sert de l'une ou de l'autre et
l'importance se partage entre elles. La permutation peut les sous-estimer toutes les deux, puisque
l'une compense le mélange de l'autre. La permutation et SHAP évaluent aussi des combinaisons de
valeurs que les données ne contiennent pas. Une importance ne se lit donc pas isolément, et elle ne
dit rien d'un effet causal. Pour juger un groupe, on peut sommer les contributions SHAP locales de
ses variables avant de moyenner leur valeur absolue, ou retirer l'une d'elles et réajuster.

### Permutation sur un panel

Par défaut, la permutation mélange une variable sur tout le panel et échange des valeurs entre
entités. L'importance inclut alors les différences de niveau entre entités.
`PermutationImportanceCalculator(within_entity=True)` mélange à l'intérieur de chaque entité. Une
variable constante dans chaque entité y a une importance nulle.

### Étapes qui lisent une fenêtre de dates

Une étape comme `RollingAggregator` calcule chaque ligne à partir de ses voisines. Cela pose deux
problèmes à SHAP et à LIME.

- Les lignes de bord, dont la fenêtre déborde des données, sortent en `NaN`. Le pipeline doit les
  imputer avant le niveau expliqué.
- `background_` est un tirage de lignes, qui troue la grille de dates et fausse les fenêtres. Il faut
  un `n_background` au moins égal au nombre de lignes d'entraînement, ou un `background=` fait de
  lignes contiguës. Aucune erreur ne signale ce cas quand une imputation suit la fenêtre.

### Importances d'une validation croisée

Les importances calculées sur les plis de test de `cross_validate` varient avec la période de test.
Leur dispersion mesure leur stabilité. Un seul pli court ne suffit pas à conclure.

### Reproductibilité

SHAP par échantillonnage tire dans le générateur global de numpy. Le paquet l'ensemence avant chaque
appel puis restaure son état. Ce mécanisme n'est pas sûr entre plusieurs fils d'exécution.

## Modèles d'empilement

Pour `StackingRegressor` et `StackingClassifier`, la permutation, SHAP et LIME traitent l'ensemble
comme une boîte noire. Ils expliquent directement les colonnes de `X`, à travers les modèles de base
et le modèle final. `native` n'est pas disponible, l'empilement n'ayant pas de `feature_importances_`.

Pour savoir quel modèle de base pèse dans la combinaison, on explique le modèle final sur les
prévisions de base, par exemple avec
`global_importance(stack.final_estimator_, stack.transform(X), y)`. Les colonnes se nomment alors
`x0`, `x1` et suivent l'ordre de `transform`.

Le paquet ne combine pas ces deux lectures. Pondérer les importances de chaque modèle de base par
celles du modèle final donnerait une approximation, alors que l'explication directe est disponible.

## Dépendances optionnelles

`import tsforecast.explain` ne charge ni shap, ni lime, ni matplotlib. `native` et `permutation`
n'utilisent que scikit-learn.

| Extra | Contenu |
|-------|---------|
| `explain-shap` | shap |
| `explain-lime` | lime, qui n'est plus maintenu depuis 2020 |
| `explain-all` | les deux |

Depuis les sources, `uv pip install -e ".[explain-all]"` installe tout.

## Pour aller plus loin

- Tutoriel [Modèles explicables](../tutorials/explainable_models.md)
- Notebook `notebooks/6 - Explainable models.ipynb`, qui compare les importances à une vérité connue
- API : [FeatureImportanceRegressor](../api/explain/FeatureImportanceRegressor.md),
  [FeatureImportanceClassifier](../api/explain/FeatureImportanceClassifier.md),
  [calculateurs](../api/explain/calculators.md), [fonctions](../api/explain/functions.md)
- Modèles de prévision tiers : [concept des adapters](adapters.md)
