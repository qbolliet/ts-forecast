# Adapters de modèles tiers

## Le problème

Les éléments développés dans ce package, et notamment les crossvals d'évaluation en pseudo temps réel, s'appuient sur l'API scikit-learn afin de bénéficier de ses outils de *machine learning*. Cela suppose d'utiliser un estimateur qui apprend sur `(X, y)`
et rend **une prévision par ligne** de `X`. Plusieurs packages de prévision sur séries temporelles adoptent une autre approche :

- L'**horizon** leur appartient. C'est `fh` (sktime), `n` (darts) ou une longueur de prévision (modèles de
  fondation), compté depuis la fin de l'entraînement. Avec un `gap`, plusieurs lignes de test et des
  entités qui ne s'arrêtent pas à la même date, il faudrait le recalculer à chaque pli.
- Leurs **formats** leur sont propres (`TimeSeries` de darts, tables longues `unique_id` / `ds` de
  hierarchicalforecast, tenseurs des modèles de fondation). Leurs sorties suivent leur propre ordre.
- Ils ne s'emploient pas tels quels dans `cross_val_score`, `GridSearchCV` ou
  [`XYPipeline`](sklearn_extensions.md#pipeline-xy).

Un **adapter** enveloppe un modèle tiers dans un régresseur sklearn. Il lit les dates et les entités
dans l'index, traduit les données dans le format du package et rend les prévisions dans l'ordre des
lignes reçues.

## Vue d'ensemble

| Besoin | Classe | Package tiers | Extra |
|--------|--------|--------------|-------|
| Prévoir avec un forecaster sktime | [`SktimeAdapter`](#sktimeadapter) | sktime | `adapters-sktime` |
| Prévoir avec un modèle darts | [`DartsAdapter`](#dartsadapter) | darts | `adapters-darts` |
| Réconcilier des prévisions hiérarchiques | [`HierarchicalForecastAdapter`](#hierarchicalforecastadapter) | hierarchicalforecast | `adapters-hierarchical` |
| Prévoir avec un modèle de fondation | [`FoundationModelAdapter`](#foundationmodeladapter) | chronos-forecasting, timestral, tfc-t0 | `adapters-chronos`, `adapters-t0` (Timestral s'installe à part, depuis Git) |
| Combiner les prévisions de plusieurs modèles | [`OnlineAggregator`](#combiner-les-previsions-onlineaggregator) | aucun | aucun |

Les adapters s'importent depuis `tsforecast.adapters`, l'agrégateur depuis `tsforecast.ensemble`.

![L'horizon et ce que lit chaque modèle](../assets/images/adapters_principle.png)

## L'horizon appartient à `tsforecast`

Le jeu de données d'apprentissage suit la convention du
[tutoriel pseudo temps réel](../tutorials/pseudo_real_time_forecast.md#2-le-jeu-de-donnees-dapprentissage) :

- Une ligne est indexée par son **origine** `t`, date à laquelle la prévision est faite.
- `X` porte ce qui est connu en `t`, et `y` porte la valeur à prévoir, `y(t + h)`.
- Le splitter laisse `gap = h + d − 1` lignes entre l'entraînement et le test, où `d` est le délai de
  publication de la cible.

**Un adapter ne décale rien et n'a aucun paramètre d'horizon.** Son comportement dépend du modèle enveloppé :

- soit il apprend la cible depuis `X`, **ligne à ligne** (une régression) ;
- soit il **prolonge la série des cibles** indexées par origine. Le nombre de pas est celui qui sépare, dans
  l'index, la dernière ligne d'entraînement de l'entité de la ligne à prévoir.

Ce nombre de pas est le bon. Prenons `h = 2` et `d = 1`. À l'origine `T`, la dernière ligne
d'entraînement est `T − 3`, dont la cible `y(T − 1)` est la dernière publiée. La première ligne de test,
`T`, est à `3 = h + d` pas. C'est exactement la distance entre `y(T − 1)` et la valeur visée `y(T + 2)`. Sur
un panel, le calcul se fait entité par entité, depuis la dernière ligne d'entraînement de chacune.

Plus exactement, le décompte part de la **dernière cible observée** de l'entité, qui est sa dernière
ligne d'entraînement tant que toutes ses lignes ont une cible. La série des cibles
s'arrête avant les dernières lignes d'entraînement, et leurs `X` deviennent alors les covariables connues des premiers pas
([covariables connues sur le `gap`](#covariables-connues-sur-le-gap)).

L'absence de fuite est garantie par le splitter, ou par `MaskUnpublishedTarget`. L'adapter, lui, ne lit
jamais une cible postérieure à la dernière cible observée.

### Ce qu'un modèle lit pour prévoir une ligne

| Modèle | Lit à la prévision | Dépend du `gap` | Lignes d'entraînement | Entité inconnue |
|--------|--------------------|-----------------|------------------------|-----------------|
| darts, mode `'row'` | `X` de la ligne | non | prévues | prévue |
| sktime | selon le forecaster : `X` des lignes demandées, ou l'historique de la cible | selon le forecaster | selon le forecaster | refusée |
| darts, modes `'global'` et `'local'` | l'historique de la cible ; `X` à chaque date jusqu'à la ligne, si le modèle lit des covariables | oui | refusées | refusée |
| Modèle de fondation | l'historique de la cible ; `X` de la ligne, des lignes antérieures du test et des dernières lignes d'entraînement sans cible (covariables connues) | oui | refusées | refusée |
| Réconciliation hiérarchique | les prévisions de base de tous les nœuds à la même date (ou période) | non | prévues | selon la hiérarchie |
| Agrégation d'experts | les prévisions des experts sur la ligne, pondérées par les poids finaux | selon les experts | selon les experts | poids globaux, si les experts la prévoient |

## Le contrat commun à tous les adapters

### Paramètres, et objet tiers jamais modifié

Le constructeur ne fait que stocker ses arguments. L'objet tiers reçu (forecaster, modèle d'un autre package,
réconciliateur, experts) n'est **jamais modifié**. `fit` en ajuste une copie, rangée dans un attribut
suffixé par `_` (`forecaster_`, `model_` ou `entity_models_`, `reconciler_` et `combiner_`, `experts_`). Un modèle de
fondation chargé n'est ni un paramètre ni un attribut, car il vit dans un cache du processus. `clone`,
`get_params` et `check_is_fitted` se comportent comme pour tout estimateur scikit-learn.

| Classe | Ce que `GridSearchCV` règle |
|--------|------------------------------|
| `SktimeAdapter` | `forecaster`, `forecaster__<paramètre>` |
| `DartsAdapter` | `model`, `model__<paramètre>`, `model__model__<paramètre>` |
| `HierarchicalForecastAdapter` | `reconciler` (en entier), `model_combination` et, pour un régresseur, `model_combination__<paramètre>`, les autres paramètres du constructeur |
| `FoundationModelAdapter` | les paramètres d'inférence, `backend__<paramètre>` |
| `OnlineAggregator` | les paramètres de l'agrégation, `experts__<nom>__<paramètre>` |

### Entrées : séries et panels

- `X` est un `DataFrame`. `y` est une `Series`, ou un `DataFrame` pour plusieurs cibles (sktime, darts,
  modèles de fondation). La réconciliation et l'agrégation ne supportent qu'une cible univariée.
- L'index est un `DatetimeIndex` (série) ou un `MultiIndex` dont le **dernier niveau porte les dates**
  et les précédents les entités (dans le cas de données de panel). Des `Period` doivent d'abord être converties grâce à la méthode `to_timestamp()` de pandas.
- Les lignes viennent dans n'importe quel ordre, et les panels peuvent être déséquilibrés. Un couple
  (entité, date) répété est refusé.
- sktime, darts et les modèles de fondation exigent des dates sur une **grille régulière** commune aux
  entités (des trous restent possibles, sous les conditions de chaque adapter). La réconciliation et
  l'agrégation acceptent des dates quelconques. Des données brutes se préparent en amont, comme le décrit
  la section [Préparer une grille régulière](#preparer-une-grille-reguliere).

### Préparer une grille régulière

Une grille régulière est une suite de dates à pas constant (`MS`, `QE-DEC`, `B`, `h`...). Chaque date
d'une entité en fait partie, la même grille vaut pour toutes les entités, et une date de la grille peut
manquer (un trou). Les données brutes s'en écartent souvent. Une valeur mensuelle est datée de son jour de
publication, un pays est daté en fin de mois quand les autres le sont en début, ou une date est isolée. Un
adapter qui exige une grille refuse alors l'ajustement, avec une `ValueError` qui renvoie vers les fonctions
de `tsforecast.utils.frequency` :

| Étape | Fonction | Effet |
|-------|----------|-------|
| Diagnostiquer | `diagnose_grid(data)` | fréquence, bornes, trous et dates hors grille de chaque entité ; grille commune (`frequency`) et `is_regular` |
| Recaler | `snap_to_grid(data, "MS")` | chaque date prend l'étiquette de sa période sur la grille ; ordre des lignes et valeurs inchangés |
| Harmoniser les positions | `convert_position(data, "E", "S")` (`tsforecast.utils.position`) | dates de fin de période ramenées au début de la même période, entité par entité |
| Combler les trous | `regularize(data, freq="MS")` | lignes `NaN` sur les dates de grille absentes, si le modèle refuse les trous |

- Le recalage suit la convention d'étiquetage de `resample` de pandas. Sur une grille de début de
  période ou sans position (`MS`, `QS`, `D`, `B`, `h`), une date prend la dernière date de grille qui la
  précède. Le 17 janvier devient le 1er janvier en `MS`, et un samedi devient le vendredi en `B`. Sur une
  grille de fin de période ou hebdomadaire (`ME`, `QE`, `W-SUN`), elle prend la première qui la suit.
  Recaler sur `MS` des données datées en fin de mois harmonise aussi les positions.
- Recaler **n'agrège jamais**. Deux lignes d'une même entité dans une même période lèvent une
  `ValueError`. Des fréquences différentes entre entités (un pays trimestriel, les autres mensuels)
  relèvent d'un changement de fréquence des valeurs, par `FrequencyConverter`, `RollingAggregator` ou
  `HighFrequencyImputer`.
- La préparation se fait **avant** de construire le jeu d'apprentissage supervisé (décalages de `h` et `d`).
  Elle porte sur toutes les données, celles d'entraînement comme celles à prévoir, avec la même grille.

**Pourquoi pas une étape de pipeline.** Recaler ou régulariser change les dates des lignes, et
régulariser change leur nombre. Or `predict` doit rendre une prévision par ligne reçue, dans leur ordre.
Une étape qui ajouterait des lignes à prévoir, ou en retirerait, romprait ce contrat, et les scorers
compareraient des prévisions à des cibles d'autres dates. Une étape de `XYPipeline` peut retirer des
lignes à l'entraînement (`DropNaNTarget`), jamais à la prévision. La grille se fixe donc une fois, sur les
données brutes, et le découpage en plis travaille sur des dates déjà régulières.

### Sorties

`predict(X)` rend un `ndarray` de forme `(n,)`, ou `(n, n_cibles)`, **dans l'ordre des lignes de `X`**.
Les scorers, `cross_val_predict` et `XYPipeline` n'ont donc aucune hypothèse à faire sur l'index. `score` est par défaut
le `R²` de sklearn. Les sorties plus riches sont indexées comme `X`. Ce sont `predict_quantiles` (modèles de
fondation) et `reconcile` (réconciliation).

`cross_val_predict` refuse les découpages temporels, qui ne testent pas toutes les lignes. Des prévisions
hors échantillon se collectent dès lors pli par pli, avec
`cross_validate(..., return_estimator=True, return_indices=True)`.

Un modèle qui prévoit chaque ligne à partir de ses seules variables et de ses étiquettes (entité, date)
offre aussi **`predict_rowwise(X)`**. C'est le cas de `DartsAdapter` en mode `'row'` et d'`OnlineAggregator`. Les
étiquettes de `X` peuvent s'y répéter, car chaque ligne est prévue seule. Sur des étiquettes uniques, le
résultat est celui de `predict`, qui refuse toujours les doublons. SHAP et LIME (`tsforecast.explain`)
l'appellent pour évaluer des variantes synthétiques d'une ligne à l'étiquette de cette ligne. Les modèles
qui extrapolent un historique ou qui mélangent les lignes (réconciliation) ne l'offrent pas. La
permutation reste leur seule importance.

### Erreurs explicites

Une ligne qu'un adapter ne sait pas prévoir lève une `ValueError`. C'est le cas lorsque :

- une entité est inconnue pour un modèle local ;
- des covariables sont absentes sur le `gap` (le message renvoie vers `MaskUnpublishedTarget`) ;
- une entité d'entraînement n'a aucune cible observée ;
- une période temporelle est incomplète.

Aucune valeur n'est complétée en silence, ni par zéro ni par `NaN`.

### Dépendances optionnelles

`import tsforecast.adapters` n'importe aucun package tiers. Chacun l'est à la première utilisation de son
adapter, et son absence lève une `ImportError` qui donne la commande d'installation. `adapters-light`
réunit sktime, darts et hierarchicalforecast, sans torch. `adapters-all` y ajoute les modèles de
fondation Chronos et t0. Depuis les sources, la commande est `uv pip install -e ".[adapters-light]"`.

Timestral n'a pas d'extra, car son package est absent de PyPI et un package publié sur PyPI ne peut pas
dépendre d'un dépôt Git. Il s'installe à part, depuis son dépôt figé sur un commit, avec
`pip install "timestral @ git+https://github.com/mistralai/timestral.git@a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff"`.
Dans le dépôt de `ts-forecast`, il fait partie du groupe de dépendances `timestral`, inclus dans `notebooks`.

### Dans un pipeline

Les adapters sont des étapes finales ordinaires de `Pipeline` et de
[`XYPipeline`](sklearn_extensions.md#pipeline-xy). La grille, elle, se prépare avant le pipeline
([pourquoi](#preparer-une-grille-reguliere)). `DropNaNTarget`, qui retire à l'entraînement les
lignes sans cible, laisse des **trous** dans la grille :

| Classe | Trous d'entraînement |
|--------|----------------------|
| `SktimeAdapter` | acceptés si le forecaster gère les valeurs manquantes |
| `DartsAdapter` | acceptés en mode `'row'` (une ligne sans cible y est un trou), refusés en modes `'global'` et `'local'`, comme une cible `NaN` avant la dernière cible observée |
| `FoundationModelAdapter` | acceptés (valeurs manquantes du contexte) si le modèle les gère |
| `HierarchicalForecastAdapter` | acceptés : aucune grille exigée |
| `OnlineAggregator` | acceptés en `passthrough` ; sinon selon les experts |

Les dernières lignes sans cible d'une entité ne sont pas des trous. La section suivante les décrit.

### Covariables connues sur le `gap`

À l'origine `T`, les lignes du `gap` ont leurs covariables, mais leur cible n'est pas encore publiée. Le
`gap` du splitter les retire de l'entraînement. Un modèle qui lit `X` à chaque date jusqu'à la
prévision ne peut alors plus franchir l'écart. C'est le cas de `SARIMAX`, des modèles darts à covariables
futures et des modèles de fondation à covariables connues.

[`MaskUnpublishedTarget(gap=h + d - 1)`](sklearn_extensions.md#masquer-les-cibles-non-publiees-maskunpublishedtarget),
en première étape d'un `XYPipeline` utilisé avec un splitter sans `gap`, garde ces lignes et cache
leurs cibles à l'entraînement. Le modèle voit alors `X` jusqu'à `T − 1` et la cible jusqu'à `T − h − d`.

Les adapters lisent les **dernières lignes sans cible** d'une entité (datées après sa dernière cible
observée) comme des covariables connues :

| Classe | Dernières lignes d'entraînement sans cible |
|--------|---------------------------------------------|
| `SktimeAdapter` | retirées de l'ajustement ; leurs `X` complètent les données exogènes de `predict` si le forecaster lit `X` : `SARIMAX` franchit l'écart |
| `DartsAdapter` | mode `'row'` : retirées de l'ajustement. Modes `'global'` et `'local'` : la série des cibles s'arrête avant elles et leurs `X` couvrent l'écart ; une ligne à prévoir datée avant la dernière ligne d'entraînement reste refusée |
| `FoundationModelAdapter` | le contexte s'arrête avant elles ; en mode `'known'`, leurs `X` sont les covariables connues des premiers pas, sinon elles sont ignorées |
| `HierarchicalForecastAdapter`, `OnlineAggregator` | non concernés : ils ne prolongent pas de série de cibles, et leurs règles sur les cibles manquantes s'appliquent |

Les pas se comptent depuis la dernière cible observée. Un modèle qui lit `X` reçoit donc les covariables du `gap`.
Avec le `gap` du splitter, ces modèles signalent l'écart. `SktimeAdapter` et `DartsAdapter` lèvent
une `ValueError`. `FoundationModelAdapter` en lève une aussi si le modèle refuse les valeurs
manquantes. Sinon, il émet un avertissement et la prévision lit ces pas comme inconnus. Ces messages
renvoient vers `MaskUnpublishedTarget`
([gap du splitter ou masque](cross_validation.md#gap-du-splitter-ou-masque)).

Une entité d'entraînement sans aucune cible observée est refusée. Le mode `'row'`, qui ne lit que `X`,
l'ignore, sauf si aucune entité n'a de cible. Placée après le masque, `DropNaNTarget` retire les lignes
qu'il garde. Elle est pertinente avant l'étape d'entraînement d'un estimateur. Le
[tutoriel pseudo temps réel](../tutorials/pseudo_real_time_forecast.md#8-covariables-connues-sur-le-gap-maskunpublishedtarget)
en donne un exemple complet.

## SktimeAdapter

Cette classe est destinée à envelopper un forecaster sktime.

**`fit`** ajuste un clone du forecaster sur la cible, avec `X` comme données exogènes si le forecaster les
utilise. Un panel est passé dans le format natif de sktime. Un forecaster sans support de panel est
alors ajusté **une fois par entité**.

**`predict`** demande les **dates des lignes de `X`**, en horizon absolu. Aucun `fh` n'est à fournir.
sktime n'a qu'un horizon commun à toutes les entités. Un test incomplet (panel déséquilibré) d'un
forecaster qui lit `X` est donc prévu entité par entité. Un forecaster à support de panel natif exige alors
toutes les entités à toutes les dates.

**`GridSearchCV`** règle les paramètres du forecaster (`forecaster__<paramètre>`) ou compare des
forecasters entiers.

**Régression ou extrapolation.** `YfromX(régresseur)` applique une régression de `y` sur `X`.
`NaiveForecaster`, `ThetaForecaster` ou un lissage exponentiel ignorent `X` et prolongent la cible. Les
capacités sont lues sur les étiquettes (*tags*) du forecaster.

**Limites.**

- Les dates doivent être sur une grille régulière ([la préparer](#preparer-une-grille-reguliere)).
  Une date hors de la grille est refusée, à l'ajustement comme à la prévision.
- Les forecasters qui exigent l'horizon à l'ajustement sont refusés.
- Un forecaster qui exige `X` à toutes les dates jusqu'à la prévision (`SARIMAX`) ne franchit pas un
  `gap` absent de `X`. Il faut garder les lignes du `gap` à l'entraînement, cibles cachées
  ([covariables connues sur le `gap`](#covariables-connues-sur-le-gap)).
- Chaque entité d'entraînement a au moins une cible observée.
- Des trous d'entraînement exigent un forecaster qui gère les valeurs manquantes.
- Sur un panel, le modèle est local et une entité inconnue est refusée. Pour une régression mutualisée,
  il faut employer directement le régresseur sklearn.
- Sur un panel, sktime lit la fréquence de chaque entité sur ses dates d'entraînement, et il lui en faut au moins
  trois. Si le forecaster échoue alors qu'une entité en a moins (`NaiveForecaster`, `ThetaForecaster`...),
  `fit` ou `predict` lève une `ValueError` qui la nomme. Un forecaster qui s'en passe (`YfromX`) la prévoit.

Référence complète : [API `SktimeAdapter`](../api/adapters/SktimeAdapter.md).

## DartsAdapter

Cette classe enveloppe un modèle de prévision darts. **La configuration du modèle choisit le mode**, enregistré dans
`mode_` :

| Mode | Modèle | Ajustement | Prévision d'une ligne |
|------|--------|------------|------------------------|
| `'row'` | modèle global sans lag de cible ni de covariable passée, avec `lags_future_covariates=[0]` et un pas par passe | **mutualisé** sur les entités, une série par suite de dates consécutives, `X` en covariables futures | depuis ses seules covariables, quels que soient le `gap` et l'entité |
| `'global'` | autre modèle global (lags de cible, ensembles) | une série par entité, `X` en covariables passées ou futures selon les lags | le `k`-ième pas après la dernière cible observée de l'entité |
| `'local'` | modèle local (`NaiveDrift`, `ExponentialSmoothing`, `ARIMA`, `Theta`...) | une copie par entité, `X` en covariables futures si le modèle les accepte | idem |

**`fit`** ajuste des copies non entraînées du modèle, selon la colonne « Ajustement ». **`predict`** rend la
prévision de chaque ligne selon la dernière colonne. Les entités ne partagent jamais leurs covariables.

**`GridSearchCV`** règle `model__<paramètre>` et les paramètres de l'estimateur sklearn enveloppé
(`model__model__<paramètre>`). `set_params` reconstruit le modèle darts, si bien qu'une valeur refusée par
darts l'est dès ce moment. Un paramètre de lags peut changer le mode.

**Limites.**

- Les dates doivent être sur une grille régulière ([la préparer](#preparer-une-grille-reguliere)).
- Les classifieurs sont refusés, ainsi que les encodeurs de position en mode `'row'`.
- darts ne gère pas les valeurs manquantes de la cible. En mode `'row'`, une ligne d'entraînement sans
  cible est laissée hors de l'ajustement, et une ligne dont une cible manque quand une autre est observée
  est refusée. Les valeurs manquantes de `X` vont au modèle, qui les accepte ou non (estimateur sklearn
  qui gère les `NaN`, comme `HistGradientBoostingRegressor`).
- En modes `'global'` et `'local'`, plusieurs conditions s'ajoutent :
    - Les lignes d'entraînement sont consécutives et chacune a une cible observée jusqu'à la dernière. Les
      cibles manquantes s'imputent avant l'adapter.
    - Chaque entité a au moins une cible observée, et la prévision a lieu après l'entraînement d'une entité
      connue.
    - Si le modèle lit des covariables, il attend `X` à **chaque date** jusqu'à la prévision. Un `gap`
      absent de `X` n'est jamais comblé. Il faut utiliser le mode `'row'`, ou garder les lignes du `gap` à
      l'entraînement, cibles cachées ([covariables connues sur le `gap`](#covariables-connues-sur-le-gap)).
- Les covariables statiques ne sont pas gérées. Des indicatrices d'entité s'ajoutent à `X`.
- Les modèles torch passent par le mode `'global'` sans être testés avec l'adapter.


Référence complète : [API `DartsAdapter`](../api/adapters/DartsAdapter.md).

## HierarchicalForecastAdapter

Cet adapter est un **réconciliateur**. Il ne prévoit pas, il rend cohérentes des prévisions de base
produites en amont. `X` porte ces prévisions avec une colonne par modèle de base. `y` porte les vraies valeurs de
**tous les nœuds**, feuilles et agrégats. Les données sont au format long, avec une ligne par nœud et par
date. Le nœud est dans les niveaux d'index qui précèdent la date, comme dans le cas d'un panel. `stack_nodes` et `unstack_nodes`
convertissent depuis et vers une colonne par nœud.

### Hiérarchie et copies

`hierarchy` prend l'une de deux formes :

| Forme | Exemple | Nœuds | Noms des niveaux |
|-------|---------|-------|------------------|
| Liste de niveaux d'index | `[["country"], ["country", "region"]]` | appris à l'ajustement ; un agrégat porte `aggregate_label` (`"Total"`) sur les niveaux qu'il agrège ; structures groupées admises | `"country"`, `"country/region"` |
| Arbre `{parent: [enfants]}` sur un niveau | `{"a": ["b", "c"], "c": ["d", "e"]}` | ceux de l'arbre ; des feuilles à des profondeurs différentes sont admises | `"depth_0"`, `"depth_1"`... |
| Arbre à plusieurs décompositions | `{"a": [["b", "c"], ["d", "e", "f"]]}` | ceux de l'arbre ; le parent égale la somme de chaque liste d'enfants | `"depth_0"`, `"depth_1"`... |

Les autres niveaux d'index identifient des **copies** indépendantes de la hiérarchie, chacune réconciliée
à part avec ses propres statistiques. Une copie absente de l'ajustement n'est acceptée que si sa structure
est connue sans données (arbre, ou hiérarchie temporelle seule) et que le réconciliateur ne lit pas les
erreurs d'entraînement.

### Agrégat à plusieurs décompositions

Un agrégat se construit parfois de plusieurs manières. Le PIB s'obtient par exemple par la somme des revenus ou par l'approche « demande ». Les
feuilles des deux décompositions sont des séries distinctes. `a = b + c = d + e + f` n'est donc pas de la
forme `y = S·b` à feuilles libres. C'est une contrainte entre feuilles, `b + c − d − e − f = 0`. Une
structure groupée ne la représente pas, car ses feuilles se croisent (région × produit). Dans l'arbre, le
parent reçoit une liste de listes d'enfants, une par décomposition. Un enfant peut lui-même se
décomposer, une ou plusieurs fois. Les niveaux restent les profondeurs, et les enfants de toutes les
décompositions d'un parent forment le niveau suivant.

**Séries libres.** La matrice de sommation garde la forme qu'attend hierarchicalforecast, `S = [A; I]`.
Ses colonnes sont des séries **libres**, et toute prévision cohérente vaut `S` fois leurs valeurs. Chaque
décomposition supplémentaire rend dépendante une feuille, la dernière sous son dernier enfant
(`f = b + c − d − e`), d'où des coefficients −1 dans `A`. Ce choix n'est qu'une écriture. Lister les
décompositions dans un autre ordre donne d'autres séries libres, et les mêmes prévisions réconciliées.

**Réconciliateurs.** `MinTrace` réconcilie par projection sur les prévisions cohérentes :

`ỹ = ŷ − W C'(C W C')⁻¹ C ŷ`,

où `C` porte une ligne `parent − Σ enfants` par décomposition et `W` la covariance des erreurs de base,
estimée nœud par nœud. Le résultat ne dépend que de l'ensemble des prévisions cohérentes, pas des séries
libres qui l'engendrent.

| Réconciliateur | Accepté | Raison |
|----------------|---------|--------|
| `MinTrace` `ols`, `wls_var`, `mint_shrink`, `mint_cov` | oui | projection ci-dessus |
| `ERM(method="closed")` | oui | projecteur orthogonal sur les prévisions cohérentes, appliqué à une régression des réalisations |
| `BottomUp` (réconciliateur par défaut) | non | additionne les séries libres, qui sont un choix parmi d'autres |
| `TopDown`, `MiddleOut` | non | exigent une hiérarchie stricte |
| `MinTrace` `wls_struct` | non | pondère chaque nœud par la somme de sa ligne de `S`, nulle ou négative selon les séries libres |
| `MinTrace` `emint` | non | prend les valeurs d'entraînement des séries libres pour vraies |
| `nonnegative=True` | non | ne contraint que les séries libres : une feuille dépendante peut devenir négative |
| `ERM` `reg`, `reg_bu` | non | pénalisent la matrice de réconciliation dans les coordonnées des séries libres |

Un réconciliateur refusé lève une `ValueError` qui en donne la raison, au `fit` comme dans `reconcile` et
`diagnose`. Les intervalles `normality`, `bootstrap` et `conformal` ne dépendent pas non plus des séries
libres. `permbu` permute les échantillons des feuilles d'une hiérarchie stricte et est donc refusé.

**Écart statistique.** Les approches s'égalisent rarement dans les données publiées. On ajoute alors une
feuille d'écart à une décomposition (`[["salaires", "profits", "impots", "ecart"], [...]]`). Son
historique est l'écart observé, et sa prévision de base est produite comme celle des autres séries. Les
données d'entraînement redeviennent ainsi cohérentes. Sans elle, les prévisions réconciliées s'égalisent
quand même, et l'écart des données se reporte sur les autres séries. `y` n'est jamais exigé cohérent.

**Sorties.** `summing_matrix` rend `S` avec ses −1, une colonne par série libre. `diagnose` ajoute, pour
chaque parent à plusieurs décompositions, des lignes étiquetées par la décomposition (`"a = b + c"`). Elles
donnent les écarts `parent − Σ enfants` moyens, absolu et quadratique, avant et après la réconciliation. Les
lignes par niveau comparent chaque nœud aux séries libres qui le composent. En cross-temporel, le produit de
Kronecker `S_cs ⊗ S_te` engendre toujours les prévisions cohérentes dans les deux dimensions. Seul
`MinTrace(method="ols")` y reste admis.

### Trois modes

| Mode | Paramètres | Unité réconciliée | Contrainte à la prévision |
|------|------------|-------------------|----------------------------|
| Cross-section | `hierarchy` | chaque date | tous les nœuds à chaque date |
| Temporel | `temporal_hierarchy` | chaque période du niveau le plus agrégé | périodes complètes |
| Cross-temporel | les deux | chaque période, sur tous les nœuds à la fois | périodes complètes sur tous les nœuds |

![Les trois modes de réconciliation](../assets/images/adapters_hierarchy_modes.png)

En temporel, `temporal_hierarchy` donne le nombre de pas de la grille fine de chaque niveau
(`{"year": 12, "quarter": 3, "month": 1}`) et un niveau d'index porte le niveau de chaque ligne. Les
périodes sont **calendaires** (années civiles pour une grille mensuelle) ou calées sur `temporal_origin`.
Un agrégat est daté du premier pas qu'il couvre sur une grille de début de période, et du dernier sur une
grille de fin de période. `PeriodOutOfSampleSplit` (`tsforecast.crossvals`) découpe les données en plis
de périodes complètes, sans laisser entrer dans l'entraînement un agrégat qui chevauche le `gap` ou le
test. Seul le test doit couvrir des périodes complètes, car la réconciliation temporelle ne lit aucune ligne
d'entraînement. Retirer au `fit` les périodes incomplètes ne servirait qu'à des réconciliateurs
temporels *insample*, que l'adapter refuse.

**Lignes indexées par origine.** Les périodes agrègent les dates de l'index. Une ligne datée de son
origine `t` porte la cible `y(t + h)`. La ligne « année » d'une année d'origines somme donc des cibles
décalées de `h` pas. Pour réconcilier les périodes **des cibles**, l'adapter ne prend aucun paramètre
d'horizon. Il suffit de caler les périodes d'origines, avec

`temporal_origin` = début d'une période cible − `h` pas de la grille fine.

Avec une grille mensuelle, des années civiles de cibles et `h = 2` mois, `temporal_origin` vaut le
1ᵉʳ novembre (`pd.Timestamp("2021-01-01") - pd.DateOffset(months=2)`). Les origines de novembre à
octobre couvrent alors les cibles de janvier à décembre. `PeriodOutOfSampleSplit` reçoit le même
`temporal_origin`. Les
prévisions réconciliées sont alors celles des lignes réindexées par date cible avec le calendrier par
défaut. Indexer les lignes par date cible en amont est donc équivalent **pour la seule réconciliation**,
car le `gap` en lignes du splitter reste le même. Les adapters de prévision, eux, attendent l'index par
origine.

En cross-temporel, la matrice de sommation est le produit de Kronecker des deux hiérarchies. Une seule
passe rend les prévisions cohérentes dans les deux dimensions.

### Modèles de base

`model_combination` réduit plusieurs colonnes à une unique prévision :

| Valeur | Prévision combinée |
|--------|--------------------|
| `None` (défaut) | aucune combinaison : une seule colonne, au besoin choisie par `forecast_columns` |
| `"mean"` | moyenne des colonnes, ligne à ligne |
| `{niveau: colonne}` | un modèle de base par niveau de la hiérarchie (`hierarchy_levels_`) |
| un régresseur scikit-learn | appris sur les colonnes de prévisions de base, commun à tous les nœuds (`combiner_`) |

Un régresseur est **cloné** au `fit` (l'objet reçu n'est jamais modifié). Il est ajusté sur les colonnes de
prévisions de base des lignes d'entraînement dont la cible et ces prévisions sont finies. Les colonnes
d'intervalle et exogènes sont exclues et l'**index reste intact**. `OnlineAggregator("passthrough",
pooling="per_entity")` apprend ainsi des poids **par nœud**, car ses entités sont les niveaux d'index autres
que la date (par nœud et niveau temporel avec une hiérarchie temporelle). Un nœud d'une copie inconnue
reçoit les poids globaux. `GridSearchCV` règle le régresseur par `model_combination__<paramètre>`
(`model_combination__aggregation`). Le dictionnaire `{niveau: colonne}` n'accepte que des colonnes. Un
régresseur se passe donc seul, et des poids appris par nœud sont plus fins qu'un modèle choisi par niveau.
Les variables exogènes ne jouent aucun rôle dans la réconciliation.

Les réconciliateurs qui apprennent des erreurs d'entraînement (`MinTrace` avec `mint_shrink`, `mint_cov`
ou `wls_var`, `ERM`, `TopDown` à proportions moyennes) lisent les lignes de `fit`. Les prévisions de base
de `X` doivent alors être réalisées **hors échantillon** d'entraînement et produites pli par pli, par exemple avec les crossvals `OutOfSample` du package.

Avec un régresseur combinateur, la prévision combinée de ces lignes doit aussi être hors échantillon **du
combinateur**, car une prévision ajustée sur sa propre cible sous-estime les erreurs. `OnlineAggregator` en
`passthrough` la fournit sans ajustement supplémentaire. Chaque ligne d'entraînement y est combinée avec
les poids d'avant sa date (`weights_history_`, avec la même idéalisation que son historique quand
`h > 1`). Tout autre régresseur, `OnlineAggregator` méta-estimateur compris, est refusé dès que la
réconciliation lit les lignes d'entraînement (réconciliateur insample, intervalles `bootstrap`, `permbu`
ou `conformal`). Il faut alors combiner hors échantillon en amont et passer le résultat en colonne. Les
intervalles `normality`, qui lisent les colonnes `-lo-` / `-hi-` de `X`, sont refusés pour une
combinaison par régresseur comme pour `"mean"`, car un régresseur ne fournit pas d'intervalle de sa
prévision.

### Fonctionnement

**`fit`** construit la structure de chaque copie et conserve les lignes d'entraînement. **`predict`**
réconcilie les prévisions de base des lignes de `X` avec `reconciler` (`BottomUp()` par défaut). La
prévision d'une ligne ne dépend pas du `gap`. **`reconcile`** applique d'autres réconciliateurs à tous les
modèles, avec des intervalles si précisé. **`diagnose`** mesure la cohérence niveau par niveau (et
décomposition par décomposition). **`summing_matrix`** rend la matrice de sommation.

**`GridSearchCV`** compare des réconciliateurs entiers
(`{"reconciler": [BottomUp(), MinTrace(method="ols")]}`), car leurs paramètres ne sont pas accessibles par
`reconciler__<paramètre>`. Il compare aussi les combinaisons de modèles (`model_combination`).

**Limites.**

- Chaque date (ou période) à réconcilier exige la prévision de base, finie, de tous les nœuds. Un nœud
  inconnu est refusé.
- `TopDown` et `MiddleOut` exigent une hiérarchie stricte dont les feuilles sont au niveau le plus fin.
  Ils sont refusés sur une structure groupée, cross-temporelle comprise.
- Un agrégat à plusieurs décompositions n'admet que les réconciliateurs indépendants du choix des séries (`MinTrace` `ols`, `wls_var`, `mint_shrink`, `mint_cov`, `ERM(method="closed")`), et donc pas
  le réconciliateur `BottomUp` par défaut.
- En temporel et cross-temporel, les réconciliateurs et les intervalles qui lisent les erreurs
  d'entraînement sont refusés. hierarchicalforecast ne les implémente pas en temporel, et l'unité
  d'observation y est la période du niveau le plus agrégé. La matrice de covariance des erreurs de tous
  les nœuds temporels (17 pour une année, ses trimestres et ses mois) s'estimerait donc sur un seul vecteur
  d'erreurs par année d'entraînement. Ce n'est pas une question de fuite.
- La réconciliation garantit la cohérence, pas une erreur plus faible.
- La matrice de sommation est dense. Sa taille croît comme le produit du nombre de nœuds par le nombre
  de feuilles.

Référence complète : [API `HierarchicalForecastAdapter`](../api/adapters/HierarchicalForecastAdapter.md),
[API `stack_nodes`](../api/adapters/stack_nodes.md),
[API `unstack_nodes`](../api/adapters/unstack_nodes.md),
[API `PeriodOutOfSampleSplit`](../api/crossvals/PeriodOutOfSampleSplit.md).

## FoundationModelAdapter

Cette classe enveloppe un modèle de fondation préentraîné pour les séries temporelles.

**`fit`** n'apprend rien. Il charge le modèle et mémorise, pour chaque entité, la cible sur sa grille
jusqu'à sa dernière cible observée (les `context_length` pas les plus récents, dans la limite du
modèle), avec les colonnes de `X` si elles servent de covariables.

**`predict`** donne à une ligne située `k` pas après la dernière cible observée de son entité le
dernier pas d'une prévision de longueur `k`. Il y a **un appel du modèle par nombre de pas**. Dans un appel unique de
plusieurs pas, certains modèles laissent en effet les covariables d'un pas modifier la prévision des pas
précédents, qui liraient alors une origine postérieure.

| `covariates` | Ce que reçoit le modèle |
|--------------|--------------------------|
| `'known'` | le contexte, les dernières lignes d'entraînement sans cible, puis les lignes de `X` jusqu'à la ligne prévue ; les pas absents de l'entraînement comme de `X` (le `gap` d'un splitter) sont inconnus, avec un avertissement qui renvoie vers `MaskUnpublishedTarget` (une `ValueError` pour un modèle qui refuse les valeurs manquantes) |
| `'past'` | les covariables du contexte seulement |
| `None` | aucune covariable |
| `'auto'` (défaut) | `'known'` si le modèle l'accepte, sinon `'past'`, sinon aucune |

`predict` rend le niveau `quantile` (la médiane par défaut). `predict_quantiles` en rend plusieurs, dans
la plage apprise par le modèle.

### Backends

Il n'existe aucune interface commune entre les familles de modèles. Un **backend** traduit donc les requêtes
de l'adapter pour chacune. Il se déduit du préfixe de `model_id`.

| Backend | Modèles (`model_id`) | Covariables | Plusieurs cibles | Contexte maximal | Quantiles | Licence |
|---------|----------------------|-------------|------------------|------------------|-----------|---------|
| `chronos` (Chronos-2) | `amazon/chronos-2`, `autogluon/chronos-2-small` | passées et connues | oui | celui du modèle (8 192 pas) | plage apprise | Apache-2.0 |
| `chronos` (Chronos-Bolt) | `amazon/chronos-bolt-*` | aucune | non | celui du modèle (2 048 pas) | 0,1 à 0,9 | Apache-2.0 |
| `timestral` | `mistralai/Timestral-*` | selon le modèle chargé | oui | celui du modèle | plage apprise, interpolée par l'adapter | poids « Modified MIT » restreints |
| `t0` | `theforecastingcompany/t0-*` | passées et connues | oui | aucun | tout niveau | Apache-2.0 |
| `CallableBackend` | une fonction | déclarées | déclaré | déclaré | déclarés | celle du modèle |

La licence des poids Timestral n'accorde **aucun droit** à un utilisateur dont l'entreprise (ou
l'employeur) a dépassé 20 millions de dollars de chiffre d'affaires mensuel consolidé le mois précédent.
Elle est à vérifier avant tout usage. Les options par défaut des packages sont conservées. Timestral, par
exemple, ramène à zéro les prévisions négatives d'une cible dont le contexte n'a aucune valeur négative
(`predict_kwargs={"clip_nonnegative": False}` pour l'éviter).

`register_backend` ajoute une famille de modèles. `CallableBackend` branche une fonction sans
enregistrement. Un modèle chargé par son identifiant est partagé par les clones, les plis et les candidats
d'une recherche (`clear_model_cache` le libère). `clone` et `pickle` ne copient pas ses poids. Il est
préférable de garder `n_jobs=1`, car chaque processus chargerait sa copie.

**`GridSearchCV`** ne règle que l'inférence : `model_id`, `context_length`, `quantile`, `covariates`...

**Limites.**

- La validation croisée mesure un modèle figé. Régler `context_length` sur peu de plis surapprend ces
  plis.
- Les séries réelles d'entraînement des modèles, en particulier celles des étapes qui suivent le
  préentraînement, sont rarement détaillées. Le modèle a pu voir les séries évaluées, ou des données
  postérieures à l'origine d'un pli. La validation croisée surestime alors sa performance. Seules les
  origines postérieures à ses données d'entraînement sont strictement hors échantillon.
- Le modèle prolonge la série des cibles sans en lire les dates. Le calendrier n'entre que par des
  covariables. Son contexte s'arrête à la dernière cible observée, `gap` pas avant l'origine.
- Aucune prévision n'est possible avant la fin de l'entraînement, ni pour une entité sans historique ou sans
  cible observée. Une [grille régulière](#preparer-une-grille-reguliere) est exigée et les covariables
  doivent être numériques.
- Le coût croît avec le nombre de pas distincts du test, à raison d'un appel par pas.
- Les prévisions peuvent varier légèrement d'un périphérique, d'une version ou d'une révision des poids à
  l'autre (`backend_kwargs={"revision": ...}` fige les poids). Les quantiles ne sont pas des intervalles
  calibrés.

Référence complète : [API `FoundationModelAdapter`](../api/adapters/FoundationModelAdapter.md),
[API `CallableBackend`](../api/adapters/CallableBackend.md),
[protocole des backends](../api/adapters/backend_protocol.md),
[registre et cache des modèles](../api/adapters/backend_registry.md),
backends [Chronos](../api/adapters/ChronosBackend.md),
[Timestral](../api/adapters/TimestralBackend.md),
[t0](../api/adapters/T0Backend.md).

## Combiner les prévisions : OnlineAggregator

`OnlineAggregator` n'est pas un adapter. C'est une classe de `tsforecast.ensemble`, sans dépendance tierce, qui permet de
combiner les prévisions de plusieurs **experts**, adapters compris. La prévision d'une ligne est
`Σ w_k · x_k`, où les poids `w` sont positifs et de somme 1. Les poids s'apprennent en parcourant les lignes
d'entraînement **date après date**. Les poids courants prévoient une date, puis sa cible révélée les met
à jour selon la perte de chaque expert.

| `aggregation` | Algorithme | Particularité |
|---------------|------------|---------------|
| `'BOA'` (défaut) | *Bernstein Online Aggregation* (Wintenberger, 2017) | un taux d'apprentissage adaptatif par expert, a priori `init_weights` |
| `'MLpol'` | pondération polynomiale à taux multiples (Gaillard, Stoltz et van Erven, 2014) | sans réglage, insensible à l'échelle de `y` |

La perte est `'mse'`, `'mae'`, `'pinball'` ou fournie par `Loss`. `loss_gradient=True` compare le mélange
à la meilleure combinaison des experts, `False` au meilleur expert.

**Deux entrées** sont possibles :

- **Méta-estimateur** (`experts=[(nom, estimateur), ...]`). `fit` prévoit les lignes d'entraînement
  **hors échantillon** par des plis internes (`cv`), apprend les poids, puis réajuste chaque expert sur tout
  l'entraînement.
- **`experts="passthrough"`**. Les colonnes de `X` sont déjà des prévisions d'experts.

**`predict`** applique les poids finaux, sans jamais les mettre à jour. **`predict_rowwise`** fait de
même sur des lignes aux étiquettes répétées (un expert sans `predict_rowwise` reçoit alors les lignes sans
index). **`partial_fit`** poursuit la
séquence avec des lignes postérieures, sans réajuster les experts. Sur un panel, `pooling="global"` traite
les lignes d'une même date en un seul tour, quel que soit l'ordre des entités. `"per_entity"` apprend
aussi des poids par entité, et les poids globaux servent aux entités inconnues.

**`GridSearchCV`** règle l'agrégation (`aggregation`, `loss`, `pooling`...) et les experts
(`experts__<nom>__<paramètre>`, ou un expert entier par `experts__<nom>`).

En `passthrough`, il combine aussi les prévisions de base d'une hiérarchie avant leur réconciliation
(`model_combination` de `HierarchicalForecastAdapter`), avec des poids par nœud en `per_entity`.

**Oracles et regret.** `oracle_report()` compare l'agrégateur ajusté, sur sa séquence d'entraînement
(`fit` puis chaque `partial_fit`), à trois combinaisons **fixes** choisies **a posteriori** :

| Oracle | Poids | Visé par |
|--------|-------|----------|
| `expert` | meilleur expert seul | `loss_gradient=False` |
| `convex` | positifs, de somme 1 | `loss_gradient=True` (défaut) |
| `linear` | réels quelconques, sans constante | aucun : borne de toute combinaison fixe |

Le **regret** est la perte cumulée de l'agrégation moins celle de l'oracle, date par date. Contre l'oracle
visé, il croît moins vite que le nombre de dates. Il peut être négatif, car des poids qui varient battent
parfois une combinaison fixe. Une date compte pour un tour, et sa perte est la moyenne de ses lignes, comme
dans l'agrégation. En `per_entity`, chaque entité a ses oracles. Un oracle voit **toute** la séquence. Ce
n'est donc pas une prévision qu'on aurait pu faire en temps réel, mais un repère. La fonction `oracle_report` de
`tsforecast.ensemble` fait le même calcul sur des prévisions quelconques. Le calcul est exact pour `'mse'`
(moindres carrés) et pour `'mae'` / `'pinball'` (programme linéaire, scipy). Une perte `Loss` passe par
une optimisation numérique.

**Par entité : `pooling` ou splitter `PerEntity`.** Ces deux réglages ne répondent pas à la même
question. `pooling` décide de ce que l'agrégateur apprend sur un panel. Un splitter `PerEntity`
(`PanelOutOfSampleSplitPerEntity`) décide des lignes que voit chaque pli de la validation croisée.

| Configuration | Experts | Poids | Entité inconnue au `fit` |
|---------------|---------|-------|--------------------------|
| `pooling="global"`, splitter de panel | mutualisés (toutes les entités) | communs à toutes les entités | poids communs |
| `pooling="per_entity"`, splitter de panel | mutualisés (toutes les entités) | un jeu par entité, plus les poids globaux | poids globaux |
| splitter `PanelOutOfSampleSplitPerEntity` | locaux : chaque pli ne s'entraîne que sur l'entité testée | locaux à cette entité | sans objet dans un pli |

Avec un splitter `PerEntity`, le score mesure donc des modèles **locaux**. Le refit de `GridSearchCV`
ajuste ensuite le meilleur candidat sur **tout** le panel. Le modèle final est alors mutualisé (experts sur
toutes les entités, poids selon `pooling`), et ce n'est pas celui qui a été évalué. Pour évaluer des experts
mutualisés avec des poids propres à chaque entité, on garde un splitter de panel et `pooling="per_entity"`.

**Fuite.** Les poids finaux ne lisent que des valeurs de la colonne cible sur la période d'entraînement. Ils sont légitimes dès que le
splitter externe laisse son `gap`. L'historique des poids (`weights_history_`) suppose en revanche chaque
cible connue dès sa date, et les plis d'un `cv` entier n'ont pas de `gap`. Passer un splitter avec l'écart utilisé en production reproduit l'ancienneté des prévisions réelles.

**Coût.** Un `fit` en méta-estimateur ajuste `n_experts × (n_plis + 1)` modèles, nombre que la validation
croisée multiplie par ses plis et `GridSearchCV` par ses candidats. Pour ne régler que l'agrégation, il
suffit de passer en `passthrough` sur `oos_predictions_`.

**Limites.**
L'agrégateur ne supporte qu'une seule cible à la fois. Les cibles et prévisions doivent de plus contenir des valeurs finies (il faut donc éventuellement appliquer `DropNaNTarget` en amont). Un splitter interne
dont les périodes de test se chevauchent est refusé, ce qui arrive avec un splitter de panel sur des données trouées.
Un `cv` entier est alors préférable. Chaque expert doit pouvoir s'ajuster sur la première fenêtre interne,
même pour une entité qui commence tard.

Référence complète : [API `OnlineAggregator`](../api/ensemble/OnlineAggregator.md),
[API `Loss`](../api/ensemble/Loss.md),
[API `oracle_report`](../api/ensemble/oracle_report.md),
[API `OracleReport`](../api/ensemble/OracleReport.md).

## Quel adapter pour quel besoin

| Besoin | Choix |
|--------|-------|
| Régression de `y` sur `X`, mutualisée entre entités (sklearn, XGBoost...) | le régresseur lui-même, sans adapter |
| Modèle de régression darts sur `X`, à travers n'importe quel `gap` | `DartsAdapter`, mode `'row'` |
| Modèle qui lit `X` à chaque date jusqu'à la prévision (`SARIMAX`, darts à covariables futures, Chronos-2) | l'adapter après `MaskUnpublishedTarget`, splitter sans `gap` |
| Une régression de `y` sur `X` par entité | `SktimeAdapter(YfromX(...))` |
| Modèles statistiques par entité (dérive, lissage exponentiel, ARIMA, Theta) | `SktimeAdapter`, ou `DartsAdapter` en mode `'local'` |
| Modèle autorégressif commun aux entités (lags de la cible) | `DartsAdapter`, mode `'global'` |
| Prévoir sans entraînement, avec des quantiles | `FoundationModelAdapter` |
| Rendre cohérentes les prévisions de plusieurs niveaux d'agrégation | `HierarchicalForecastAdapter` |
| Combiner les prévisions de plusieurs modèles | `OnlineAggregator` |

## Pour aller plus loin

- Tutoriel : [Adapters de modèles tiers](../tutorials/adapters.md)
- Concepts liés : [cross-validation temporelle](cross_validation.md),
  [extensions de scikit-learn](sklearn_extensions.md), [délais de publication](publication_delays.md)
- Notebook : `notebooks/5 - Adapters.ipynb`
