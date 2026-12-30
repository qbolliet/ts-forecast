# Extensions de scikit-learn

## Le problème

scikit-learn traite les lignes d'un jeu de données comme interchangeables. Ses transformateurs
ignorent les dates et les entités. Un `Pipeline` ne transforme que `X`, et la cible arrive intacte
à l'estimateur. Une prévision sur séries temporelles ou sur panel peut demander :

- de **valider la structure temporelle** avant d'apprendre. Il faut des dates triées et sans doublon, et
  des entités groupées ;
- d'**apprendre certaines transformations entité par entité**. Un pays ne se centre pas sur la
  moyenne d'un autre, et une variation ne se calcule pas entre la dernière ligne d'un pays et la
  première du suivant ;
- de **transformer la cible avec les covariables**. Il s'agit de l'associer à un horizon de prévision, de
  retirer les lignes sans cible, de l'agréger ou de l'imputer sur une autre grille.

## Vue d'ensemble

| Besoin | Classe | Module |
|--------|--------|--------|
| Écrire un transformateur qui valide séries et panels | `PanelTimeSeriesTransformer` | `tsforecast.base` |
| Rendre une transformation réversible, ou l'inverser dans un pipeline | `ReversibleTransformerMixin`, `InverseTransformer` | `tsforecast.base` |
| Ajuster un transformateur sklearn par entité | `PanelwiseTransformer` | `tsforecast.panel` |
| Faire passer la cible par les étapes d'un pipeline | `XYPipeline`, `XYTransformerMixin`, `XYPanelTimeSeriesTransformer` | `tsforecast.xy` |
| Retirer les lignes sans cible avant l'estimateur | `DropNaNTarget` | `tsforecast.xy` |
| Cacher à l'entraînement les cibles non encore publiées | `MaskUnpublishedTarget` | `tsforecast.xy` |
| Agréger sur une période calendaire glissante | `RollingAggregator` | `tsforecast.xy` |

![Les extensions de scikit-learn](../assets/images/sklearn_extensions_overview.png)

Toutes ces classes suivent le contrat de sklearn (`fit`, `transform`, `get_params`, `set_params`,
`clone`). Elles s'utilisent dans `GridSearchCV`, `cross_validate` et avec les splitters de
[`tsforecast.crossvals`](cross_validation.md).

## Classes de base des transformateurs

### `PanelTimeSeriesTransformer`

Cette classe est une classe abstraite d'un transformateur qui accepte **une série comme un panel**. Une sous-classe écrit
`_fit(X, y)` et `_transform(X)`. Les méthodes publiques `fit` et `transform` préparent les données
avant de les lui passer.

| Disposition | Paramètres | Ce que reçoit la sous-classe |
|-------------|------------|------------------------------|
| Série indexée par des dates | — | index converti en `DatetimeIndex` |
| Panel indexé par un `MultiIndex` (entités, puis dates) | — | dernier niveau converti en dates |
| `DataFrame` plat | `time_col`, et `panel_cols` pour un panel | colonnes converties, laissées en place ; passées dans l'index sous `convert_cols_to_index=True` |

La validation est faite sur une copie, car l'entrée n'est jamais modifiée. Elle lève une `ValueError` pour :

- une entrée qui n'est pas un `DataFrame`. Une série se passe sous la forme `series.to_frame()` ;
- des étiquettes temporelles qui ne sont pas des dates. Des chaînes de dates et des `Period` (lues
  à leur premier instant) sont acceptées, mais un `RangeIndex` ou des années entières sont refusés ;
- au `transform`, des colonnes autres que celles du `fit`, ou dans un autre ordre (règle de sklearn).

Un couple (entité, date) répété, des dates non triées et des entités dont les lignes ne sont pas
contiguës lèvent aussi une `ValueError`, ou un simple avertissement sous `strict_validation=False`.
`auto_sort=True` trie une copie par entité puis par date.

Le `fit` enregistre les attributs de la convention sklearn (`is_panel_`, `n_features_in_`,
`feature_names_in_`). Les colonnes `time_col` et `panel_cols` laissées en place comptent parmi ces
colonnes et parviennent à `_fit` et `_transform`, qui doivent donc les ignorer.
`convert_cols_to_index=True` les en retire en les passant dans l'index, et enregistre dans
`conversion_metadata_` de quoi les rendre.

### `ReversibleTransformerMixin` et `InverseTransformer`

`ReversibleTransformerMixin` déclare une méthode abstraite `inverse_transform`. Une sous-classe qui ne
l'écrit pas ne s'instancie pas. Il fournit aussi `_restore_structure_if_converted`, qui rend la structure
vue au `fit`. Les `Period` d'un index de périodes sont restaurées, et les colonnes passées dans l'index
reviennent à leur position d'origine (avec un `RangeIndex` neuf).

`InverseTransformer` enveloppe un transformateur **déjà ajusté** et échange `transform` et
`inverse_transform`. Comme `sklearn.frozen.FrozenEstimator`, c'est une étape préajustée. Son
`fit` ne fait rien et `clone` rend l'enveloppe elle-même. Elle garde ainsi son ajustement dans
`Pipeline`, `cross_validate` ou `GridSearchCV`. Un `set_params` sur un « clone » modifie donc
l'original.

`TimeSeriesTransformerMixin` fournit l'extraction de l'index temporel (`_validate_time_index`) sur
laquelle s'appuient les autres classes.

## Transformations par entité : `PanelwiseTransformer`

`PanelwiseTransformer` enveloppe un transformateur sklearn, ou un pipeline, et l'ajuste
**indépendamment sur chaque entité**. Chaque entité reçoit son propre clone, ajusté sur ses seules
lignes. `transformers_` range ces clones par clé d'entité (un tuple, `('FR',)`).

![Un transformateur ajusté par entité](../assets/images/panelwise_principle.png)

Trois modes fixent le transformateur de chaque entité :

| Mode | `transformer` | Effet |
|------|---------------|-------|
| Simple | un estimateur | cloné à l'identique pour chaque entité |
| Fabrique | `Callable[[clé], estimateur]` | appelé avec la clé de chaque entité |
| `entity_kwargs` | un estimateur, et `{entité: paramètres}` | cloné, puis `set_params(**paramètres)` par entité ; `default_entity_kwargs` pour les autres |

Une fabrique l'emporte sur `entity_kwargs`, qui est alors ignoré avec un avertissement. Une clé scalaire
désigne une entité à un niveau. `'FR'` vaut donc `('FR',)`.

**Disposition de la sortie.** Le panel est lu dans un `MultiIndex` (entités, puis dates) ou dans les
colonnes `panel_cols` et `time_col` (défaut `'date'`) d'un `DataFrame` plat. Chaque clone reçoit les
lignes de son entité indexées par leurs dates, sans les colonnes d'identifiants. La sortie garde la
disposition, les étiquettes et l'ordre des lignes de l'entrée tant que chaque clone rend des lignes
de son entrée. Sinon, les entités sont mises bout à bout dans leur ordre d'apparition. Un clone qui
change le nombre de colonnes (`PCA`, `OneHotEncoder`) donne ses noms par `get_feature_names_out`.

**Entités inconnues et erreurs.** Une entité absente du `fit`, ou dont le clone échoue, suit
`error_handling`. `'raise'` (défaut) lève l'erreur (une `ValueError` pour une entité inconnue).
`'warn'` et `'ignore'` rendent ses lignes inchangées, avec ou sans avertissement. Les entités en
échec au `fit` sont listées dans `failed_entities_`.

**Autres points.** `n_jobs` parallélise l'ajustement (joblib), mais la transformation reste
séquentielle. La transformation de données vides rend une copie vide de l'entrée. `inverse_transform` inverse
chaque entité par son propre clone si le transformateur de base est réversible. Les paramètres du
transformateur enveloppé se règlent par `transformer__<paramètre>`, comme dans `GridSearchCV`.

`PublicationDelayTransformer` s'appuie sur `PanelwiseTransformer` pour appliquer des délais propres à
chaque entité. `tsforecast.panel.utils` expose les fonctions de manipulation de panels utilisées par
le package (`is_panel_data`, `get_unique_panel_entities`, `normalize_entity_key`, `get_entity_mask`,
`iter_entity_blocks`...).

## Pipeline XY

### Étapes XY et étapes ordinaires

`XYPipeline` est un remplacement direct de `sklearn.pipeline.Pipeline` qui fait passer la cible par
les **étapes XY**. Une étape est XY quand elle hérite de `XYTransformerMixin` ou de
`XYPanelTimeSeriesTransformer`, jamais en raison de sa signature. `is_xy_transformer` fait ce test. Le
pipeline lui donne la cible (`fit_transform(X, y)`, `transform(X, y)`, `inverse_transform(X, y)`)
et lit sa sortie comme la paire `(X, y)`. Une étape XY qui rend autre chose lève une `TypeError`.
Toute autre étape est traitée exactement comme par `Pipeline`. Elle reçoit `fit_transform(X, y)` à
l'entraînement et `transform(X)` sans la cible, et sa sortie devient le `X` de l'étape suivante.

![Le parcours de X et y dans un XYPipeline](../assets/images/xy_pipeline_flow.png)

Les méthodes de prédiction (`predict`, `predict_proba`, `predict_log_proba`, `decision_function`,
`score_samples`) ne prennent pas de `y`, comme celles de `Pipeline`. Une prédiction ne dépend jamais
de la cible, et compte une valeur par ligne de `X`. `score(X, y)` fait passer la cible de test par
les étapes XY, sans rien réajuster. `inverse_transform` parcourt les étapes en ordre inverse et
inverse `X` comme `y`.

### Écrire une étape XY

Pour écrire un nouveau transformateur sur `X` et `y`, il est préférable d'hériter de `XYTransformerMixin`
(avec `BaseEstimator`). La sous-classe écrit `_fit(X, y)`, `_transform(X, y=None)` et, au besoin,
`_inverse_transform(X, y=None)`, qui rendent `(X_t, y_t)` quand `y` est fourni et `X_t`
sinon. Le mixin fournit `fit`, `transform`, `fit_transform` et `inverse_transform`.
`XYPanelTimeSeriesTransformer` ajoute la validation de `PanelTimeSeriesTransformer`. C'est la base
de `RollingAggregator` et de `HighFrequencyImputer`.

Une étape XY peut distinguer deux passes. `fit_transform(X, y)` est la passe d'entraînement, et
`transform(X, y)` est la passe de prédiction et de `score`. `RollingAggregator` et `HighFrequencyImputer`
s'en servent pour ne modifier la cible qu'à l'entraînement. `fit_transform(X, y)` diffère alors de
`fit(X, y).transform(X, y)`.

### Retirer les lignes sans cible : `DropNaNTarget`

Une étape qui associe la cible à un horizon, agrège sur une fenêtre ou augmente le jeu
d'entraînement (`HighFrequencyImputer`) laisse des lignes sans cible. `DropNaNTarget`, placée juste
avant l'estimateur, les retire de `X` et de `y` quand elle reçoit la cible (`fit`, `score`) et n'en
retire aucune sans elle (`predict`). Une cible multiple perd une ligne dès qu'une de ses colonnes
manque.

Le score par défaut de `GridSearchCV` ou `cross_validate` (`scoring=None`) est `pipeline.score`, qui
retire ces lignes. Un scorer textuel (`scoring="r2"`...) compare au contraire `pipeline.predict(X_test)`
au `y_test` brut, hors du pipeline. Il reçoit les cibles manquantes, et le score du pli vaut alors NaN,
avec un avertissement de sklearn. Il ignore aussi toute transformation de la cible par une étape XY. Il
faut alors un scorer qui reproduise cette transformation (exemple dans le
[tutoriel d'imputation](../tutorials/mixed_frequency_imputation.md#7-dans-un-pipeline-une-cible-annuelle)).

### Masquer les cibles non publiées : `MaskUnpublishedTarget`

À l'origine `T` d'une prévision à l'horizon `h`, d'une cible publiée avec un délai `d`, les cibles des
`h + d − 1` dernières lignes d'entraînement ne sont pas encore publiées, alors que leurs covariables
sont connues. Le `gap` d'un splitter retire ces lignes. `MaskUnpublishedTarget(gap=h + d - 1)` les
garde et cache leurs cibles (`NaN`), à l'entraînement seulement. Le splitter passe alors à `gap=0`.

- **Coupure**. `cutoff_` est la date de la grille située `gap` pas avant la dernière date
  d'entraînement. Toute ligne postérieure perd sa cible, dans toutes les entités d'un panel. Une
  entité qui s'arrête plus tôt garde ses cibles déjà publiées. La grille (`freq_`) est détectée sur
  l'index. `gap=0` ne cache rien.
- **Deux passes**. `fit_transform(X, y)` cache les cibles, `transform(X)` rend `X` et
  `transform(X, y)` (passe de `score`) rend `(X, y)` inchangés. `X` n'est jamais modifié.
- **Première étape**. Une étape placée avant le masque lirait, à l'entraînement, les cibles qu'il
  cache. `XYPipeline` le refuse par une `ValueError` (les étapes `'passthrough'` sont admises).
- **Après le masque**. `DropNaNTarget` retire les lignes masquées avant une régression, qui retrouve
  les prévisions du splitter à `gap`. Un adapter de modèle de prévision lit au contraire ces lignes
  comme des covariables connues ([concept des adapters](adapters.md#covariables-connues-sur-le-gap)).
- **En production**. Les cibles masquées manquent déjà. La sortie égale donc l'entrée, et le même pipeline
  sert à la validation et à la production.

### Paramètres par ligne

Un paramètre d'ajustement qui compte une valeur par ligne de `X`, typiquement `sample_weight`,
**suit les lignes gardées** par les étapes XY. Derrière `DropNaNTarget`, l'estimateur reçoit les
poids de ses lignes d'entraînement. C'est vrai pour `model__sample_weight=w` comme pour un paramètre
routé par le *metadata routing*, au `fit`, au `fit_transform`, au `fit_predict` et au
`score(X, y, sample_weight=w)`. Les lignes gardées sont localisées sur l'**index** de `y`, sinon de
`X`. Il faut donc des objets pandas à index unique. Sur des tableaux numpy dont une étape XY change le
nombre de lignes, un tel paramètre est refusé par une `ValueError` plutôt que transmis désaligné.

### Sorties pandas et mise en cache

Avec `preserve_dataframe=True` (défaut), une sortie en tableau d'une entrée pandas redevient un
`DataFrame` (et la cible une `Series`) à la sortie de `fit_transform` et `transform`. Elle porte l'index
de l'appel en cours (celui de la cible rendue, une fois des lignes retirées) et les noms donnés par
`get_feature_names_out`. À l'intérieur du pipeline, comme dans `Pipeline`, une sortie en tableau
reste un tableau et l'estimateur final n'apprend pas de noms de colonnes. `pipe.set_output(transform="pandas")`
donne des sorties pandas de bout en bout.

`memory=` (un répertoire ou un `joblib.Memory`) met en cache l'ajustement des étapes
intermédiaires, étapes XY comprises. Les étapes données au pipeline sont alors clonées et restent
non ajustées. La clé de cache lit le contenu des données (valeurs, index, colonnes, types, unité des
dates comprise).

`XYPipeline` reste compatible avec `GridSearchCV`, `RandomizedSearchCV`, `cross_validate`,
`cross_val_predict` (avec un découpage en partition), le *metadata routing* (`transform_input` compris), `joblib` et `pickle`.

## Agrégation glissante : `RollingAggregator`

`RollingAggregator` remplace chaque colonne par son agrégat (`'sum'`, `'mean'`, `'min'`, `'max'`,
`'first'`, `'last'`) sur une **période calendaire glissante**, entité par entité. Sur une grille
mensuelle, `window='Q'` fait de chaque mois un **trimestre glissant**, avec trois fois plus de
lignes qu'un jeu trimestriel.

**Deux passes.** `fit_transform(X, y)` agrège `X` et `y` (`target_agg`). `transform(X, y)`
agrège `X` seul et rend `y` **inchangé**. La convention sert le cas où la cible observée est déjà un
total de période (un trimestre publié) alors que le modèle apprend sur des valeurs mensuelles, par
exemple imputées par [`HighFrequencyImputer`](mixed_frequency_imputation.md#cible-observee-moins-souvent-que-la-grille).
Seule une agrégation qui reconstruit la quantité observée la suit. Un logarithme ou un taux de
croissance de la cible s'applique aussi à la cible de test, par un `TransformedTargetRegressor`
autour de l'estimateur, jamais à l'entraînement seul.

**Sens de la fenêtre** (`alignment='auto'`). Il suit la position des dates de la grille. Une
grille de fin de période (`ME`) reçoit une fenêtre **passée** `[t-2, t]`. Une grille de début de
période (`MS`) reçoit une fenêtre **future** `[t, t+2]`. Dans les deux cas, la ligne d'ancre d'un trimestre
porte le total exact de ce trimestre. Une grille sans position (jours, semaines) demande
`alignment='past'` ou `'future'`.

![Le sens de la fenêtre](../assets/images/rolling_window_alignment.png)

**Taille de la fenêtre.** `window` est une fréquence (`'Q'`, `'Y'`, `'3M'`...) comptée en pas de la
grille de chaque entité, détectée au `fit`. La grille doit être de même base que la fenêtre ou s'y
emboîter exactement. `Y` accepte ainsi `Q`, `M` ou `SM`, `Q` accepte `M` ou `SM`, `M` accepte `SM` et `W`
accepte `D`. Les dates sont lues comme des numéros de période. Une date absente de la grille laisse donc
un trou, et la fenêtre ne glisse jamais sur une autre période.

**Fenêtres complètes seulement.** Une fenêtre à laquelle il manque une valeur (NaN, date absente,
bord des données) donne NaN. À l'entraînement, `DropNaNTarget` retire ces lignes. À la prédiction,
les premières lignes d'un jeu de test (fenêtre passée) ou ses dernières (fenêtre future) sortent en
NaN, sauf si le jeu de test commence et finit sur des bornes de période. Il faut alors découper la
validation croisée sur des périodes entières, imputer ces valeurs (`SimpleImputer`) ou choisir un
estimateur qui tolère les NaN.

**Colonnes.** `agg` accepte un dictionnaire par colonne, avec une clé `'__default__'` (somme pour un
flux, moyenne pour un taux). `suffix='_q'` garde les colonnes d'origine et ajoute les agrégats après
elles. Les colonnes `time_col` et `panel_cols` sont rendues inchangées. Toute autre colonne doit
être numérique. L'étape ne fait que l'agrégation. Une variation ou un logarithme de `X` après
agrégation s'ajoute par une étape ordinaire (`FunctionTransformer`, dans un `PanelwiseTransformer`
pour un calcul par entité).

## Délais de publication dans un pipeline

`PublicationDelayTransformer` n'est pas une étape XY, car il ne transforme que `X`. Sous
`strategy='shift'`, il réindexe `X` sur les dates de publication, en ajoute à la fin et laisse vides
les premières périodes. Dans un pipeline, `X` ne partagerait donc plus les lignes de `y`. Il s'applique
à `X` **avant** le pipeline et la validation croisée, ramené aux lignes de `y` par
`.reindex(y.index)`. Le décalage ne dépend que de la table des délais et de `prediction_date`,
jamais de la cible. L'appliquer en amont n'introduit donc aucune fuite.

`prediction_date` fixe le décalage de toute la série. La date choisie représente la position, dans
sa période, des prévisions que l'on évalue. Laissée à `'today'`, elle rend le décalage dépendant du
jour d'exécution. Le [tutoriel des délais](../tutorials/publication_delays.md#6-evaluer-un-modele-avec-delais)
en donne un exemple complet.

## Pour aller plus loin

- Tutoriel : [Extensions de scikit-learn](../tutorials/sklearn_extensions.md)
- Notebook : `notebooks/1 - Sklearn extensions.ipynb`
- Concept lié : [Imputation multi-fréquences](mixed_frequency_imputation.md#dans-un-pipeline-entraine-avec-y),
  qui place `HighFrequencyImputer` et `RollingAggregator` dans un même `XYPipeline`
- API : [transformateurs de base](../api/base/transformers.md),
  [PanelwiseTransformer](../api/panel/PanelwiseTransformer.md),
  [utilitaires panel](../api/panel/utils.md), [XYPipeline](../api/xy/XYPipeline.md),
  [XYTransformerMixin](../api/xy/XYTransformerMixin.md),
  [XYPanelTimeSeriesTransformer](../api/xy/XYPanelTimeSeriesTransformer.md),
  [DropNaNTarget](../api/xy/DropNaNTarget.md),
  [MaskUnpublishedTarget](../api/xy/MaskUnpublishedTarget.md), [RollingAggregator](../api/xy/RollingAggregator.md),
  [is_xy_transformer](../api/xy/is_xy_transformer.md)
