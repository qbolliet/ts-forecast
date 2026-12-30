# Architecture des modèles explicables `tsforecast.explain`

Ce document fixe l'état des lieux, la cible et les décisions du chantier d'intégration du module
`models` (prédicteurs à importances de variables) dans `tsforecast`, sous le nom `tsforecast.explain`
(décision du § 10). Les sessions décrites dans
`MODELS_PROMPTS.md` s'appuient sur lui. Une décision qui tranche une question ouverte (§ 9) ou qui
s'écarte de ce document s'inscrit dans le journal des décisions (§ 10).

## Sommaire

1. Objectif et principe central
2. État des lieux (au 2026-12-04)
3. Contrat sklearn du méta-estimateur
4. Calculateurs d'importance et explainers
5. Étapes de preprocessing et filiation des variables
6. Compatibilité avec les composants de `tsforecast` et les adapters
7. Dépendances et packaging
8. Tests, notebook et documentation
9. Questions ouvertes
10. Journal des décisions

---

## 1. Objectif et principe central

Le module enveloppe un estimateur quelconque (régresseur ou classifieur sklearn, `Pipeline`,
`XYPipeline`) dans un méta-estimateur qui prédit comme lui et qui calcule en plus des importances
de variables. Les importances globales classent les variables sur un jeu de données entier
(`native`, `permutation`, `shap`). Les importances locales attribuent chaque prédiction aux
variables (`shap`, `lime`).

Trois principes guident la cible.

- **Le méta-estimateur est un estimateur sklearn ordinaire.** Il passe `sklearn.base.clone`,
  `check_estimator`, `Pipeline`, `XYPipeline`, `GridSearchCV` et `cross_validate` sans traitement
  particulier. Le `fit` ne fait qu'entraîner une copie de l'estimateur et mémoriser ce que
  l'explication demandera (noms de variables, échantillon de référence).
- **Les calculs d'explication sont des fonctions de l'estimateur entraîné.** Le découpage du
  pipeline, le choix des noms de variables et la construction des explainers se font au moment de
  l'explication, à partir de `estimator_`. Ils ne dépendent pas du `fit`, ce qui rend possible
  l'explication d'un modèle déjà entraîné (`FrozenEstimator`, § 3.3).
- **Un calcul coûteux n'est fait qu'une fois.** Un explainer SHAP se construit une fois par étape et
  se réutilise. Les valeurs SHAP d'un jeu de données donnent à la fois l'importance locale,
  l'importance globale (moyenne des valeurs absolues) et les graphiques de `shap.plots`.

---

## 2. État des lieux (au 2026-12-04)

### 2.1 Branche

La branche `qb-models` compte un seul commit (`bb225cc feat(models): init from trade analysis
module`). Il ajoute 3 791 lignes dans un dossier `models/` **à la racine du dépôt**, hors de
`tsforecast/`.

| Fichier | Lignes | Contenu |
|---|---|---|
| `models/__init__.py` | 44 | Réexport des prédicteurs, des visualiseurs et du sous-paquet `importance` |
| `models/base.py` | 1 460 | `BaseFeatureImportancePredictor`, `FeatureImportanceClassifier`, `FeatureImportanceRegressor`, mapping des importances entre étapes |
| `models/graphs.py` | 1 115 | `BaseVisualizer`, `SHAPVisualizer`, `LIMEVisualizer`, `FeatureImportanceVisualizer` (supprimé, § 4.6) |
| `models/importance/protocols.py` | 231 | Protocoles `GlobalImportanceCalculator`, `LocalImportanceCalculator`, registre `ImportanceCalculatorFactory` |
| `models/importance/global_calculators.py` | 361 | `NativeImportanceCalculator`, `PermutationImportanceCalculator`, `SHAPGlobalCalculator` |
| `models/importance/local_calculators.py` | 501 | `SHAPLocalCalculator`, `LIMELocalCalculator` |
| `models/importance/utils.py` | 26 | `_normalize_and_map` |

Aucun test, aucune page de documentation et aucun notebook n'accompagnent le module.

### 2.2 Défauts constatés

Les défauts suivants ont été reproduits le 2026-12-04 avec une copie du module (logger remplacé
par `logging.getLogger`, `lime` simulé), sous scikit-learn 1.9.1, pandas 3.0.6 et shap 0.54.1.

**Intégration**

- D1. Le module se trouve à la racine (`models/`) et importe `..utils.logger._init_logger`, qui
  n'existe pas dans `tsforecast`. Le paquet ne s'importe pas.
- D2. `shap`, `lime` et `matplotlib` sont importés au chargement des modules. `lime` n'est pas
  installé dans `.venv`, `matplotlib` n'appartient qu'au groupe `dev`. L'import de
  `tsforecast.models` échouerait donc même après correction de D1.

**Contrat sklearn** (`base.py`)

- D3. `__init__` transforme ses paramètres (`str` en liste), les valide, crée un logger par
  instance et pose des attributs ajustés à `None`. `clone` échoue, donc `cross_val_score` et
  `GridSearchCV` échouent aussi. `check_estimator` relève 46 échecs sur 52 contrôles.
- D4. `get_params` est surchargé. Avant le `fit`, il lève `AttributeError` (`_estimator` absent).
  Il omet `random_state` et `log_filename`. `set_params` est lui aussi surchargé.
- D5. `fit` entraîne l'objet passé en paramètre au lieu d'une copie. `check_is_fitted(self,
  ['model'])` réussit toujours, puisque `model` est un paramètre. Un `predict` avant le `fit` ne lève
  une `NotFittedError` que par l'intermédiaire de l'estimateur interne.
- D6. `fit` lit `X.columns`. Un tableau numpy échoue, de même que l'insertion après une étape qui
  rend un tableau numpy dans un `Pipeline`.
- D7. Le classifieur n'expose pas `classes_`. `predict_proba` est exposé même quand l'estimateur
  interne n'en dispose pas.

**Calculateurs** (`importance/`)

- D8. SHAP reçoit un objet `Pipeline` quand l'étape demandée est `'original'` ou une étape
  intermédiaire. `shap.Explainer` refuse un objet non appelable (`TypeError: The passed model is
  not callable`). Il faut lui passer `predict` ou `predict_proba`.
- D9. SHAP au niveau des colonnes brutes échoue dès qu'une colonne n'est pas numérique (le masker
  soustrait des chaînes). C'est une limite à documenter, pas un défaut à corriger.
- D10. SHAP local en classification choisit la classe par `int(prediction)`. Avec des étiquettes
  textuelles ou différentes de `0..k-1`, la classe 0 est retenue en silence. Le cas binaire rend
  aussi un tableau à trois dimensions pour une forêt aléatoire.
- D11. Le sous-échantillonnage du fond SHAP utilise `np.random.choice` sans graine. Les valeurs
  SHAP se calculent deux fois quand `shap` est à la fois méthode globale et locale.
- D12. LIME rattache une condition à une variable par inclusion de chaîne (`'a' in 'lag_a <=
  0.3'`). Des noms qui se recouvrent donnent une attribution fausse. Les erreurs sont avalées dans
  une entrée `{"_error": ...}`. `explanation.as_map()` donne les indices exacts.
- D13. `_get_transformed_feature_names` reconstruit les noms d'un `ColumnTransformer` sans le
  préfixe `nom__` que rend `get_feature_names_out` (`num__x1`, `cat__cat_u`). Le rattachement par
  préfixe `f"{col}_"` est fragile. La répartition « forward » et l'équirépartition pour une ACP sont
  arbitraires.
- D14. Le type de retour dépend du nombre de méthodes (dictionnaire de flottants pour une méthode,
  dictionnaire de dictionnaires pour plusieurs).
- D15. Chaque méthode retransforme `X` dans la boucle sur les méthodes.
- D16. L'importance par permutation est tronquée à zéro puis normalisée. L'écart type des
  répétitions est perdu.

**Visualisation** (`graphs.py`)

- D17. Le waterfall SHAP pose `base_value = 0`. Les graphiques SHAP recalculent les valeurs avec
  `X_train=sample_data`. Les méthodes appellent `plt.show()` et ne rendent pas la figure, ce qui les
  rend difficiles à tester et à composer. `plt.style.use` modifie le style global de l'utilisateur.
  Ce défaut disparaît avec la suppression de `graphs.py` (§ 4.6).

**Rédaction**

- D18. Les exemples des docstrings sont des blocs ```` ```python ```` et non des doctests. Ils citent
  une classe `Classifier` et une signature `fit(X, y, column_types)` qui n'existent pas. Une
  docstring est au format numpy (`_extract_final_estimator`), certains commentaires sont en anglais.
  Les fichiers n'ont pas tous d'en-tête (`importance/utils.py`).

### 2.3 Écosystème tiers (vérifié le 2026-12-04)

| Paquet | Version | Constat |
|---|---|---|
| `shap` | 0.54.1 (2026-10-16) | Déjà dans `uv.lock` comme dépendance de `darts`. Dépendances légères (cloudpickle, slicer, tqdm, scipy). `Explanation` accepte l'indexation booléenne (tranche par entité) et l'additivité est vérifiée sur une forêt. |
| `lime` | 0.2.0.1 (2020) | Non maintenu depuis 2020. S'installe et fonctionne avec numpy 2.5.5 et scikit-learn 1.9.1 (testé dans un venv jetable). Tire `scikit-image` et `matplotlib`. |
| `matplotlib` | 3.10 | Groupe `dev` seulement. Requis par `shap.plots` dans le notebook et le tutoriel, pas par le paquet (§ 4.6). |
| scikit-learn | 1.9.1 | `sklearn.frozen.FrozenEstimator` existe : `clone` le rend tel quel et son `fit` ne fait rien. |

---

## 3. Contrat sklearn du méta-estimateur

### 3.1 Emplacement et classes

Le module devient `tsforecast/explain/`. Les classes publiques restent
`FeatureImportanceRegressor` et `FeatureImportanceClassifier`, sur la base abstraite
`BaseFeatureImportancePredictor`.

### 3.2 Constructeur

Le constructeur ne fait que stocker ses paramètres, sans conversion ni validation. Les noms suivent
les décisions du § 10 (`estimator`, méthodes désignées par nom ou par instance de calculateur) :

```python
FeatureImportanceRegressor(
    estimator,                        # estimateur, Pipeline, XYPipeline ou FrozenEstimator
    global_importance_methods="permutation",  # nom, instance de calculateur ou liste des deux
    local_importance_methods=None,
    importance_step=None,             # niveau par défaut des explications, None vaut 'final' (§ 5.1)
    n_background=100,                 # taille de l'échantillon de référence mémorisé au fit
    random_state=None,
)
```

- `get_params` et `set_params` ne sont pas surchargés. Les paramètres imbriqués
  (`estimator__alpha`) viennent de `BaseEstimator`.
- La conversion `str` → liste et la validation des noms de méthodes se font au `fit` (ou au premier
  appel d'explication), jamais dans `__init__`.
- Le logger par instance, `verbose` et `log_filename` disparaissent au profit d'un
  `logging.getLogger(__name__)` de module, comme dans `tsforecast.delays` (Q6).

### 3.3 `fit` et modèle déjà entraîné

`fit(X, y, **fit_params)` enchaîne cinq opérations.

1. Il valide les méthodes demandées.
2. Il entraîne `estimator_ = clone(estimator)`.
3. Il pose `n_features_in_` et, si `X` a des colonnes, `feature_names_in_` (noms en chaînes).
4. Il pose `classes_` pour le classifieur (lu sur `estimator_`).
5. Il mémorise `background_`, un échantillon de `X` de taille `n_background` tiré avec
   `random_state`, qui sert de référence à SHAP et à LIME.

Le découpage du pipeline et la création des calculateurs **ne se font pas au `fit`**. Ce sont des
fonctions pures de `estimator_` et de l'étape demandée, peu coûteuses, calculées au moment de
l'explication. Un explainer construit est gardé dans un cache privé, vidé à chaque `fit` et retiré
du pickle (§ 4.2).

Un estimateur n'a pas de `transform` en dernière position d'un pipeline. Déplacer ces étapes dans
un `transform` n'aurait donc pas de sens. Le cas d'un modèle déjà entraîné se règle par la
convention sklearn `FrozenEstimator` :

```python
from sklearn.frozen import FrozenEstimator
explained = FeatureImportanceRegressor(FrozenEstimator(fitted_model)).fit(X_train, y_train)
```

`clone` rend le `FrozenEstimator` tel quel et son `fit` ne fait rien. Le `fit` du méta-estimateur
ne fait alors que mémoriser les noms et l'échantillon de référence. Les fonctions d'explication
(§ 4.4) restent aussi utilisables directement sur un modèle entraîné, sans méta-estimateur.

### 3.4 Prédiction et étiquettes

- `predict`, `score` et, via `available_if`, `predict_proba`, `predict_log_proba` et
  `decision_function` délèguent à `estimator_` après `check_is_fitted(self)`.
- `__sklearn_tags__` reprend les étiquettes de l'estimateur interne (`allow_nan`, entrée
  `pairwise`, cible requise, et les étiquettes de classifieur ou de régresseur comme
  `multi_label` et `poor_score`).
- Le routage des métadonnées (`sample_weight` dans `GridSearchCV` avec routage activé) suit
  `MetaEstimatorMixin` (`get_metadata_routing`).
- `X` peut être un tableau numpy. Les noms de variables valent alors `x0, x1, ...`, comme dans
  sklearn.

### 3.5 Insertion dans un pipeline

Le méta-estimateur est une étape finale ordinaire de `Pipeline` et de `XYPipeline`. Une étape
précédente qui rend un tableau numpy ne bloque plus le `fit` (D6). Les explications par étape
s'appliquent alors à l'estimateur enveloppé, pas au pipeline extérieur. Pour expliquer à partir des
colonnes brutes, il faut envelopper le pipeline entier.

---

## 4. Calculateurs d'importance et explainers

### 4.1 Protocoles

Les calculateurs reçoivent le modèle entraîné expliqué, c'est-à-dire la partie du pipeline qui suit
le niveau d'explication (§ 5.1), et non une fonction de prédiction. Chacun construit l'appelable
dont il a besoin. SHAP et LIME appellent `predict` en régression et `predict_proba` en
classification. `native` lit les importances de l'estimateur final et la permutation calcule un
score, ce qu'une fonction seule ne permet pas (§ 10). Les arguments qui suivent `X` sont nommés
seulement.

```python
class GlobalImportanceCalculator(Protocol):
    name: str                  # colonne du résultat
    kind: str                  # 'global'
    aggregation: str | None    # 'global', 'local' ou None (§ 5.2)
    def compute(self, model, X, *, y=None, feature_names=None, explainer=None) -> pd.DataFrame: ...

class LocalImportanceCalculator(Protocol):
    name: str
    kind: str                  # 'local'
    aggregation: str | None
    def compute(self, model, X, *, background, feature_names=None, explainer=None,
                classes=None) -> pd.DataFrame: ...
```

| Calculateur | `kind` | `aggregation` | Paramètres |
|---|---|---|---|
| `NativeImportanceCalculator` | global | `'global'` | `importance_type=None` |
| `PermutationImportanceCalculator` | global | `None` | `n_repeats=10, scoring=None, n_jobs=None, random_state=None, within_entity=False` |
| `SHAPGlobalCalculator` | global | `'local'` | `algorithm='auto', max_evals=None, random_state=None` |
| `SHAPLocalCalculator` | local | `'local'` | mêmes paramètres, et la méthode `compute_interactions` |
| `LIMELocalCalculator` | local | `'local'` | `num_features=None, num_samples=5000, discretize_continuous=True, model_regressor=None, categorical_features=None, categorical_names=None, auto_detect_categorical=True, categorical_threshold=10, random_state=None` |

Le registre `ImportanceCalculatorFactory` est conservé. `get_local_calculator` ne prend plus de
`task_type`, puisque LIME déduit son mode du modèle. Une méthode se désigne par son nom (`'shap'`)
ou par une instance de calculateur paramétrée (`PermutationImportanceCalculator(n_repeats=30)`). La
validation refuse une instance dont `kind` ne correspond pas au type de méthode demandé, par une
`TypeError` (Q14). Un calculateur créé par son nom reçoit le `random_state` du méta-estimateur ou de
la fonction.

Les règles de calcul communes sont les suivantes.

- SHAP et LIME reçoivent des tableaux `float64` copiés, jamais la vue en lecture seule de pandas.
  Une colonne non numérique est refusée. Le message propose `step='final'` avec
  `aggregate_to='original'`, ou la permutation au niveau brut. Les valeurs manquantes sont
  refusées pour LIME, et pour SHAP sauf si le modèle les accepte (étiquette `allow_nan`).
- Avant SHAP et LIME, un appel d'essai de la prédiction sur une ligne du fond, sans index, détecte
  un modèle qui exige un `DataFrame` indexé. Son échec devient une `ValueError` qui nomme le
  modèle, cite `predict_rowwise`, propose `'permutation'` et chaîne l'erreur d'origine. Aucun appel
  d'essai n'a lieu avec une explication ou un explainer fourni, ni avec `algorithm='tree'` ou
  `'linear'`.
- Un régresseur qui déclare `predict_rowwise(X)` est expliqué ligne à ligne (§ 6.1). Les lignes
  synthétiques d'une ligne expliquée lui parviennent dans un `DataFrame` dont chaque ligne porte
  l'index de la ligne expliquée. L'étiquette passe par une variable de contexte posée par le
  calculateur autour de chaque ligne, que lisent aussi les explainers en cache. L'appel d'essai
  prédit deux copies d'une ligne à l'étiquette de la première ligne expliquée, dans `explain` (et
  non dans `build_explainer`, qui ne voit pas `X`), même avec un explainer fourni. SHAP appelle
  l'explainer ligne par ligne, avec la graine reposée à chaque ligne : une ligne ne dépend pas des
  autres, et la valeur de base varie d'une ligne à l'autre.
- Le fond SHAP est pris entier (`shap.maskers.Independent(fond, max_samples=len(fond))`). Sa
  taille est `n_background` dans le méta-estimateur.
- `algorithm='auto'`, `'exact'`, `'permutation'` et `'partition'` expliquent la fonction de
  prédiction. `'tree'` et `'linear'` lisent l'estimateur final seul et sont refusés quand la partie
  expliquée est un pipeline. `max_evals=None` vaut `max(500, 2·f + 1)` pour `'permutation'`, car la
  valeur par défaut de shap échoue au-delà de 249 variables.
- L'explainer `'permutation'` de shap tire ses permutations dans le générateur global de numpy.
  L'état de ce générateur est sauvegardé, ensemencé avant chaque appel puis restauré. Le résultat
  est donc reproductible, même avec un explainer en cache. Ce mécanisme n'est pas sûr entre fils
  d'exécution.
- LIME construit un explainer par ligne, ensemencé avec la même graine, pour qu'une ligne ne
  dépende pas des autres. Il lit les poids dans `as_map()` par indice de variable et propage les
  erreurs du modèle. `num_features=None` garde toutes les variables (`feature_selection='none'`).
- La permutation appelle `sklearn.inspection.permutation_importance`, qui rend la moyenne et l'écart
  type. Avec `within_entity=True`, chaque variable est permutée à l'intérieur de chaque entité d'un
  panel `(entité..., date)`. Sur une seule entité, le résultat égale celui de sklearn au bit près.
  Une variable constante dans chaque entité a alors une importance nulle.

### 4.2 Réutilisation de l'explainer

L'argument `explainer` sert sous trois formes complémentaires.

1. **Injection.** Un calculateur SHAP reçoit un explainer déjà construit (`explainer=`) et ne le
   reconstruit pas. L'utilisateur peut aussi fournir le sien (`shap.TreeExplainer(model,
   feature_perturbation='tree_path_dependent')`, qui n'a pas besoin de fond).
2. **Cache par niveau.** Le méta-estimateur construit l'explainer SHAP d'un niveau au premier
   besoin, à partir de `background_`, et le garde dans `_explainer_cache` sous la clé
   `(niveau, algorithm)`. `'final'` et le nom de l'étape correspondante partagent la même entrée.
   Un fond donné à l'appel construit un explainer hors du cache. Le cache est vidé à chaque `fit`
   et retiré du pickle (`__getstate__`).
3. **Explication réutilisable.** `get_shap_explanation` (ou la fonction `shap_explanation`) rend
   l'objet `shap.Explanation` d'un jeu de données. Passé en `explanation=` à
   `get_global_importance` et à `get_local_importance`, il donne l'importance globale (moyenne des
   valeurs absolues) et les importances locales sans nouvel appel du modèle. Les graphiques de
   `shap.plots` (beeswarm, waterfall avec la bonne valeur de base, bar) s'appliquent directement.
   Une tranche booléenne (`explanation[mask_entite]`) isole une entité d'un panel.

Garder l'explainer comme attribut ajusté public n'est pas retenu. Sa construction coûterait à chaque
pli de `cross_validate` et de `GridSearchCV`, même quand aucune explication n'est demandée.

Les explications LIME sont rendues par `get_lime_explanations` (ou la fonction
`lime_explanations`), une `Series` indexée comme `X` dont chaque valeur est une
`lime.explanation.Explanation`. Elles se tracent avec `as_pyplot_figure()`. Le calculateur ne les
garde pas, puisqu'un calculateur désigné par son nom est recréé à chaque appel (§ 10).

### 4.3 Formats de sortie

| Sortie | Forme |
|---|---|
| Global | `DataFrame` `float64` indexé par `feature` (dtype `str`, ordre des colonnes du niveau de rendu), une colonne par méthode dans l'ordre demandé (`native`, `permutation`, `permutation_std`, `shap`), quel que soit le nombre de méthodes |
| Local | `dict` méthode → `DataFrame` `float64` indexé comme `X` (index simple ou `(entité, date)`), colonnes `feature` |
| Classification avec `classes=None` | la classe prédite de chaque ligne, retrouvée par sa position dans `classes_` |
| Classification avec `classes='up'` | cette classe pour toutes les lignes |
| Classification avec `classes=[...]` | colonnes `MultiIndex` `('class', 'feature')`, un bloc par classe |
| LIME | même format que SHAP, et 0.0 pour une variable absente du substitut |
| `shap.Explanation` | `values` (n, f) ou (n, f, k), `base_values` (n,) ou (n, k), `data`, `feature_names`, `output_names` égal aux classes |
| `feature_lineage` | `Series` de dtype `str`, indexée par les colonnes de `step`, valant leur colonne mère à `aggregate_to` |

- Les importances sont rendues en valeurs brutes, sans option `normalize` (§ 10). Les importances
  par permutation négatives sont conservées, avec leur écart type.
- Le résultat local se regroupe par entité ou par date (`groupby(level=...)`).
- Un classifieur binaire à une seule marge est développé en deux colonnes opposées. Un classifieur
  sans `predict_proba`, une régression à plusieurs sorties et un classifieur multi-étiquettes sont
  refusés pour SHAP et LIME.
- Une explication remontée vers une colonne textuelle porte `NaN` dans `data` et la valeur brute
  dans `display_data`.

### 4.4 Fonctions sur un modèle entraîné

Le cœur de calcul vit dans `tsforecast/explain/functions.py`. Il s'utilise sans méta-estimateur, sur
tout modèle entraîné.

```python
global_importance(model, X=None, y=None, *, methods='permutation', step='final', aggregate_to=None,
                  lineage=None, background=None, explanation=None, random_state=None) -> pd.DataFrame
local_importance(model, X, background, *, methods='shap', step='final', aggregate_to=None,
                 lineage=None, classes=None, explanation=None, random_state=None) -> dict[str, pd.DataFrame]
shap_explanation(model, X, background, *, step='final', aggregate_to=None, lineage=None,
                 algorithm='auto', max_evals=None, explainer=None, random_state=None) -> shap.Explanation
lime_explanations(model, X, background, *, step='final', classes=None, calculator=None,
                  random_state=None) -> pd.Series
feature_lineage(model, *, step='final', aggregate_to='original', lineage=None) -> pd.Series
```

Les méthodes du méta-estimateur appellent ces fonctions avec `estimator_`, les méthodes
configurées, `background_` et `random_state`.

```python
get_global_importance(X=None, y=None, *, step=None, aggregate_to=None, lineage=None, explanation=None)
get_local_importance(X, *, step=None, aggregate_to=None, lineage=None, background=None, classes=None,
                     explanation=None)
get_shap_explanation(X, *, step=None, aggregate_to=None, lineage=None, background=None)
get_lime_explanations(X, *, step=None, background=None, classes=None)
```

- `step=None` reprend `importance_step`, et `importance_step=None` vaut `'final'` (Q13).
- Les réglages SHAP du méta-estimateur sont ceux du premier calculateur SHAP local configuré, à
  défaut du premier calculateur SHAP global, à défaut les valeurs par défaut.
- `X` est transformé une fois par appel. Les lignes sans cible sont écartées de la permutation, et
  un `y` pandas doit avoir l'index de `X`.
- SHAP exige un fond quand ni explainer ni explication n'est fourni. Il n'y a pas de repli sur
  `X`, dont le coût serait n × 2^f × n_fond.

### 4.5 Corrections apportées

La session 3 corrige D8 (fonction de prédiction appelable), D10 (classe par position dans
`classes_`), D11 (fond tiré avec graine, explainer réutilisé, aucun calcul SHAP répété entre global
et local), D12 (indices de `as_map()`, erreurs propagées), D13 (filiation exacte, § 5.2), D14 (types
de retour stables), D15 (une transformation de `X` par appel) et D16 (signe et écart type
conservés).

### 4.6 Visualisation

Le paquet ne contient aucune fonction ni classe de visualisation. `graphs.py` est supprimé, avec
`BaseVisualizer`, `SHAPVisualizer`, `LIMEVisualizer` et `FeatureImportanceVisualizer`. Les sorties
du § 4.3 se tracent avec les outils existants, ce que montrent le notebook et le tutoriel.

- Les `DataFrame` d'importances se tracent avec pandas (`DataFrame.plot.barh`) ou matplotlib.
- L'`Explanation` SHAP rendue se trace avec `shap.plots` (beeswarm, waterfall, bar, scatter,
  heatmap), avec la bonne valeur de base, et une tranche d'entité se trace de la même façon.
  `tests/integration/explain/test_shap_plots.py` le vérifie avec le backend `Agg`.
- Une explication LIME rendue par `get_lime_explanations` se trace avec `as_pyplot_figure()`.

Le paquet ne dépend donc pas de `matplotlib`.

---

## 5. Étapes de preprocessing et filiation des variables

Le module privé `tsforecast/explain/_pipeline_steps.py` porte le découpage, la filiation et la
remontée.

### 5.1 Niveaux d'un pipeline

Un niveau désigne une position dans `estimator_`.

- `'original'` désigne les colonnes de `X`. Le modèle expliqué est le pipeline entier.
- `'final'` désigne l'entrée de l'estimateur final. Le modèle expliqué est l'estimateur final seul.
- Le nom d'une étape désigne sa sortie. Le modèle expliqué est la tranche des étapes suivantes.

Le nom de l'estimateur final est refusé, puisque sa sortie est la prédiction. Une étape nommée
`'final'` ou `'original'` lève une `ValueError` quand ce nom est demandé. Le découpage passe par
l'indexation de `Pipeline`, qui conserve la classe (`XYPipeline` compris). Une tranche transforme
`X` seul, sans cible, et ne retire donc aucune ligne. Un `FrozenEstimator` est désenveloppé.

Les noms d'un niveau viennent de `get_feature_names_out()` de la tranche, à défaut de
`feature_names_in_` de l'étape suivante, à défaut de `x0, x1, ...`. La sortie d'une tranche est
densifiée quand elle est creuse et indexée comme `X`. Une sortie aux lignes réordonnées est remise
dans l'ordre de `X`. Une tranche qui change les lignes est refusée. Quand le rendu et l'explication
visent deux niveaux, `X` traverse les deux tranches enchaînées, une seule fois.

### 5.2 Remontée vers un niveau antérieur

`aggregate_to` donne le niveau de rendu, antérieur ou égal à `step` (par défaut `step`). Chaque
méthode l'atteint exactement, selon son attribut `aggregation`.

- Avec `aggregation=None` (permutation), l'importance se calcule directement au niveau de rendu,
  en permutant ses colonnes à travers la suite du pipeline. Permuter chaque indicatrice
  indépendamment créerait des lignes impossibles.
- Avec `aggregation='global'` (native), les importances de l'estimateur final se somment sur les
  colonnes filles. Les moyennes par coupure de XGBoost (`gain`, `cover`, et le défaut `None`) sont
  refusées, puisque leur somme n'a pas de sens. `total_gain`, `total_cover` et `weight` sont
  acceptés.
- Avec `aggregation='local'` (SHAP, LIME), les valeurs locales se somment sur les colonnes filles,
  ce qui est exact par additivité. La valeur de base SHAP ne change pas. L'importance SHAP globale
  est la moyenne des valeurs absolues des valeurs sommées. Sommer les moyennes des filles serait
  faux.

La filiation d'une étape donne, pour chaque colonne de sortie, la position de sa colonne mère. Elle
est toujours contrôlée contre `len(get_feature_names_out())`. Les filiations des étapes se
composent, et la somme passe par une matrice d'appartenance. Une colonne mère sans fille, écartée
par `'drop'`, reçoit 0.0. Des noms en double au niveau de rendu sont refusés.

| Transformateur | Filiation |
|---|---|
| `ColumnTransformer` | `output_indices_` et colonnes d'entrée résolues au fit, `'passthrough'`, `'drop'`, `remainder` |
| `OneHotEncoder` | `categories_`, sans la catégorie écartée (`drop_idx_`), catégories rares regroupées (`infrequent_categories_`) |
| `KBinsDiscretizer` (`'onehot'`), `SplineTransformer`, `TargetEncoder` | un bloc de sorties consécutives par colonne |
| Sélecteurs (`SelectorMixin`), `MissingIndicator`, `SimpleImputer` | colonnes gardées, puis indicatrices |
| `StandardScaler` et autres échelles, `Binarizer`, `OrdinalEncoder`, `FunctionTransformer` un à un, `DropNaNTarget`, `MaskUnpublishedTarget`, `'passthrough'` | identité |
| `RollingAggregator` | colonnes agrégées, puis agrégats suffixés rattachés à leur colonne |
| `Pipeline` et `XYPipeline` imbriqués | composition |
| ACP et autres projections, `PolynomialFeatures`, `Normalizer`, `KNNImputer`, `IterativeImputer`, transformateur inconnu | `ValueError`, sauf filiation fournie |

`lineage={'pca': {'pca0': 'x1', 'pca1': 'x2'}}` fournit la filiation d'une étape par son nom.
Chaque sortie de l'étape doit avoir une entrée connue. C'est la seule voie pour une ACP ou
`PolynomialFeatures`. `feature_lineage(model, step=..., aggregate_to=...)` rend la filiation
composée. La répartition « forward » a disparu (Q3).

---

## 6. Compatibilité avec les composants de `tsforecast` et les adapters

### 6.1 Obstacles au support de tout estimateur au format sklearn

| Obstacle | Cause | Traitement |
|---|---|---|
| `clone` impossible | D3, D4 | Constructeur conforme (§ 3.2) |
| Paramètre modifié par le `fit` | D5 | `estimator_ = clone(estimator)` |
| Entrée numpy | D6 | Noms `x0, x1, ...` |
| Prédiction dépendant de l'index | SHAP et LIME appellent la prédiction sur des tableaux numpy de lignes synthétiques, sans index de dates | Appel d'essai avant SHAP et LIME, refus avec un message qui propose la permutation (§ 4.1) |
| Prédiction d'une ligne fonction de ses seules variables et étiquettes | Le modèle lit l'entité ou la date de la ligne (poids par entité, encodeurs de calendrier), et `predict` refuse les étiquettes répétées des lignes synthétiques | Protocole `predict_rowwise(X)`, distinct de `predict` : étiquettes répétées admises, chaque ligne prédite seule, égal à `predict` sur des étiquettes uniques. SHAP et LIME expliquent `f_i(x)`, prédiction de `x` à l'étiquette de la ligne `i` (§ 4.1) |
| Prédiction non ligne à ligne | Un modèle qui extrapole un historique (darts `'local'`/`'global'`, sktime sans covariables) ou qui réconcilie des lignes entre elles ne prédit pas chaque ligne à partir de ses seules variables | SHAP et LIME sans objet. La permutation reste calculable mais ne mesure que la dépendance aux covariables lues |
| Étapes XY dans l'estimateur enveloppé | `Pipeline(steps[:-1])` perd la logique de `XYPipeline` | Découpage par indexation (§ 5.1) |
| Colonnes non numériques au niveau brut | Masker SHAP (D9) | Refus explicite. SHAP à `step='final'` avec `aggregate_to='original'`, ou permutation au niveau brut |

### 6.2 Matrice de compatibilité (confirmée par les tests des sessions 2 et 3)

| Modèle enveloppé | `native` | `permutation` | `shap` | `lime` |
|---|---|---|---|---|
| Estimateur sklearn ou xgboost | si `feature_importances_` | oui | oui | oui |
| `Pipeline` à colonnes numériques | si l'estimateur final l'a | oui, à toute étape | oui, à toute étape | oui |
| `Pipeline` avec colonnes textuelles | idem, remontée par somme | oui, à toute étape | après l'encodage, puis remontée | après l'encodage, puis remontée |
| `XYPipeline` (`DropNaNTarget`, `RollingAggregator`, ...) | idem | oui | après les étapes XY, sur des lignes sans NaN (voir ci-dessous) | après les étapes XY, sur des lignes sans NaN (voir ci-dessous) |
| `DartsAdapter` en mode `'row'`, `OnlineAggregator` (`predict_rowwise`) | non | oui (`permutation_importance` garde l'index d'un `DataFrame`) | oui, ligne à ligne | oui, ligne à ligne |
| Autres adapters (darts `'global'`/`'local'`, sktime, hierarchicalforecast, fondation) | non | oui | non, refus clair | non, refus clair |

Ce que les tests confirment (`tests/unit/explain/`, `tests/integration/explain/`) :

- **Estimateur sklearn** : `native` sur une forêt et sur XGBoost, `permutation` égale à celle de
  sklearn, SHAP exact d'une régression linéaire (algorithmes `'auto'`, `'permutation'`,
  `'linear'`), SHAP multiclasse égal à une valeur de Shapley calculée par force brute, SHAP d'une
  forêt (`'tree'`), LIME linéaire aux poids exacts. `native` indisponible (ridge) lève une
  `ValueError` à l'explication.
- **`Pipeline` numérique** : `permutation` à une étape nommée et à l'entrée de l'estimateur final,
  SHAP à une étape nommée.
- **`Pipeline` avec une colonne textuelle** : `permutation` à l'étape `'original'` égale à celle de
  sklearn sur le pipeline entier, `native`, SHAP et LIME remontés par somme vers les colonnes
  d'origine (forme close pour SHAP, additivité conservée), SHAP refusé au niveau `'original'`.
- **`XYPipeline` avec `DropNaNTarget`** : `permutation` à l'entrée de l'estimateur final, à l'étape
  `'drop'` et à l'étape `'original'`. La tranche reste un `XYPipeline` et transforme `X` seul sans
  retirer de ligne.
- **`XYPipeline` après les étapes XY**, sur une série et sur un panel. SHAP donne la forme close d'un
  modèle linéaire (`β · (z − moyenne du fond)`), additive jusqu'à la prédiction du pipeline entier
  (`aggregate_to='original'` compris, filiation identité), et LIME les poids exacts `β` fois l'écart type
  du fond. Les importances gardent l'index `(entité, date)` de `X`. Une colonne textuelle est refusée au
  niveau `'original'` et expliquée à `'final'` avec `aggregate_to='original'`. Deux limites sont
  établies pour `RollingAggregator`. Les lignes de bord, dont la fenêtre déborde des données, sortent en
  NaN, et SHAP (modèle qui refuse les NaN) comme LIME les refusent : le pipeline doit les imputer avant
  l'étape expliquée. Un fond tiré (`n_background` inférieur au nombre de lignes) troue la grille, donc
  les fenêtres : `n_background` doit couvrir toutes les lignes, ou `background=` donner des lignes
  contiguës.
- **Adapters** : `DartsAdapter` en mode `'row'`. `permutation` fonctionne sur une série et sur un
  panel, et `cross_val_score` à travers l'enveloppe donne les scores de l'adapter seul. Ses valeurs
  SHAP égalent celles de la régression sklearn qu'il est (`β · (x − moyenne du fond)`), et ses
  poids LIME exacts valent `β` fois l'écart type du fond, indexés `(entité, date)`. Un modèle darts
  sur des covariables décalées (mode `'global'`) et le double `LastValueAdapter` sont refusés avant
  tout calcul, avec un message qui propose `'permutation'`. Le double `RowRegressorAdapter` vérifie
  le refus sans darts, et `RowwiseRegressorAdapter` le protocole.
- **`OnlineAggregator`** sur un panel. En mode `'passthrough'`, la valeur SHAP d'un expert vaut le
  poids de l'entité fois l'écart à la moyenne du fond, avec une valeur de base par entité en
  `pooling='per_entity'`. En mode méta à experts linéaires, la valeur d'une covariable vaut
  `Σ_k w_k · β_kj · (x_j − moyenne)`. Un expert qui lit les dates sans déclarer `predict_rowwise`
  fait refuser l'agrégateur. Les autres adapters ne sont pas testés, mais l'appel d'essai les
  traite de la même façon.

### 6.3 Séries temporelles et panels

- Les importances locales gardent l'index `(entité, date)`. Elles se tracent dans le temps pour
  une entité et se résument par entité.
- L'échantillon de référence vient des données d'entraînement. Il ne crée pas de fuite, puisqu'il ne
  sert que de distribution de référence.
- L'importance sur les plis de test d'une validation croisée temporelle se calcule à partir de
  `cross_validate(..., return_estimator=True, return_indices=True)`. La dispersion entre plis
  mesure la stabilité des importances.
- Permuter une variable sur tout le panel mélange les entités. Le calculateur par permutation
  propose donc aussi une permutation intra-entité, qui permute chaque variable à l'intérieur de
  chaque entité (`within_entity=True`, § 4.1). Une variable constante dans chaque entité y a une
  importance nulle.

---

## 7. Dépendances et packaging

Les méthodes `native` et `permutation` n'utilisent que scikit-learn et restent disponibles sans
extra. Les autres s'importent à l'usage, via un `import_optional` partagé qui nomme l'extra à
installer. Ce helper vit dans `tsforecast/utils/_optional.py`, partagé par `adapters` et `explain`,
pour que `explain` ne dépende pas des internes d'`adapters`.

| Extra | Contenu | Raison |
|---|---|---|
| `explain-shap` | `shap>=0.54.1,<1` | Maintenu, léger, déjà résolu par `darts` |
| `explain-lime` | `lime>=0.2.0.1,<0.3` | Isolé : non maintenu depuis 2020, tire `scikit-image` |
| `explain-all` | les deux précédents | Installation complète |

Aucun extra ne fournit `matplotlib`, puisque le paquet ne trace rien (§ 4.6). Le groupe
`notebooks` inclut `ts-forecast[explain-all]`, et `matplotlib` y vient déjà du groupe `dev`. Les doctests d'un module qui exige un
extra ne sont collectés que si l'extra est installé, comme pour les adapters.

---

## 8. Tests, notebook et documentation

### 8.1 Tests

Les tests unitaires reproduisent `tsforecast/explain/` dans `tests/unit/explain/`.

- `test_base.py` (ou paquet `base/` au-delà de 1 200 lignes) couvre le contrat sklearn
  (`parametrize_with_checks` sur les deux classes), `clone`, `FrozenEstimator`, numpy et pandas,
  `classes_` textuelles, `available_if`, le routage de `sample_weight`, les méthodes
  d'explication, `aggregate_to`, le cache des explainers par niveau et le pickle.
- `test__pipeline_steps.py` (module privé de filiation) couvre les niveaux, les noms, la
  transformation de `X`, la filiation de chaque transformateur, le refus de l'ACP et de
  `PolynomialFeatures`, la filiation fournie et la remontée.
- `test_functions.py` couvre les cinq fonctions publiques, avec les valeurs d'or de la remontée, la
  résolution des dates (`with_datetime_resolution`) et la réutilisation d'une explication sans
  appel du modèle.
- Le paquet `importance/` (`test_protocols.py`, `test_utils.py`, `test_global_calculators.py`,
  `test_local_calculators.py`) vérifie des valeurs d'or sur un modèle linéaire (SHAP exact,
  permutation égale à sklearn, LIME), la classe expliquée en multiclasse, des noms de variables qui
  se recouvrent pour LIME, la permutation intra-entité et la graine.
- `test_init.py` vérifie les exports et les extras.

`tests/integration/explain/` enchaîne le module avec `Pipeline`, `XYPipeline`, `GridSearchCV`,
`cross_validate` (`TSOutOfSampleSplit`, `PanelOutOfSampleSplit`) et les adapters (permutation
acceptée, SHAP et LIME ligne à ligne sur darts `'row'` et `OnlineAggregator`, refusés sur les
modèles qui extrapolent un historique, dans `test_adapters.py`). `test_shap_plots.py` vérifie qu'une
`Explanation` rendue se trace avec `shap.plots` (backend `Agg`), sans qu'aucun graphique ne fasse
partie du paquet. Le seuil de couverture de 90 % s'applique à `tsforecast/explain`.

Les tests de SHAP et de LIME ne s'exécutent qu'avec les extras (`importorskip`). Le job de couverture
et un job dédié de l'intégration continue installent donc `explain-all` (session 7), à la manière du
job des adapters. Ce job lance aussi les doctests de `tsforecast/explain` et le test d'import sans
extra. `tests/{unit,integration}/explain/` teste de plus SHAP et LIME après des étapes XY
(`DropNaNTarget`, `RollingAggregator`), sur une série et sur un panel (session 4), dans
`test_functions.py`, `test__pipeline_steps.py` et `test_workflows.py`.

### 8.2 Notebook `6 - Explainable models.ipynb`

Même canevas que `5 - Adapters.ipynb`, concis. Les données synthétiques ont des moteurs connus, ce
qui permet de vérifier que les importances retrouvent la vérité. Les graphiques sont construits dans
le notebook avec pandas, matplotlib et `shap.plots`, puisque le paquet n'en fournit aucun.

1. Données : une série temporelle et un panel de quelques entités, avec une variable forte et
   linéaire, une variable non linéaire, une variable de bruit et un mois catégoriel.
2. Régresseur : importances globales `native`, `permutation` et `shap`, comparées à la vérité.
3. Preprocessing : importances à l'étape finale et aux colonnes d'origine, refus d'une ACP.
4. Importances locales : `Explanation` SHAP, waterfall, beeswarm, contributions dans le temps
   pour une entité, résumé par entité.
5. Classifieur : étiquettes textuelles (hausse / baisse), `predict_proba`, SHAP par classe, LIME.
6. Intégration sklearn : `cross_validate` temporel et importances par pli, `GridSearchCV`,
   `XYPipeline`, modèle déjà entraîné avec `FrozenEstimator`.
7. Limites : adapters, variables corrélées, coût des méthodes.

### 8.3 Documentation

- `docs/concepts/explainable_models.md` et `docs/tutorials/explainable_models.md`, sur le modèle des
  pages existantes (tableaux d'arguments encadrés par `doc-args`).
- `docs/api/explain/` : une page par classe publique et une page pour les calculateurs.
- Schémas draw.io (sources `docs/assets/drawio/`, PNG `docs/assets/images/`, pages de 760 px,
  texte de 14 à 15 px, export en échelle 2) :
  - `models_principle` : le méta-estimateur, ce que mémorise le `fit`, les méthodes et les données
    que chacune demande, la réutilisation d'une `Explanation`.
  - `models_pipeline_steps` : le découpage à une étape et la remontée exacte vers les colonnes
    d'origine, avec le refus d'une ACP.
  - `models_compatibility` : quelle méthode pour quel modèle, avec les limites (adapters, colonnes
    textuelles, variables corrélées).
- Navigation `mkdocs.yml`, `CLAUDE.md` (arborescence, section du module, objectifs), `README.md`.

---

## 9. Questions ouvertes

Les questions Q1 à Q12 ont été tranchées en session 1, le 2026-12-04. Le détail des décisions et
leurs conséquences sont dans le § 10. Q13 et Q14 viennent de la session 2 et ont été tranchées en
session 3, le 2026-12-06. Q15 vient de la session 4 et reste ouverte.

| # | Question | Décision |
|---|---|---|
| Q1 | ~~Renommer le paramètre `model` en `estimator` ?~~ | Tranchée : oui (§ 10) |
| Q2 | ~~Sorties pandas à type stable plutôt que dictionnaires ?~~ | Tranchée : oui (§ 10) |
| Q3 | ~~Remontée par filiation exacte et refus des transformateurs qui mélangent, suppression de la répartition « forward » ?~~ | Tranchée : oui (§ 10) |
| Q4 | ~~Valeurs brutes par défaut et `normalize=True` en option ?~~ | Tranchée : valeurs brutes, sans option `normalize` (§ 10) |
| Q5 | ~~Visualisation dans le paquet ?~~ | Tranchée : aucune (§ 10) |
| Q6 | ~~Supprimer `verbose`, `log_filename` et le logger par instance ?~~ | Tranchée : oui, logger de module sans handler (§ 10) |
| Q7 | ~~Nom du sous-paquet : `tsforecast.models` ou `tsforecast.explain` ?~~ | Tranchée : `tsforecast.explain` (§ 10) |
| Q8 | ~~Extras `models-shap`, `models-lime`, `models-all` ?~~ | Tranchée : oui, nommés `explain-shap`, `explain-lime`, `explain-all` (§ 10) |
| Q9 | ~~Modèle déjà entraîné par `FrozenEstimator` plutôt qu'un paramètre `prefit` ?~~ | Tranchée : `FrozenEstimator` (§ 10) |
| Q10 | ~~Méthodes désignées par nom ou par instance de calculateur ?~~ | Tranchée : les deux (§ 10) |
| Q11 | ~~Conserver `compute_interactions` (interactions SHAP, modèles à arbres) ?~~ | Tranchée : oui, méthode du calculateur SHAP local (§ 10) |
| Q12 | ~~Permutation intra-entité pour les panels ?~~ | Tranchée : dans le périmètre, en session 3 (§ 10) |
| Q13 | ~~Valeur dédiée pour viser l'entrée de l'estimateur final quand `importance_step` est fixé ?~~ | Tranchée : nom réservé `'final'` (§ 10) |
| Q14 | ~~Attribut qui déclare le type d'un calculateur ?~~ | Tranchée : attribut de classe `kind` (§ 10) |
| Q15 | Le fond d'un prédicteur doit-il rester contigu (dernières lignes, ou toutes) quand une étape XY lit des fenêtres de dates ? | Ouverte, soulevée en session 4 (§ 10) |

---

## 10. Journal des décisions

| Date | Session | Décision |
|---|---|---|
| 2026-12-04 | Préparation | Q5 : le paquet n'intègre aucune fonction ni classe de visualisation. `graphs.py` est supprimé, avec ses quatre classes et l'extra `models-plots`. Les graphiques se font avec pandas, matplotlib et `shap.plots` dans le notebook et le tutoriel. |
| 2026-12-04 | Session 1 | Q1 : le paramètre `model` devient `estimator`, convention des méta-estimateurs sklearn (`estimator__alpha`). Renommage en session 2. |
| 2026-12-04 | Session 1 | Q2 : sorties pandas à type stable. Global : un `DataFrame` variables × méthodes. Local : un `DataFrame` par méthode, indexé comme `X` (§ 4.3). Session 3. |
| 2026-12-04 | Session 1 | Q3 : remontée vers les colonnes d'origine par filiation exacte seulement. ACP et `PolynomialFeatures` refusées sauf filiation fournie. La répartition « forward » disparaît (§ 5.2). |
| 2026-12-04 | Session 1 | Q4, écart à la recommandation : les importances sont rendues en valeurs brutes, sans aucune option `normalize` (§ 4.3). |
| 2026-12-04 | Session 1 | Q6 : logger de module `logging.getLogger(__name__)` sans handler, posé en session 1. Les paramètres `verbose` et `log_filename` partent en session 2, avec la refonte du constructeur. |
| 2026-12-04 | Session 1 | Q7, écart à la recommandation : le sous-paquet s'appelle `tsforecast.explain`. Les extras deviennent `explain-shap`, `explain-lime` et `explain-all`. Les tests vivent dans `tests/{unit,integration}/explain/` et les pages API dans `docs/api/explain/`. Les noms des classes, des pages `explainable_models` et des schémas `models_*` ne changent pas. |
| 2026-12-04 | Session 1 | Q8 : trois extras (`explain-shap`, `explain-lime`, `explain-all`, § 7). `native` et `permutation` n'exigent aucun extra. `import_optional` vit dans `tsforecast/utils/_optional.py`. |
| 2026-12-04 | Session 1 | Q9 : un modèle déjà entraîné s'explique par `FrozenEstimator`, sans paramètre `prefit` (§ 3.3). |
| 2026-12-04 | Session 1 | Q10 : une méthode se désigne par son nom ou par une instance de calculateur paramétrée (§ 4.1). |
| 2026-12-04 | Session 1 | Q11 : `compute_interactions` est conservé, comme méthode du calculateur SHAP local. |
| 2026-12-04 | Session 1 | Q12, écart à la recommandation : la permutation intra-entité pour les panels entre dans le périmètre. Elle est ajoutée en session 3 avec les calculateurs (§ 6.3). |
| 2026-12-04 | Session 2 | Précision du § 3.2 : les paramètres qui suivent `estimator` sont nommés seulement (`*`), comme ceux de `OnlineAggregator`. `verbose`, `log_filename` et les surcharges de `get_params` / `set_params` sont supprimés. |
| 2026-12-04 | Session 2 | Précision du § 3.3 : `feature_names_in_` suit la convention sklearn. Il n'existe que si tous les noms de colonnes sont des chaînes, en `ndarray` de dtype `object`. Des noms entiers donnent `x0, x1, ...` à l'explication, des noms mêlés lèvent une `TypeError` au `fit`. |
| 2026-12-04 | Session 2 | Précision du § 3.3 : les méthodes sont validées au `fit` (nom inconnu ou en double : `ValueError` ; objet sans `name` ni `compute` : `TypeError`) puis revalidées à chaque explication, puisque `set_params` peut les changer après le `fit`. Les calculateurs sont créés à chaque appel d'explication. `n_background` (entier ≥ 1, booléen refusé) et `random_state` sont validés au `fit`. |
| 2026-12-04 | Session 2 | Précision du § 3.3 : `background_` garde l'ordre et les étiquettes de `X` (tirage sans remise, positions triées). Un `DataFrame` reste un `DataFrame`, une matrice creuse devient CSR, toute autre entrée un tableau numpy. `get_local_importance` le prend comme fond quand `X_train` manque. |
| 2026-12-04 | Session 2 | Précision du § 3.3 : l'absence d'importances natives (ni `feature_importances_` ni `get_booster`) est signalée à l'explication, pas au `fit`, puisque le `fit` ne crée aucun calculateur. |
| 2026-12-04 | Session 2 | Précision du § 3.4 : `score` délégué et la copie des étiquettes de classifieur ou de régresseur sont écrits sur chacune des deux classes concrètes. `RegressorMixin` et `ClassifierMixin` précèdent la base dans l'ordre de résolution des méthodes et masqueraient un `score` ou des étiquettes posés par la base. |
| 2026-12-04 | Session 2 | Écart provisoire au § 4 : `native` et `permutation` reçoivent `X` sous la forme apprise par le modèle expliqué (le `DataFrame` indexé s'il a `feature_names_in_`, un tableau sinon). La permutation devient calculable sur un adapter. SHAP et LIME reçoivent toujours un tableau jusqu'à la refonte des calculateurs (session 3). |
| 2026-12-04 | Session 2 | Écart provisoire au § 5.2 : la remontée `compute_feature_importances_at_step` lit `estimator_` et les noms préfixés d'un `ColumnTransformer` (`num__a`) par un alias nom local → nom de sortie (`output_indices_`). Les répartitions approchées restent, signalées par le logger de module, jusqu'à la remontée exacte de la session 3. Le sens « forward » est supprimé et lève une `ValueError` (Q3). |
| 2026-12-04 | Session 2 | Précision du § 3.3 : le cache privé des explainers (`_explainer_cache`) est créé vide et vidé à chaque `fit`. S'il reçoit en session 3 des explainers SHAP non sérialisables, il devra être exclu du pickle (`__getstate__`). |
| 2026-12-04 | Session 2 | Matrice du § 6.2 confirmée par les tests, pour `DartsAdapter` en mode `'row'` seulement. Les refus de SHAP et LIME sur un adapter sont trois tests `xfail(strict=True)`, à faire passer en session 3. Q13 et Q14 sont ouvertes (§ 9). |
| 2026-12-06 | Session 3 | Q13 : le nom réservé `'final'` désigne l'entrée de l'estimateur final. Il est accepté partout où `None` l'est, et `importance_step=None` vaut `'final'`. Une étape nommée `'final'` ou `'original'` lève une `ValueError` quand ce nom est demandé (§ 5.1). |
| 2026-12-06 | Session 3 | Q14 : les calculateurs portent un attribut de classe `kind` (`'global'` ou `'local'`). La validation refuse une instance d'un autre type par une `TypeError` (§ 4.1). |
| 2026-12-06 | Session 3 | Écart au § 4.1 : les calculateurs reçoivent le modèle entraîné expliqué au lieu de `predict_fn`, puisque `native` lit l'estimateur final et que la permutation calcule un score. Les arguments qui suivent `X` sont nommés seulement. Le global rend un `DataFrame`, et l'attribut `aggregation` déclare la règle de remontée. |
| 2026-12-06 | Session 3 | Précision du § 4.3 : les importances locales sont toujours un `dict` méthode → `DataFrame`, même pour une seule méthode. `classes` choisit la classe expliquée (prédite, une étiquette, ou une liste qui donne un bloc par classe). |
| 2026-12-06 | Session 3 | Précision du § 5.2 : la remontée passe par `aggregate_to=` et `lineage=` (filiations fournies par étape), et `feature_lineage` est public. La permutation se calcule au niveau de rendu, `native` se somme et refuse les moyennes de XGBoost, SHAP somme ses valeurs locales avant la moyenne des valeurs absolues. `compute_feature_importances_at_step` et ses méthodes auxiliaires sont supprimées. |
| 2026-12-06 | Session 3 | Renommages des méthodes d'explication : `preprocessing_step` devient `step`, `sample` devient `X`, `X_train` devient `background`, et `sample_indices` disparaît (l'index de `X` est gardé). `get_shap_explanation` et `get_lime_explanations` s'ajoutent. |
| 2026-12-06 | Session 3 | Fond SHAP pris entier, sans `max_background_samples` (sa taille est `n_background`). SHAP exige un fond quand ni explainer ni explication n'est fourni, sans repli sur `X`. |
| 2026-12-06 | Session 3 | L'état du générateur global de numpy, que l'explainer `'permutation'` de shap réensemence, est sauvegardé puis restauré autour de chaque appel. Le `random_state` du méta-estimateur ou de la fonction est transmis aux calculateurs désignés par leur nom. |
| 2026-12-06 | Session 3 | Écart au § 4.2 : LIME n'a plus de `task_type` et construit un explainer par ligne. Ses explications sont rendues par `get_lime_explanations` au lieu d'être gardées par le calculateur, qui est recréé à chaque appel quand il est désigné par son nom. |
| 2026-12-06 | Session 3 | La permutation garde les défauts de sklearn (`n_jobs=None`). `within_entity=True` permute chaque variable à l'intérieur de chaque entité, avec la graine partagée par les variables comme dans sklearn. |
| 2026-12-06 | Session 3 | SHAP et LIME sont refusés par un appel d'essai de la prédiction sur une ligne du fond, sans index. Le refus couvre les adapters, `OnlineAggregator` et tout modèle qui exige un `DataFrame` indexé. Un classifieur sans `predict_proba` est refusé, sans repli sur `decision_function`. Les trois tests `xfail` de la session 2 deviennent des tests de refus. |
| 2026-12-06 | Session 3 | La note sur `StackingRegressor` quitte la docstring de `base.py`. Elle n'était plus vraie : permutation, SHAP et LIME traitent l'empilement comme une boîte noire et expliquent ses colonnes d'entrée, et la combinaison pondérée qu'elle proposait est une approximation contraire à la filiation exacte. Elle est à reprendre dans la page concept en session 6. |
| 2026-12-06 | Après session 3 | SHAP et LIME s'étendent aux modèles dont la prédiction d'une ligne ne dépend que de ses variables et de ses étiquettes (entité, date). Ces modèles déclarent `predict_rowwise(X)` : étiquettes répétées admises, `predict` inchangé (doublons toujours refusés). `DartsAdapter` l'offre en mode `'row'` seulement, avec l'estimateur sklearn interne de darts quand le modèle n'a ni encodeur ni vraisemblance et une seule cible. `OnlineAggregator` l'offre toujours : en mode méta, un expert sans `predict_rowwise` reçoit les lignes sans index. `TemporalLayout.from_index` et `check_adapter_input` reçoivent `unique=`. Sont exclus les modèles qui extrapolent un historique (darts `'global'`/`'local'`, fondation, sktime) ou qui mélangent les lignes (réconciliation hiérarchique) : une perturbation de la seule ligne `i` y omet les effets des autres lignes. |
| 2026-12-06 | Après session 3 | Les extras `explain` s'installent en intégration continue. Un job dédié (`explain-all`, tests unitaires et d'intégration, doctests, import sans extra) est ajouté en session 7, et le job de couverture installe aussi `explain-all`. Sans cela, les tests SHAP et LIME seraient ignorés (`importorskip`) et `tsforecast/explain` paraîtrait mal couvert une fois ajouté à `COVERED_PACKAGES`. |
| 2026-12-06 | Après session 3 | SHAP et LIME après des étapes XY sont testés en session 4 (`DropNaNTarget`, `RollingAggregator`, série et panel), et non plus laissés en affirmation du § 6.2. Un échec corrige la matrice au lieu du code, sans que la session 4 touche au comportement sans accord. |
| 2026-12-06 | Session 4 | Matrice du § 6.2, ligne `XYPipeline` : SHAP et LIME après les étapes XY sont confirmés, avec deux précisions et sans changement de code. Cause 1 : `RollingAggregator` rend NaN les lignes dont la fenêtre déborde des données, et `_check_missing` refuse ces lignes pour LIME et pour SHAP sauf si le modèle accepte les NaN. Le pipeline doit donc imputer avant l'étape expliquée. Cause 2 : le fond d'un prédicteur est un tirage de lignes de `X` (`n_background` lignes), qui troue la grille de dates, donc les fenêtres de toute étape glissante. Il faut `n_background` au moins égal au nombre de lignes, ou un `background=` contigu. Aucun correctif de code n'est fait sans accord. Un fond tiré qui passe par un imputeur biaise la distribution de référence sans erreur, c'est le point à trancher (Q15, § 9). |
| 2026-12-08 | Session 6 | Écart au découpage des sessions : les quatre pages de `docs/api/explain/` (régresseur, classifieur, calculateurs, fonctions) et leur bloc de navigation sont créés en session 6 et non en session 7, puisque les tableaux d'arguments du tutoriel y renvoient et que `mkdocs build --strict` refuse un lien mort. La session 7 les relit et garde `CLAUDE.md`, `README.md` et l'intégration continue. |
