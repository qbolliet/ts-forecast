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
    importance_step=None,             # étape par défaut des explications (§ 5)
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
l'explication. Un explainer construit est gardé dans un cache privé, vidé à chaque `fit`.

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

Les deux protocoles restent, avec un argument `explainer` facultatif et un résultat pandas.

```python
class GlobalImportanceCalculator(Protocol):
    name: str
    def compute(self, predict_fn, X, y, feature_names, *, explainer=None) -> pd.Series: ...

class LocalImportanceCalculator(Protocol):
    name: str
    def compute(self, predict_fn, X, background, feature_names, *, explainer=None) -> pd.DataFrame: ...
```

Le registre `ImportanceCalculatorFactory` est conservé. Une méthode se désigne par son nom
(`'shap'`) ou par une instance de calculateur paramétrée
(`PermutationImportanceCalculator(n_repeats=30)`), ce qui donne accès à `n_repeats`, `algorithm`
ou `num_samples` depuis le méta-estimateur (§ 10).

### 4.2 Réutilisation de l'explainer (question de l'argument `explainer`)

L'argument `explainer` est pertinent, sous trois formes complémentaires.

1. **Injection.** Un calculateur SHAP reçoit un explainer déjà construit et ne le reconstruit pas.
   L'utilisateur peut aussi fournir le sien (`shap.TreeExplainer(model,
   feature_perturbation='tree_path_dependent')`, qui n'a pas besoin de fond).
2. **Cache par étape.** Le méta-estimateur construit l'explainer SHAP d'une étape au premier
   besoin, à partir de `background_`, et le garde dans un cache privé.
3. **Explication réutilisable.** Une méthode publique rend l'objet `shap.Explanation` d'un jeu de
   données. Les importances locales en sont les valeurs. L'importance globale SHAP en est la
   moyenne des valeurs absolues, sans nouveau calcul quand on passe l'explication
   (`explanation=`). Les graphiques de `shap.plots` (beeswarm, waterfall avec la bonne valeur de
   base, bar, scatter, heatmap) s'appliquent directement. Une tranche booléenne
   (`explanation[mask_entite]`) isole une entité d'un panel.

Garder l'explainer comme attribut ajusté public (posé au `fit`) n'est pas recommandé. Sa
construction coûterait à chaque pli de `cross_validate` et de `GridSearchCV`, même quand aucune
explication n'est demandée. Le cache privé donne le même gain sans ce coût.

Pour LIME, le calculateur garde les objets `lime.explanation.Explanation` de chaque ligne
expliquée, ce qui permet `as_pyplot_figure()`.

### 4.3 Formats de sortie

- **Global** : un `DataFrame` (variables × méthodes), quel que soit le nombre de méthodes (D14).
  L'écart type de la permutation est disponible (D16).
- **Local** : un `DataFrame` par méthode, indexé comme `X` (index simple ou `(entité, date)`),
  colonnes = variables. Le résultat se regroupe donc par entité ou par date (`groupby(level=...)`).
  En classification, la classe expliquée est par défaut la classe prédite, retrouvée par sa
  position dans `classes_` (D10). Une option donne toutes les classes.
- **Valeurs brutes** : les importances sont rendues sans normalisation, et aucune option `normalize`
  n'est prévue (§ 10). Les importances par permutation négatives sont conservées.
- Dtypes explicites (`float64`), libellés de variables repris de l'entrée (conventions pandas de
  `CLAUDE.md`).

### 4.4 Fonctions sur un modèle entraîné

Le cœur de calcul est utilisable sans méta-estimateur, sur tout modèle entraîné :
`global_importance(model, X, y, methods=...)`, `local_importance(model, X, background, methods=...)`
et `shap_explanation(model, X, background)`. Le méta-estimateur les appelle avec ses propres
réglages. Ce choix répond aussi au cas du modèle déjà entraîné.

### 4.5 Corrections attendues

D8 (fonction de prédiction appelable), D10 (classe par position dans `classes_`), D11 (graine du
fond, calcul unique), D12 (indices de `as_map()`, erreurs propagées), D15 (une transformation de
`X` par appel), D16 (signe et écart type conservés).

### 4.6 Visualisation

Le paquet ne contient aucune fonction ni classe de visualisation. `graphs.py` est supprimé, avec
`BaseVisualizer`, `SHAPVisualizer`, `LIMEVisualizer` et `FeatureImportanceVisualizer`. Les sorties
du § 4.3 se tracent avec les outils existants, ce que montrent le notebook et le tutoriel.

- Les `DataFrame` d'importances se tracent avec pandas (`DataFrame.plot.barh`) ou matplotlib.
- L'`Explanation` SHAP rendue se trace avec `shap.plots` (beeswarm, waterfall, bar, scatter,
  heatmap), avec la bonne valeur de base, et une tranche d'entité se trace de la même façon.
- Une explication LIME conservée se trace avec `as_pyplot_figure()`.

Le paquet ne dépend donc pas de `matplotlib`.

---

## 5. Étapes de preprocessing et filiation des variables

### 5.1 Découpage d'un pipeline

L'explication à l'étape `k` sépare `estimator_[:k+1]` (transformation de `X`) et
`estimator_[k+1:]` (fonction expliquée). Le découpage passe par l'indexation de `Pipeline`, qui
conserve la classe (`XYPipeline` compris, vérifié en session 2). Il ne reconstruit pas un `Pipeline` à partir
de la liste des étapes. Les noms de sortie d'une étape viennent de `get_feature_names_out()` de la
tranche, à défaut de `feature_names_in_` de l'étape suivante, à défaut de `x0, x1, ...`.

Valeurs de `importance_step` : `None` (entrée de l'estimateur final), `'original'` (colonnes de
`X`), ou le nom d'une étape.

### 5.2 Remontée vers les colonnes d'origine

La remontée des importances d'une étape vers les colonnes d'origine n'utilise que des filiations
exactes.

- `ColumnTransformer` : `output_indices_` donne les colonnes de sortie de chaque transformateur.
- `OneHotEncoder` : `categories_` donne le nombre d'indicatrices de chaque colonne.
- Transformateur colonne à colonne (`StandardScaler`, imputeurs) : filiation identité.

Une importance SHAP remonte par **somme** sur les colonnes filles, ce qui est exact par additivité.
Une importance par permutation ne remonte pas par somme : permuter chaque indicatrice
indépendamment crée des lignes impossibles. Elle se calcule directement à l'étape `'original'`, en
permutant les colonnes brutes à travers tout le pipeline.

Un transformateur qui mélange les colonnes (ACP, `PolynomialFeatures`) n'a pas de filiation
exacte. La remontée lève une `ValueError` explicite, sauf si l'utilisateur fournit une filiation.
La répartition « forward » (d'une variable vers ses colonnes filles) disparaît (Q3).

---

## 6. Compatibilité avec les composants de `tsforecast` et les adapters

### 6.1 Obstacles au support de tout estimateur au format sklearn

| Obstacle | Cause | Traitement |
|---|---|---|
| `clone` impossible | D3, D4 | Constructeur conforme (§ 3.2) |
| Paramètre modifié par le `fit` | D5 | `estimator_ = clone(estimator)` |
| Entrée numpy | D6 | Noms `x0, x1, ...` |
| Prédiction dépendant de l'index | SHAP et LIME appellent la prédiction sur des tableaux numpy de lignes synthétiques, sans index de dates | SHAP et LIME refusés avec un message clair quand la prédiction exige un `DataFrame` indexé |
| Prédiction non ligne à ligne | Un modèle qui extrapole un historique (darts `'local'`/`'global'`, sktime sans covariables) ou qui réconcilie des lignes entre elles ne prédit pas chaque ligne à partir de ses seules variables | SHAP et LIME sans objet. La permutation reste calculable mais ne mesure que la dépendance aux covariables lues |
| Étapes XY dans l'estimateur enveloppé | `Pipeline(steps[:-1])` perd la logique de `XYPipeline` | Découpage par indexation (§ 5.1) |
| Colonnes non numériques au niveau brut | Masker SHAP (D9) | SHAP à l'étape finale puis remontée exacte, ou permutation au niveau brut |

### 6.2 Matrice de compatibilité (confirmée par les tests de la session 2)

| Modèle enveloppé | `native` | `permutation` | `shap` | `lime` |
|---|---|---|---|---|
| Estimateur sklearn ou xgboost | si `feature_importances_` | oui | oui | oui |
| `Pipeline` à colonnes numériques | si l'estimateur final l'a | oui, à toute étape | oui, à toute étape | oui |
| `Pipeline` avec colonnes textuelles | idem | oui, à toute étape | après l'encodage, puis remontée | après l'encodage |
| `XYPipeline` (`DropNaNTarget`, `RollingAggregator`, ...) | idem | oui | après les étapes XY | après les étapes XY |
| Adapters (sktime, darts, hierarchicalforecast, fondation), `OnlineAggregator` | non | oui (`permutation_importance` garde l'index d'un `DataFrame`) | non, refus clair en session 3 | non, refus clair en session 3 |

Ce que les tests de la session 2 confirment (`tests/unit/explain/test_base.py`,
`tests/integration/explain/`) :

- **Estimateur sklearn** : `native` sur une forêt, `permutation` sur une ridge, SHAP local sur une
  régression linéaire (valeurs exactes), SHAP global sur une forêt, LIME sur une régression
  linéaire. `native` indisponible (ridge) lève une `ValueError` à l'explication.
- **`Pipeline` numérique** : `permutation` à une étape nommée et à l'entrée de l'estimateur final.
- **`Pipeline` avec une colonne textuelle** : `permutation` à l'étape `'original'` à travers tout le
  pipeline, `native` et SHAP global après le `ColumnTransformer` (noms `num__a`, `cat__cat_u`),
  remontée de `native` vers les colonnes d'origine.
- **`XYPipeline` avec `DropNaNTarget`** : `permutation` à l'entrée de l'estimateur final, à l'étape
  `'drop'` et à l'étape `'original'`. La tranche reste un `XYPipeline` et transforme `X` seul sans
  retirer de ligne. SHAP et LIME après les étapes XY ne sont pas testés.
- **Adapters** : seul `DartsAdapter` en mode `'row'` est testé. `permutation` fonctionne sur une
  série et sur un panel, et `cross_val_score` à travers l'enveloppe donne les scores de l'adapter
  seul. SHAP et LIME échouent sans refus clair. SHAP lève une `TypeError` (l'adapter n'est pas un
  modèle qu'il sait appeler). LIME rend une entrée `_error` par ligne (l'adapter refuse un tableau
  sans index de dates). Trois tests `xfail(strict=True)` attendent le refus de la session 3. Les
  autres adapters et `OnlineAggregator` ne sont pas testés.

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
  chaque entité (session 3, § 10).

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
  `classes_` textuelles, `available_if` et le routage de `sample_weight`.
- `importance/test_protocols.py`, `test_global_calculators.py` et `test_local_calculators.py`
  vérifient des valeurs d'or sur un modèle linéaire (SHAP exact, permutation), la classe expliquée
  en multiclasse, des noms de variables qui se recouvrent pour LIME et la graine.
- `test_pipeline_steps.py` (module de filiation) traite `ColumnTransformer`, `OneHotEncoder` et le
  refus de l'ACP.
- Un test vérifie qu'une `Explanation` rendue se trace avec `shap.plots` (backend `Agg`), sans
  qu'aucun graphique ne fasse partie du paquet.

`tests/integration/explain/` enchaîne le module avec `Pipeline`, `XYPipeline`, `GridSearchCV`,
`cross_validate` (`TSOutOfSampleSplit`, `PanelOutOfSampleSplit`) et les adapters (permutation
acceptée, SHAP refusé). Le seuil de couverture de 90 % s'applique à `tsforecast/explain`.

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
leurs conséquences sont dans le § 10. Q13 et Q14 viennent de la session 2 et restent à trancher
avant la session 3.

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
| Q13 | Dans `get_global_importance` et `get_local_importance`, `preprocessing_step=None` reprend `importance_step`. Un appel ne peut donc plus viser l'entrée de l'estimateur final quand `importance_step` est fixé. Faut-il une valeur dédiée (par exemple `'final'`) ou un défaut sentinelle ? | Ouverte, session 3. Recommandation : un nom explicite `'final'` accepté partout où `None` l'est |
| Q14 | Les protocoles global et local ont les mêmes membres (`name`, `compute`). Le `fit` ne peut donc pas refuser un calculateur local passé en méthode globale. Faut-il un attribut qui déclare le type du calculateur ? | Ouverte, session 3. Recommandation : un attribut de classe `kind` (`'global'` ou `'local'`) lu par la validation |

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
