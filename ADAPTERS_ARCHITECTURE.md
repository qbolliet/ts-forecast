# Architecture des adapters `tsforecast.adapters`

> **Document de travail de la branche `qb-adapters`.** Il fixe le contrat commun et les décisions
> de conception que doivent respecter toutes les sessions de code listées dans
> `ADAPTERS_PROMPTS.md`. Il n'est pas destiné à `main` : on le supprime (ou on le transforme en page
> de documentation mkdocs) avant la fusion.
>
> **Règle d'autoportance** (CLAUDE.md de `main`, « Règles de rédaction du code ») : aucun
> commentaire, docstring ou test ne cite ce document, ses numéros de section ou ses identifiants
> de décision (`AD-xx`). On énonce la règle dans le code au lieu de la citer.
>
> **Mise à jour** : chaque session qui tranche une question ouverte (§ 9) ou s'écarte d'une règle
> l'inscrit dans le journal des décisions (§ 10) avant de rendre la main.

---

## 1. Objectif et principe central

Envelopper des modèles de paquets tiers (sktime, darts, hierarchicalforecast, modèles de
fondation pour séries temporelles publiés sur Hugging Face ; AutoGluon dès qu'il supportera
pandas 3, § 5.6) dans des estimateurs **compatibles sklearn**, et fournir une agrégation d'experts
en ligne **native** (BOA, MLpol, § 5.4) qui combine leurs prévisions ; le tout utilisable tel quel
avec :

- `sklearn.model_selection.cross_val_score`, `cross_validate`, `cross_val_predict`, `GridSearchCV` ;
- les splitters de `tsforecast.crossvals` (`TSOutOfSampleSplit`, `PanelOutOfSampleSplit`, ...) ;
- `tsforecast.xy.XYPipeline` et les étapes XY (`DropNaNTarget`, `HighFrequencyImputer`, ...) ;
- `sklearn.pipeline.Pipeline`.

**Principe central — l'horizon appartient à `tsforecast`, jamais à l'adapter.**

La convention est celle du tutoriel `docs/tutorials/pseudo_real_time_forecast.md` de `main` :

- une ligne est indexée par son **origine** `t` (date à laquelle la prévision est faite) ;
- `y` à la ligne `t` vaut `y(t + h)` (cible décalée de `-h`, **entité par entité** sur un panel) ;
- `X` à la ligne `t` ne contient que ce qui est connu à l'origine `t` ;
- le splitter laisse `gap = h + d - 1` lignes entre entraînement et test.

Un adapter **apprend `y` à partir de `X` ligne à ligne** et ne décale jamais rien. Un modèle tiers
qui raisonne « en séries temporelles » (sktime, darts, modèles de fondation) voit la série des
lignes indexées par origine : quand il doit prévoir une ligne de test, la distance entre la dernière
ligne d'entraînement de l'entité et la ligne de test (en pas de la grille) est **déduite des index**,
jamais d'un paramètre `fh` / `horizon` fourni par l'utilisateur. Comme le splitter garantit
l'absence de fuite, l'adapter n'a pas à la contrôler — mais il ne doit jamais lire une valeur de `y`
postérieure à la dernière ligne d'entraînement.

Variante sans `gap` du splitter (AD-36) : `MaskUnpublishedTarget(gap=h + d − 1)`, première étape d'un
`XYPipeline`, garde les lignes du `gap` à l'entraînement et cache leurs cibles (splitter à `gap=0`).
La distance se compte alors depuis la **dernière cible observée** de l'entité, et l'adapter ne lit
jamais une cible postérieure à la dernière cible publiée ; les `X` des lignes finales sans cible sont
des covariables connues.

---

## 2. État des lieux (au 2026-11-25)

### 2.1 Branche

- `qb-adapters` diverge de `main` depuis le 2025-08-07 : **465 commits** de retard, 36 commits
  propres. Les changements propres à la branche sont presque tous additifs :
  `tsforecast/adapters/*`, `notebooks/5 - Adapters.ipynb`, `Debug - HierarchicalForescast.ipynb`
  (racine), `pyproject.toml`, `uv.lock`, et `tsforecast/crossvals/base.py` (ajout de
  `get_n_splits`, **déjà présent sur `main`** : prendre la version de `main`).
- `main` impose Python ≥ 3.13, `pandas>=3.0,<4`, `scikit-learn>=1.9,<2`, `numpy>=2.3`. La `.venv`
  locale est déjà sur pandas 3.0.6 / scikit-learn 1.9.1. Depuis la session 1, les extras
  `adapters-all` et le groupe `notebooks` y sont installés (versions au § 2.3).
- `main` a renuméroté ses notebooks (`0 - Utils`, `1 - Sklearn extensions`, `2 - Delays`,
  `3 - Crossvals`, `4 - Mixed frequencies`). Le notebook des adapters garde son nom
  `5 - Adapters.ipynb`, à la suite de cette numérotation (AD-37).

### 2.2 Défauts déjà repérés (à confirmer et compléter par les sessions d'audit)

**Transverses**
- `adapters/__init__.py` : `__getattr__` attrape `ImportError` et masque les vraies erreurs
  d'import du module de l'adapter ; extra `adapters-all` mal formé (espace dans la liste) ;
  opera référencé sur la branche `@develop` (non figé) ; `sktime` ajouté au groupe `dev`.
- Ordre d'héritage `BaseEstimator, RegressorMixin` : sklearn ≥ 1.7 attend les mixins **avant**
  `BaseEstimator` (`class X(RegressorMixin, BaseEstimator)`) pour les tags.
- Les adapters modifient l'objet tiers reçu au constructeur (`self.model = ...` dans `fit`) :
  incompatible avec `clone`, `get_params` et la réutilisation d'une instance.
- Docstrings `Examples:` non exécutables (doctests de `main` obligatoires et passants).

**`SktimeAdapter`**
- `fh=0` relatif au *cutoff* : la prévision porte sur la date de fin d'entraînement, pas sur les
  dates des lignes de test (faux dès que `gap > 0` ou `test_size > 1`).
- Forecaster mutée au `fit` (pas de clone) ; sortie sktime renvoyée telle quelle (non réalignée sur
  les lignes de `X`) ; `get_params` / `set_params` réécrits inutilement (le `BaseEstimator` gère le
  préfixe `forecaster__`) ; `y` panel converti en DataFrame mais pas `X`.

**`DartsAdapter`**
- `self.model` réinstancié dans `fit` (perte des paramètres utilisateur visibles par
  `get_params`, avertissement à chaque `fit` de chaque pli).
- Panel traité par `unstack` en **une seule série multivariée** : chaque composante (entité) reçoit
  les covariables de **toutes** les entités (fuite inter-entités, `n_features × n_entities`
  colonnes) au lieu d'une liste de `TimeSeries` passée à un modèle global ; `static_covariates`
  construites mais inutilisées.
- Trou entre entraînement et test rempli par `0` et prévision récursive sur `n` pas ;
  `n_features_in_` faux quand `X is None`.
- Confirmés et complétés en session 4 (scénarios exécutés) : `LinearRegressionModel()` sans lags
  refusé par darts (exemples faux) ; `is_regressor` faux ; panel déséquilibré → `ValueError`
  (NaN), entités entières → prévisions toutes NaN sans erreur ; trous d'entraînement refusés par
  darts ; `predict` sur des lignes d'entraînement → `IndexError` ; sortie `Series` ; modèles locaux
  (`NaiveDrift`, `ExponentialSmoothing`) → `TypeError` ; `set_params(**get_params())` change
  l'empreinte (`_random_instance` tiré au hasard). La prédiction d'une série ne dépendait pas du gap.

**`HierarchicalForecastAdapter`** — inachevé, ne s'importe pas : erreurs de syntaxe
(`"id_col" = _ID_COL` dans un dict), noms indéfinis (`hierarchy`, `temporal_hierarchy`,
`df_hierarchy`, `Set`), méthodes appelées comme des fonctions (`_extract_entity_date_names`,
`_build_df_hierarchy`, `_build_unique_id_column`), docstring décrivant un paramètre `spec`
inexistant, `S_df_` / `tags_` réécrits dans `predict`, sortie au format long de hierarchicalforecast
non réalignée sur `X`. **Réécrit en session 6** (sous-paquet, mode cross-section, AD-14).

**`OperaAdapter`**
- `mixture_` et `is_fitted_` posés dans `__init__` (violation sklearn : `clone`,
  `check_is_fitted`) ; noms d'algorithmes faux dans la docstring (opera ne connaît que `BOA`,
  `MLpol`, `MLprod`, `FTRL`) ; `Mixture` exige des experts en `pandas.DataFrame` (un `ndarray` lève
  `TypeError`) ; aucun support panel. **Abandonné le 2026-11-26 (AD-18)** : remplacé par une
  agrégation native, sans dépendance à opera (§ 5.4). **Supprimé en session 10** (module, export,
  extra `adapters-opera`, entrées du `conftest.py` racine et de `test_init.py`).

**Notebook `5 - Adapters.ipynb`**
- Section 2 : `X = X.shift(-horizon)` sur **tout le panel** (décalage inter-entités) et dans le
  mauvais sens (covariables futures) ; `gap = horizon + delays` au lieu de `h + d - 1`.
- Import de l'API privée `sklearn.utils.metaestimators._safe_split` ; `xgboost` et `tslearn`
  utilisés mais non déclarés ; cellule 53 syntaxiquement fausse ; section hierarchicalforecast
  appelant une API (`spec=`) qui n'existe pas.

### 2.3 Écosystème tiers (vérifié le 2026-11-25)

| Paquet | Distribution | Remarques |
|---|---|---|
| hierarchicalforecast | PyPI | `aggregate(df, spec)` (spec : liste de listes de colonnes), `aggregate_temporal(df, spec)` (spec : `{nom: nb de pas}`), `get_cross_temporal_tags`, `HierarchicalReconciliation(reconcilers).reconcile(Y_hat_df, S_df, tags, Y_df=None, temporal=False, ...)`. Colonnes de sortie `<modèle>/<Réconciliateur>[_method-<m>]`. La réconciliation temporelle ne supporte pas les méthodes *insample* (`mint_shrink`, ...). Le tutoriel cross-temporel fait deux appels séparés (cross-section, puis temporel sur toutes les séries cross-section) et n'évalue qu'avec des *tags* cross-temporels. **Vérifié en session 6 (1.5.3)** : `reconcile` mute les réconciliateurs (`fitted`, `P`, `W`, `y_hat`, `sampler`) et trie `level` en place ; `unique_id` et colonnes de `S_df` doivent être des chaînes ; sortie triée par ordre de `S` puis `ds` ; un modèle dont le nom contient `-lo`, `-hi` ou `-median` est écarté en silence ; `Y_df` à trous accepté (`is_balanced=False`, NaN gérés par `mint_shrink`), `Y_hat_df` rectangulaire exigé ; intervalles `normality` lus sur des colonnes `<modèle>-lo-<niveau>` / `-hi-` de `Y_hat_df`, `bootstrap` par blocs d'autant de dates insample consécutives que de dates à réconcilier ; `TopDown` / `MiddleOut` faux si les feuilles ne sont pas toutes au niveau le plus fin des *tags* ; **aucune réconciliation cross-temporelle native** (seulement `temporal=True`). |
| opera (`Dralliag/opera-python`) — **abandonné (AD-18)**, référence des tests de l'agrégation native seulement | **pas sur PyPI** (`pip install git+...`) ; version `0.0.1` | `Mixture(y, experts: DataFrame, awake=None, model="BOA"|"MLpol"|"MLprod"|"FTRL", coefficients="uniform"|ndarray, loss_type="mse"|"mae"|"mape"|"msle"|"mspe"|callable, loss_gradient=True, parameters=None)`. Le constructeur consomme les données (appelle `update`). `update(new_experts, new_y)` séquentiel ligne à ligne ; `predict(new_experts)` sans mise à jour (poids courants `w`). Dépendances non figées, **scipy importé mais non déclaré**. Compatibilité pandas 3 inconnue. |
| chronos-forecasting — **vérifié le 2026-11-27 (2.3.2, 2026-09-08)** | PyPI | `torch>=2.2,<3`, `transformers>=4.41,<6`, `accelerate>=1.1,<2`, `einops`, `pandas>=2,<4`, `numpy<3`, Python ≥ 3.10 ; Apache-2.0. `BaseChronosPipeline.from_pretrained(id, device_map=, dtype=, revision=)` choisit la classe selon `chronos_pipeline_class` de la configuration. **Chronos-2** (`Chronos2Pipeline`) : `predict_quantiles(inputs, prediction_length, quantile_levels, batch_size=256, context_length=, cross_learning=False, limit_prediction_length=False)` ; `inputs` = liste de dicts `{target: (T,) ou (V, T), past_covariates: {nom: (T,)}, future_covariates: {nom: (H,)}}` de longueurs libres (remplissage à gauche par NaN), clés futures ⊂ passées, longueur future exactement `H`, NaN = inconnu ; sortie : liste de `(V, H, Q)` ; NaN acceptés ; contexte tronqué à `model_context_length` (8 192) ; `H` > 1 024 déroulé avec avertissement ; niveaux appris `pipeline.quantiles` (21 pour `amazon/chronos-2`, 13 de 0,01 à 0,99 pour `autogluon/chronos-2-small`), interpolés entre eux, **bornés hors plage** (journal seulement) ; `batch_size` compte les lignes cible + covariables ; `cross_learning=True` partage l'information entre les séries du lot. **Bolt** (`ChronosBoltPipeline`) : liste de tenseurs 1-D, sans covariable, contexte 2 048, 64 pas par passe (déroulé au-delà), 9 niveaux. **T5** (`ChronosPipeline`) : trajectoires tirées au hasard. Inférence de Chronos-2 et Bolt sans aléa. Modèles : `amazon/chronos-2` (120 M), `autogluon/chronos-2-small` (28 M), `amazon/chronos-bolt-{tiny,mini,small,base}` (9 M à 205 M), `amazon/chronos-t5-*`. |
| timestral (Mistral AI) — **vérifié le 2026-11-27 (1.0.0, étiquette `v1.0.0` = commit `a534bdbd`)** | **pas sur PyPI** (nom libre, `pip install git+https://github.com/mistralai/timestral.git`) ; Python ≥ 3.10, `torch>=2.4`, `numpy`, `safetensors`, `huggingface_hub` | `TimestralForecaster.from_pretrained("mistralai/Timestral-{5M,28M,123M,209M}", device="cpu", max_context=None, per_shot_horizon_patches=32, quantile_real_cap_k=1e4, revision=...)` ; `forecast(context (T,)/(B,T)/(B,V,T), prediction_length, observation_mask=, past_covariates=(B,C,T), known_covariates=(B,C,T+H), categorical_*=, symmetric_averaging=True, clip_nonnegative=True)` → `Forecast.quantiles (B,V,H,Q)`, `.median`, `.quantile(q)` (niveau appris exact seulement) ; 21 niveaux (0,01 ; 0,05 ; 0,1 … 0,95 ; 0,99) ; NaN = manquant ; **un seul tableau par appel**, mais des patches initiaux non observés ne sont jamais lus et les positions partent du premier patch observé : le remplissage à gauche par NaN est neutre ; contexte ≤ 32 768 (les plus récents gardés) ; blocs de 1 024 pas (32 patches de 32) déroulés au-delà. Code Apache-2.0, poids « Modified MIT » : **aucun droit si le chiffre d'affaires mensuel consolidé de l'entreprise (ou de l'employeur) a dépassé 20 M$ le mois précédent**, dérivés compris (licence commerciale ou services hébergés de Mistral). |
| t0 (The Forecasting Company) — **vérifié le 2026-11-27 (0.6.1, 2026-11-09)** | PyPI `tfc-t0[torch]>=0.6.1` ; Python ≥ 3.11, `torch>=2.4`, `huggingface-hub>=1`, `einops`, `rotary-embedding-torch`, `jaxtyping` | `T0Forecaster.from_pretrained("theforecastingcompany/t0-gamma", revision=...)` (argument inconnu **ignoré en silence**), `.to(device).eval()` ; `predict(context (T,)/(B,T)/(B,V,T) ou TimeSeries, horizon, quantile_levels, context_length=, mask=, group_ids=, future_covariates=(B,F,T+H), trim_leading_missing=False, symmetric_averaging=False, clip_nonnegative=False, snap_integers=False, drop_constant_covariates=True)` → `.quantiles (B,H,Q)` / `(B,V,H,Q)`, ou `(lignes cibles,H,Q)` pour un `TimeSeries` ; tout niveau de ]0, 1[ (interpolation entre les niveaux appris, queues exponentielles) ; covariables passées = variables supplémentaires du contexte (prévues puis écartées ; le rôle `HISTORICAL` n'existe qu'en construisant `TimeSeries` à la main) ; `group_ids` incompatible avec `future_covariates` ; `batch_series([...])` → contexte aligné à droite, masque `PAD`, `group_ids` ; `TimeSeries.from_array` + `TimeSeries.batch` pour des longueurs inégales **avec** covariables connues ; NaN = manquant ; 1 024 pas par passe (`max_horizon`), déroulé au-delà sur une fenêtre de la largeur du lot ; les prévisions non finies sont remplacées par 0 (journal seulement). Code et poids Apache-2.0. `t0-gamma` et `t0-beta` : ~256 M paramètres, 21 niveaux ; `t0-alpha` : 102 M, 5 niveaux ; aucune longueur de contexte maximale annoncée. |
| autogluon (`autogluon.timeseries`, `autogluon.tabular`) — **vérifié le 2026-11-26** | PyPI, 1.6.3 (2026-09-18) | `autogluon.common` déclare `pandas>=2.0,<2.4`, `numpy<2.6`, `scikit-learn<1.10`, Python `<3.14` ; même plafond pandas sur `master` ; support de pandas 3 suivi par le ticket #5730 (jalon « 2.0 Release », ouvert). **Non installable avec `pandas>=3`** : adapter reporté (§ 5.6). `TimeSeriesPredictor(prediction_length, target, known_covariates_names, eval_metric, quantile_levels, path, ...)` fixe l'horizon **au constructeur** ; `fit(TimeSeriesDataFrame, presets, time_limit, ...)` ; `predict(data, known_covariates=...)` ; données longues (`item_id`, `timestamp`) ; modèles écrits sur disque (`path`). |
| mapie — **vérifié le 2026-11-26** | PyPI, 1.6.0 (2026-10-19) | `numpy>=1.24.1`, `scikit-learn>=1.4`, `scipy>=1.10`, pandas optionnel. `TimeSeriesRegressor` : `method` ∈ {`"enbpi"`, `"aci"`} seulement (γ d'ACI fixé à la main) ; **pas d'AgACI** (vérifié dans le code installé). Garde les DataFrames (`_safe_indexing`) et convertit les prédictions en `ndarray`. AgACI (Zaffran et al., 2022) agrège les bornes de plusieurs ACI de γ différents par agrégation d'experts en ligne (BOA, perte pinball) : réalisable plus tard sur l'agrégation native (Q12). |

**Versions retenues en session 1** (Python 3.13, pandas 3.0.6, scikit-learn 1.9.1, numpy 2.3.2 ;
résolution `uv lock` sans changement des versions de `main`) :

| Paquet | Version | Compatibilité |
|---|---|---|
| sktime | 1.3.0 | pandas 3 depuis 1.2.0, pandas 3.1 depuis 1.3.0 ; plafonne `pandas<3.2`, `numpy<2.6`, `scikit-learn<1.10`, `joblib<1.7` |
| darts | 0.48.1 | pandas 3 supporté ; **bug connu avec pandas 3.1** (séries journalières → `TypeError`), correctif non publié ; xgboost / statsforecast hors du cœur de darts |
| hierarchicalforecast | 1.5.3 | roues cp313 ; pas de dépendance à statsforecast |
| utilsforecast | 0.2.17 | support de pandas 3 à partir de cette version (plancher déclaré dans l'extra) |
| opera (**abandonné, AD-18 ; retiré des dépendances en session 10**) | commit `9f82033` (`develop`, 2024-11-06) | pur Python, aucune écriture en place sur les entrées ; `scipy` importé non déclaré (déclaré dans l'extra) ; dépôt sans fichier LICENSE (setup.py : MIT) ; plus maintenu depuis 2024 |
| xgboost | 3.4.1 | groupe `notebooks` |
| tslearn | 0.10.0 | groupe `notebooks` |
| statsforecast 2.1.1, mlforecast 1.1.0 | — | exigent `pandas<3` : non installables, non déclarés (aucun usage) |

Il n'existe **aucune API commune** à ces modèles de fondation : chaque famille a son propre paquet,
son propre format d'entrée (DataFrame long, `ndarray`, tenseurs) et sa propre gestion des
covariables. `transformers.AutoModel` n'en couvre aucune de façon uniforme.

---

## 3. Contrat commun de tous les adapters

### 3.1 Classe

- `class XxxAdapter(RegressorMixin, BaseEstimator)` (mixins avant `BaseEstimator`).
- `__init__` **ne fait que stocker** ses arguments, sous le même nom, sans validation ni attribut
  dérivé (convention sklearn, requise par `clone` et `GridSearchCV`).
- L'objet tiers passé au constructeur (modèle, forecaster, réconciliateurs, experts) n'est
  **jamais modifié**. `fit` en fait une copie ajustée dans un attribut à suffixe `_`
  (`forecaster_`, `model_`, `hrec_`, `mixture_`, `experts_`) : `sklearn.base.clone` quand l'objet
  implémente `get_params`, sinon reconstruction depuis ses paramètres ou `copy.deepcopy`.
- `get_params` / `set_params` : ceux de `BaseEstimator` dès que l'objet tiers expose
  `get_params` / `set_params` (sktime, estimateurs sklearn, réconciliateurs à vérifier). Une
  surcharge n'existe que si l'objet tiers ne les expose pas (darts), et elle doit respecter
  `clone(est).get_params() == est.get_params()` (au sens de `clone`) et le préfixe `<param>__`.
- Les composites de plusieurs estimateurs (experts de l'agrégation en ligne) exposent leurs
  paramètres imbriqués sous la forme `experts__<nom>__<param>` ; `_BaseComposition` les nommerait
  `<nom>__<param>` (comme `StackingRegressor`) : `OnlineAggregator` surcharge donc `get_params` /
  `set_params` (AD-22).
- Attributs ajustés : `n_features_in_`, `feature_names_in_` (quand `X` a des colonnes), plus les
  attributs propres à l'adapter. `check_is_fitted` fonctionne sans attribut posé dans `__init__`.
- `__sklearn_tags__` surchargé si nécessaire (par exemple `requires_y`, `allow_nan`,
  `input_tags.two_d_array`) ; pas de `_more_tags` (retiré de sklearn 1.9).

### 3.2 Données en entrée

- `X` : `pandas.DataFrame` ; `y` : `pandas.Series` (ou `DataFrame` pour une cible multiple).
- Index : `DatetimeIndex` (série temporelle) ou `MultiIndex` dont **le dernier niveau est
  temporel** et les précédents identifient l'entité (panel) — même convention que le reste de
  `tsforecast`. Les splitters de `tsforecast.crossvals` et `sklearn._safe_indexing` conservent ces
  index : l'adapter les lit, il ne les reconstruit pas.
- La validation et l'analyse d'index **réutilisent** `tsforecast` (`tsforecast.panel.utils` :
  `is_panel_data`, `get_entity_levels`, `get_entity_codes`, `check_entity_labels` ;
  `tsforecast.utils.frequency` : détection de fréquence ; `tsforecast.utils.validation`). Aucune
  réimplémentation locale.
- Les conventions pandas 3 de `main` s'appliquent (Copy-on-Write, unités de dates, dtype `str`,
  alias de fréquence actuels, clés composites par codes entiers, jamais de `apply(axis=1)`).
- Un adapter accepte des lignes dans n'importe quel ordre et des panels déséquilibrés. Une
  grille temporelle irrégulière n'est acceptée que si le modèle tiers ne l'exige pas ; sinon
  `ValueError` explicite (`check_regular_grid` de `_base`), qui renvoie vers les fonctions de
  préparation en amont de `tsforecast.utils.frequency` (`diagnose_grid`, `snap_to_grid`,
  `regularize`) et `convert_position` (AD-35).
- **Lignes finales sans cible** (AD-36) : les lignes d'entraînement d'une entité datées après sa
  dernière ligne à cible observée (au moins une cible finie, `find_trailing_rows` de `_base`) ne
  sont jamais des trous. La série des cibles s'arrête à cette dernière cible `L_e`, les pas se
  comptent depuis `L_e`, et leurs `X` sont les covariables connues des premiers pas (ignorées par un
  modèle sans covariables futures). La règle « seules les lignes postérieures à l'entraînement se
  prévoient » reste comptée depuis la dernière ligne d'entraînement `E_e` (`layout_` garde toutes
  les lignes). Entité sans aucune cible observée : `ValueError` (le mode `'row'` de darts l'ignore,
  sauf si aucune entité n'a de cible). Trou interne (cible `NaN` suivie d'une cible finie) : règles
  propres à chaque adapter, inchangées.

### 3.3 Sorties

- `predict(X)` renvoie un `numpy.ndarray` de forme `(n_samples,)` (ou `(n_samples, n_targets)`
  pour une cible multiple), **dans l'ordre des lignes de `X`**, comme un régresseur sklearn. C'est
  ce qui rend `cross_val_predict`, les scorers et `XYPipeline` corrects sans hypothèse sur l'index.
- Une méthode supplémentaire peut renvoyer une sortie riche (`predict_quantiles`, `reconcile`,
  `predict_frame`), toujours réalignée sur l'index de `X`.
- Une ligne de `X` qu'on ne sait pas prédire (entité inconnue d'un modèle local, période
  d'agrégation incomplète) lève une `ValueError` explicite par défaut ; aucun remplissage
  silencieux (ni `0`, ni `NaN` muet).
- `score` : celui de `RegressorMixin` (R²) suffit dès que `predict` respecte ce contrat.

### 3.4 Dépendances optionnelles

- Aucun module d'adapter n'importe de paquet tiers **au niveau module** : import différé dans les
  méthodes via un utilitaire commun qui lève une `ImportError` indiquant l'extra à installer.
- `tsforecast/adapters/__init__.py` importe donc directement ses classes (plus de `__getattr__`
  qui masque les erreurs) ; `import tsforecast.adapters` fonctionne sans aucune dépendance
  optionnelle.

### 3.5 Conventions de code de `main`

Toutes les règles du `CLAUDE.md` de `main` s'appliquent : commentaires internes en français
(formulations nominales), docstrings Google en anglais, en-tête de module en anglais, doctests
exécutables, autoportance, pas d'historique, constantes réutilisées depuis
`tsforecast/utils/_constants.py`, fichiers de tests ≤ ~1 200 lignes, vérification
`python scripts/check_conventions.py --rule all`.

Doctests d'un adapter : données minuscules et déterministes ; ils ne sont collectés que si le
paquet tiers est installé (voir § 7).

---

## 4. Socle commun : `tsforecast/adapters/_base.py`

Module privé partagé par tous les adapters (fixé en session 2, AD-08). Il réutilise
`tsforecast.panel.utils` (`check_entity_labels`, `get_entity_codes`),
`tsforecast.utils.frequency` (`detect_index_frequency`, `to_pandas_freq`) et
`sklearn.utils.validation.validate_data` :

- `import_optional(module, extra)` : import différé ; seule l'absence du module demandé (ou d'un
  paquet parent) devient une `ImportError` citant `pip install 'ts-forecast[<extra>]'`, toute autre
  erreur (dépendance transitive, paquet cassé) remonte telle quelle.
- `TemporalLayout` (dataclass figée) : `entity_names`, `time_name`, `entities` (clés tuple, ordre
  de première apparition ; une série = l'entité `()`), `codes` (code entier par ligne, lecture
  seule), `dates` (unité de l'entrée), `freq` (alias pandas complet ou `None`) ; propriétés
  `is_panel`, `n_entities`, `unit`. `from_index(index, *, freq=None, detect_freq=True)` refuse les
  dates non `datetime64` (dont `Period` : `to_timestamp()`), `NaT`, étiquettes d'entité manquantes,
  couples (entité, date) dupliqués et entités sur des grilles différentes ; `last_dates()` ;
  `match_entities(other)` (code de l'entité dans `self`, `-1` si inconnue). Au `predict`, passer la
  fréquence du `fit` (`freq=...`) : un test à une ligne par entité reste analysable.
- `steps_between(start, end, freq)` : pas de grille `end - start` élément par élément (grille
  `date_range` ancrée sur la première date + `get_indexer` ; multiplicateurs, ancrages, jours
  ouvrés ; date hors grille → `ValueError`). Pas de durée fixe (heures et plus fin, jours sans
  fuseau) : positions calculées en nanosecondes entières sans construire la grille, coût
  indépendant de la durée couverte (session 17).
- `entity_rank(entities)` : rang des entités dans l'ordre de leurs étiquettes (ordre des codes si
  elles ne se comparent pas, `1` et `'a'` sur un même niveau) ; ordre canonique des séries de darts
  et des lots de `FoundationModelAdapter` (déplacé de `foundation/_series.py` en session 17).
- `restore_row_order(values, source_index, target_index)` : réalignement par `get_indexer`
  (dates comparées comme instants), ligne manquante ou source dupliquée → `ValueError`.
- `check_adapter_input(estimator, X, y=None, *, reset, freq=None, detect_freq=True)` : `X`
  `DataFrame`, `validate_data(..., skip_check_array=True)` (pose ou contrôle `n_features_in_` /
  `feature_names_in_`), `y` aligné sur `X.index` (un tableau y est replacé), renvoie
  `(X, y, layout)`.
- Découpage par entité : `tsforecast.panel.utils.iter_entity_blocks` (pas de doublon dans `_base`).

Le socle est une boîte à outils, pas une classe mère obligatoire. Une classe mère commune
(`_BaseAdapter`) n'est introduite que si au moins trois adapters partagent la même logique
`fit` / `predict`.

---

## 5. Spécifications par adapter

### 5.1 `SktimeAdapter`

- Paramètres : `forecaster`. Pas de `fh` utilisateur : l'horizon absolu est construit au `predict`
  à partir des dates des lignes de `X` (`ForecastingHorizon(dates, is_relative=False)`).
- Panel : format `pd-multiindex` / hiérarchique natif de sktime (vectorisation par entité gérée par
  sktime) ; `X` et `y` convertis de la même façon.
- Usage recommandé pour le paradigme « `y` depuis `X` » : `YfromX(regressor)` et les forecasters
  qui exploitent `X` ; un forecaster purement autorégressif (`NaiveForecaster`) reste accepté et
  prévoit à travers le `gap` à partir de l'historique d'entraînement.
- Contrôler que sktime ne réclame pas `X` sur les dates du `gap` (lignes absentes de `X_test`) ; si
  c'est le cas, le documenter et lever une erreur claire plutôt que d'inventer des valeurs.
- **Réalisé en session 3 (AD-11)** : tags sktime lus sur le forecaster —
  `capability:exogenous = False` → `X` jamais transmis ; `capability:non_contiguous_X = False`
  (`SARIMAX`) → `ValueError` si `X` n'a pas toutes les dates entre la fin d'entraînement et la date
  prévue ; `requires-fh-in-fit` → `ValueError` au `fit` ; trous dans l'entraînement : `y` réindexé
  avec `NaN` pour un forecaster sans `X`, lignes telles quelles sinon, `ValueError` si
  `capability:missing_values = False`. Prévision : un appel sktime quand `X` est ignoré ou couvre
  toutes les entités ajustées à toutes les dates de test ; sinon un appel par entité via la table
  publique `forecasters_` des forecasters vectorisés ; sinon (forecaster à support panel natif) `ValueError`.
  Sur un panel, sktime ajuste un forecaster local par entité (`YfromX` = une régression par entité).
- Lignes finales sans cible (AD-36) : le forecaster est ajusté sur les lignes jusqu'à `L_e` (trous,
  entités courtes et index complet calculés sur ces lignes) ; si le forecaster lit `X`, les lignes
  finales complètent `X` au `predict` (`fh` = dates de `X` seules), dans le chemin d'un appel comme
  dans celui par entité, et le contrôle `capability:non_contiguous_X` part de `L_e` en les comptant
  présentes : `SARIMAX` franchit le gap sous forme masquée. Le message de refus renvoie vers
  `MaskUnpublishedTarget`. Entité sans cible observée → `ValueError`.
- Entité de panel à moins de trois dates d'entraînement (AD-26) : quand sktime échoue (selon le
  forecaster, l'ordre des entités et la fréquence portée par l'index), l'adapter lève une
  `ValueError` qui nomme les entités, l'erreur de sktime en cause ; les cas que sktime sait prévoir
  (`YfromX`...) restent prévus.

### 5.2 `DartsAdapter`

**Réalisé en session 4 (AD-12)** : aucun paramètre forcé, aucun avertissement ; le mode est déduit
de la configuration du modèle (`mode_`) ; pas de covariable statique.

- Paramètre : `model` (modèle darts non ajusté, jamais modifié) ; `fit` en construit des copies
  par `untrained_model()`.
- `'row'` : modèle global dont `extreme_lags == (None, 0, None, None, 0, 0, 0)` (pas de lag de
  cible ni de covariable passée, `lags_future_covariates=[0]`, `output_chunk_length=1`,
  `output_chunk_shift=0`). Ajusté sur une `TimeSeries` par **suite contiguë** de lignes de chaque
  entité (`X` en covariables futures ; trous → segments, neutre). Au `predict`, chaque suite
  contiguë de lignes de `X` est prévue depuis une série factice d'un pas, remplie de `NaN` et
  finissant juste avant elle (darts impose une série pour situer la prévision, mais n'en lit pas les
  valeurs sans lag de cible) ; un appel darts par longueur de suite. Prédiction indépendante du gap
  (prouvée par la batterie et par un test ligne seule = lot), lignes in-sample et entités inconnues
  prédites. Encodeurs `position` refusés (`ValueError`). Au `predict`, dates de `X` contrôlées sur
  la grille d'entraînement ancrée sur sa première date, dans tous les modes (session 17).
- `'global'` : autre modèle global (lags de cible, ensembles ; torch par ce chemin générique, non
  testé). Une `TimeSeries` par entité ; `X` en covariables passées / futures selon les lags du
  modèle. `'local'` : `LocalForecastingModel`, une copie par entité (`entity_models_`), `X` en
  covariables futures si le modèle les accepte. Les deux modes extrapolent : ligne `k` pas après la
  dernière date d'entraînement de l'entité = `k`-ième pas prévu ; trous d'entraînement, entité
  inconnue, ligne non postérieure à l'entraînement, covariables absentes sur le gap → `ValueError`
  explicite (aucune valeur inventée).
- Lignes finales sans cible (AD-36) : `'row'` les retire de l'ajustement (prévision inchangée) ;
  `'global'` / `'local'` ajustent les séries jusqu'à `L_e`, `covariates_` garde tout le `X`
  d'entraînement (les lignes finales couvrent le gap), pas comptés depuis `L_e`, refus des lignes
  `t ≤ E_e`. Entité sans cible observée : `ValueError` hors `'row'`, ignorée en `'row'` (`ValueError`
  si aucune entité n'a de cible).
- Ordre canonique des séries (étiquettes d'entité puis dates) : un modèle sensible à l'ordre des
  échantillons (forêt aléatoire) ne dépend pas de l'ordre des lignes.
- Classifieurs darts et objets non darts → `TypeError`.
- `get_params` / `set_params` personnalisés : `model__<clé de model_params>` et
  `model__<clé>__<param>` d'un estimateur sklearn imbriqué ; `set_params` reconstruit le modèle
  seulement si une valeur change (aller-retour stable).

### 5.3 `HierarchicalForecastAdapter`

**Réalisé en session 6 (AD-13, AD-14)** pour la cross-section, **en session 7 (AD-16, AD-17)** pour
le temporel et le cross-temporel ; combinaison par régresseur et recette des lignes indexées par origine
en **session 15b (AD-28, AD-29)** ; agrégat aux décompositions multiples en **session 15c (AD-31)** ;
découpage temporel passé dans `tsforecast.crossvals` (`PeriodOutOfSampleSplit`) en **session 15e (AD-33)**.

**Rôle** : réconciliateur. `X` contient les **prévisions de base** (une colonne par modèle de base)
et, éventuellement, des colonnes ignorées ; `y` les réalisations. `fit` construit la structure (`S`,
*tags*) de chaque copie de la hiérarchie et mémorise les lignes d'entraînement ; `predict` réconcilie
date par date les prévisions de base des lignes de `X` (prédiction indépendante du gap).

**Code** : sous-paquet `tsforecast/adapters/hierarchicalforecast/` — `adapter.py` (classe),
`_structure.py` (`parse_hierarchy`, `HierarchySpec`, `Structure`, `Decomposition`, `tree_structure` ;
numpy et pandas seuls), `_decompositions.py` (`check_decomposition_reconciler`,
`check_decomposition_intervals`, `decomposition_diagnostics`, `insert_decomposition_rows` ; numpy et
pandas seuls), `_temporal.py` (`temporal_structure`, `cross_structure`, `read_temporal_index`,
`detect_fine_frequency` sur un `TemporalLayout` ; réexporte le calendrier `TemporalSpec`,
`parse_temporal_hierarchy`, `TemporalCalendar` de `tsforecast/utils/time/hierarchy.py`, partagé avec
`tsforecast.crossvals`), `_combination.py` (`resolve_combination`, `CombinationSpec`, `fit_combination`,
`FittedCombination`, `combine` ; numpy, pandas, sklearn), `reshape.py` (`stack_nodes`, `unstack_nodes`),
`__init__.py` (réexports, repris par `tsforecast.adapters`). Le découpage en périodes complètes est
`tsforecast.crossvals.PeriodOutOfSampleSplit` (`tsforecast/crossvals/period.py`).

**API**

```python
HierarchicalForecastAdapter(hierarchy=None, reconciler=None, *, node_level=None,
                            aggregate_label="Total", model_combination=None,
                            forecast_columns=None, temporal_hierarchy=None,
                            temporal_level=None, temporal_origin=None)
fit(X, y) ; predict(X) -> ndarray (n,) ; score (R² de RegressorMixin)
reconcile(X, reconcilers=None, *, level=None, intervals_method="normality", num_samples=-1, seed=0)
diagnose(X, reconcilers=None, *, atol=1e-6) ; summing_matrix(copy=None)
stack_nodes(data, node_level="node") ; unstack_nodes(data, node_level="node")
# tsforecast.crossvals
PeriodOutOfSampleSplit(temporal_hierarchy, n_splits=2, *, test_indices=None, max_train_size=None,
                       test_periods=1, gap=0, temporal_level=None, temporal_origin=None).split(X, y=None, groups=None)
```

Attributs ajustés : `reconciler_` (copie ; `BottomUp()` si `reconciler=None`), `combiner_` (clone ajusté
du régresseur de `model_combination`, posé dans ce seul cas), `hierarchy_levels_`
(noms des niveaux, du plus agrégé au plus fin : clés d'un `model_combination` dict, valeurs possibles
de `middle_level`), `copies_` (`((),)` sans copie), `forecast_columns_`, `n_features_in_`,
`feature_names_in_`, `temporal_freq_` (grille fine d'une hiérarchie temporelle, `None` sinon) ;
privés : `_design` (mode, hiérarchies, calendrier, structure temporelle, noms des niveaux et des
copies), `_copies` (structure réconciliée, structure cross-section, positions des couples
cross-temporels, lignes d'entraînement au format hierarchicalforecast, nœuds sans ligne,
équilibre), `_shared` (structures d'une copie inconnue : arbre et/ou temporel), `_combination`,
`_intervals`.

**Format** : long côté sklearn. Une ligne par (copie, nœud, date) ; la date est le dernier niveau
d'index ; `y` est une `Series` 1-D sur **tous** les nœuds (feuilles et agrégats) ; lignes dans
n'importe quel ordre ; aucune grille régulière exigée (`check_adapter_input(..., detect_freq=False)`).

**Deux formes de `hierarchy`**

- (a) liste de listes de niveaux d'index, comme la `spec` de hierarchicalforecast
  (`[['country'], ['country', 'region']]`), triée par longueur ; l'entrée la plus longue (niveau le
  plus fin) contient tous les niveaux ; structures groupées acceptées. Une ligne d'agrégat porte
  `aggregate_label` (défaut `"Total"`, Q6) sur les niveaux qu'elle agrège ; son niveau est l'entrée
  formée de ses niveaux différents de l'étiquette (aucune entrée → `ValueError`). Nœuds **appris au
  fit**, par copie : feuilles observées, agrégats impliqués par projection sur chaque entrée (une
  ligne d'agrégat sans feuille → `ValueError`). Noms de niveaux : `"country"`, `"country/region"`.
- (b) dict `{parent: [enfants]}` sur les valeurs du niveau `node_level` (nom ou position ; défaut :
  le niveau juste avant la date) : arbre ou forêt, un parent par enfant, sans cycle, enfants uniques
  et non vides. Niveaux par profondeur : `"depth_0"`, `"depth_1"`... Feuilles éventuellement à des
  profondeurs différentes (`a = b + c`, `c = d + e`). Un nœud de `X` absent de l'arbre → `ValueError`.
  Un parent peut avoir plusieurs décompositions, `{parent: [[enfants], [enfants]]}` (session 15c,
  ci-dessous).
- Données larges (une colonne par nœud, `value_a..value_e`) : `stack_nodes` les met au format long
  (niveau de nœuds inséré avant la date ; colonnes `(variable, nœud)` → une colonne par variable),
  `unstack_nodes` revient au format large.

**Séries temporelles et panels** : les niveaux non date hors hiérarchie sont des **niveaux de copie** ;
chaque copie est une hiérarchie indépendante, réconciliée par un appel séparé avec ses propres
statistiques insample (panels déséquilibrés naturels). Série temporelle hiérarchique = une copie `()`
(index `(node, date)` ou `(country, region, date)`) ; « les entités forment la hiérarchie » = forme
(a) sans niveau de copie ; copies indépendantes = niveau(x) d'entité en tête. Copie inconnue au
`predict` : réconciliée si sa structure est connue sans données (forme (b)) et qu'aucune donnée
insample n'est requise ; sinon `ValueError`. Nœud inconnu d'une copie connue → `ValueError`.

**Structure** (`Structure`) : `S` dense `float64`, agrégats (plus agrégés d'abord) puis feuilles
(bloc identité) ; `unique_id` chaînes `"0".."n-1"` ; ordre déterministe (étiquettes triées quand
elles sont comparables), indépendant de l'ordre des lignes ; mapping ligne → nœud calculé une fois
par combinaison distincte (`TemporalLayout.entities`) puis diffusé par `layout.codes`.
`summing_matrix(copy)` l'expose, étiquetée par les nœuds.

**Agrégat aux décompositions multiples (session 15c, AD-31)**

- **Problème** : `a = b + c = d + e + f` à feuilles distinctes (PIB par les revenus et par la demande)
  n'est pas de la forme `y = S·b` à feuilles libres, mais une contrainte entre feuilles ; une structure
  groupée n'en couvre que des feuilles croisées. Références : Athanasopoulos, Gamakumara, Panagiotelis,
  Hyndman et Affan (2020, *Macroeconomic Forecasting in the Era of Big Data*, Springer, p. 689-719 :
  revenus et dépenses réconciliés séparément, deux PIB) ; Bisaglia, Di Fonzo et Girolimetto (2020,
  arXiv:2004.03864 : 95 séries, 33 contraintes `U'y = 0`, `ỹ = [I − W U (U'W U)⁻¹ U'] ŷ`) ;
  Girolimetto et Di Fonzo (*Statistical Methods & Applications*, doi:10.1007/s10260-023-00738-6 :
  représentation « structural-like » `S = [A; I]` à séries libres, FoReco `csrec(cons_mat=)`, `lcmat`).
- **Syntaxe** : une valeur de l'arbre dont tous les éléments sont des `list` est une liste de
  décompositions ; liste plate = une décomposition (`[[b, c]]` ≡ `[b, c]`) ; mélange, décomposition vide,
  étiquette non hachable, enfant répété → `ValueError` ; un nœud n'est l'enfant que d'une décomposition
  d'un seul parent (« several decompositions » / « several parents ») ; décompositions emboîtables (un
  enfant se décompose une ou plusieurs fois). Profondeur par parent unique, niveaux `depth_<d>` inchangés
  (`{niveau: colonne}` tel quel).
- **Base de séries libres** (`tree_structure`) : les premières décompositions définissent les agrégats
  depuis les feuilles ; chaque décomposition supplémentaire rend dépendante la dernière feuille sous son
  dernier enfant (premières décompositions suivies), écrite par substitution exacte (entiers en
  `float64`, dépendances résolues d'abord) ; lignes : agrégats par profondeur, feuilles dépendantes, bloc
  identité des feuilles libres ; coefficients 0 / ±1 dans tous les cas testés. Un arbre sans
  décomposition multiple garde exactement sa structure. `Structure.decompositions` (`Decomposition(label,
  parent, children)`, libellé `'a = b + c'`) liste les décompositions des parents qui en ont plusieurs
  (une entrée par nœud temporel dans la structure croisée) ; `decomposition_matrix()`.
- **Calcul** : `S` passé tel quel à hierarchicalforecast, qui ne contrôle que le bloc identité ;
  `MinTrace` calcule `P = J − J W U (U'W U)⁻¹ U'` avec `U' = [I, −A]`, donc `S P = I − W U (U'W U)⁻¹ U'`,
  projection sous contraintes valable pour tout bloc `A`, indépendante de la base.
- **Réconciliateurs** (liste blanche si un parent a plusieurs décompositions, au fit et dans `reconcile()`
  / `diagnose()`) : `MinTrace` et sous-classes (`MinTraceSparse`, `OptimalCombination`) en `ols`,
  `wls_var`, `mint_shrink`, `mint_cov`, `nonnegative=False` ; `ERM(method='closed')` (`S P ŷ = H_S Y Ŷ⁺
  ŷ`, `H_S` projecteur orthogonal sur les prévisions cohérentes). Refusés avec leur raison : `BottomUp`
  (et `reconciler=None`), `TopDown`, `MiddleOut`, `wls_struct`, `emint`, `nonnegative=True`, `ERM`
  `reg` / `reg_bu`, tout autre `HReconciler`. Intervalles `normality`, `bootstrap`, `conformal` admis ;
  `permbu` refusé.
- **Écart statistique** : feuille d'écart ajoutée à une décomposition (historique = écart observé,
  prévision de base comme les autres) ; documentation seulement, `y` jamais exigé cohérent.
- **Sorties** : `summing_matrix` avec ses −1 (colonnes = feuilles libres) ; `diagnose` insère avant
  `Overall`, pour chaque décomposition des parents qui en ont plusieurs, `coherence_residual_{mae,rmse}_
  {before,after}` de `parent − Σ enfants` (`level` = `'PIB = salaires + profits + impots'` ; en
  cross-temporel, sur tous les nœuds temporels).
- **Copies** inchangées ; **cross-temporel** : `S_cs ⊗ S_te` engendre les `Y` tels que `C_cs Y = 0` et
  `Y C_te' = 0` ; seul `MinTrace` `ols` y reste admis (insample refusé en temporel, `wls_struct` refusé).

**Colonnes et multi-modèle**

- `forecast_columns=None` : toutes les colonnes sauf les colonnes d'intervalle `<col>-lo-<niveau>` /
  `<col>-hi-<niveau>` d'une autre colonne ; une liste : ces colonnes seules, les autres ignorées.
- **Exogènes** : aucun rôle dans la réconciliation (l'agrégation `exog_vars` de hierarchicalforecast
  sert à construire les jeux des modèles de base, en amont) ; pas de paramètre `exog_vars` (Q11).
- `model_combination` : `None` (exactement une colonne), `"mean"` (moyenne ligne à ligne, comme le
  tutoriel *multi-model*), dict `{niveau: colonne}` couvrant tous les `hierarchy_levels_` (un modèle
  par niveau ; colonnes non choisies ignorées) ou **régresseur** (objet à `fit` / `predict`, commun à
  tous les nœuds ; refusé dans un dict). La combinaison s'appelle `"combined"` dans `reconcile()` / `diagnose()`
  (colonne de base de ce nom refusée) ; elle est aussi calculée sur `X_train` pour l'insample.
- **Régresseur combinateur (session 15b, AD-28)** : cloné au fit (`clone`, `copy.deepcopy` sans
  `get_params`), jamais modifié ; ajusté sur `X[forecast_columns_]` (colonnes d'intervalle et exogènes
  exclues), index intact, lignes à cible finie et prévisions de base toutes finies ; `predict` appelle
  `predict` du clone sur toutes les lignes. `OnlineAggregator('passthrough',
  pooling='per_entity')` apprend ainsi des poids par nœud (entités = niveaux d'index hors date : (copie,
  nœud), et niveau temporel dans les modes temporels) ; copie inconnue d'un arbre → poids globaux.
  `GridSearchCV` : `model_combination__<paramètre>` par `get_params(deep=True)` de `BaseEstimator`.
- Noms internes `model_<i>` / `model_combined` vers hierarchicalforecast, renommés en sortie.

**Réconciliateurs insample** : `fit` mémorise par copie `(unique_id, ds, y, modèles)` des lignes à
cible finie (ordre canonique) ; ces lignes ne sont passées à `reconcile` que si `reconciler.insample`
ou pour des intervalles `bootstrap` / `permbu` / `conformal` ; tout nœud de la copie doit alors avoir
une ligne (`ValueError` au `fit`). Avec un régresseur combinateur, la prévision combinée des lignes
d'entraînement doit être hors échantillon du combinateur : `OnlineAggregator` en passthrough la donne
par `Σ X × weights_history_` (poids d'avant la date de chaque ligne, sans ajustement supplémentaire) ;
tout autre régresseur (`OnlineAggregator` méta compris) → `ValueError` au fit (réconciliateur insample)
et dans `reconcile()` / `diagnose()` (réconciliateur insample, intervalles `bootstrap` / `permbu` /
`conformal`). `X_train` doit contenir des prévisions **hors échantillon**
produites pli par pli avec un splitter de `tsforecast` (`cross_validate(..., return_estimator=True,
return_indices=True)` puis `predict` de chaque estimateur sur ses lignes de test) :
`cross_val_predict` refuse les splitters temporels (ils ne partitionnent pas les lignes).

**Sorties**

- `predict` : moyenne réconciliée par `reconciler` (Q5 ; `GridSearchCV` :
  `param_grid={'reconciler': [BottomUp(), MinTrace(method='ols')]}`) de la combinaison, ou de la
  seule colonne.
- `reconcile(X, reconcilers=None, ...)` : `DataFrame` indexé comme `X` (même ordre, dates dans
  l'unité d'entrée), colonnes `<modèle>/<réconciliateur>` (nommage hierarchicalforecast) pour chaque
  colonne de base et `combined`, × chaque réconciliateur ; avec `level` : `-lo-<niveau>` /
  `-hi-<niveau>`, et `-sample-<i>` si `num_samples > 0`. `normality` exige les colonnes d'intervalle
  du modèle (choisies niveau par niveau pour un dict ; refus pour `"mean"` et pour une combinaison par
  régresseur) ; `bootstrap` exige plus
  de dates d'entraînement que de dates à réconcilier (`ValueError` explicite).
- `diagnose(X, reconcilers=None, atol=1e-6)` : diagnostics de hierarchicalforecast (`level`,
  `metric`, une colonne par `<modèle>/<réconciliateur>`), niveaux de copie en tête sur un panel.
- `level`, `intervals_method`, `num_samples`, `seed` et les diagnostics sont des arguments de ces
  méthodes, pas des paramètres du constructeur ; `is_balanced` est calculé en interne.

**Invariants** : `reconcile` de hierarchicalforecast est appelé par copie, sur un objet
`HierarchicalReconciliation` local et des **copies profondes** des réconciliateurs (et une copie de
`level`) : ni le réconciliateur du constructeur, ni `reconciler_`, ni aucun attribut ajusté ne sont
modifiés par `predict`, `reconcile` ou `diagnose`. Sortie réalignée par clés `(unique_id, ds)`.

**Erreurs explicites** : `fit` — `hierarchy` absente ou mal formée, niveau inconnu, `node_level`
avec une liste, `aggregate_label` manquant, `y` non 1-D, colonnes de base invalides ou non
numériques, `model_combination` invalide, `reconciler` non `HReconciler` (`TypeError`), réconciliateur
strict (`TopDown`, `MiddleOut`) sur structure groupée ou feuilles hors du niveau le plus fin,
`middle_level` inconnu, nœud sans ligne pour un réconciliateur insample, réconciliateur dépendant des
feuilles libres d'un agrégat à plusieurs décompositions (et `permbu` dans `reconcile`). `predict` — nœud ou copie
inconnus, date sans tous les nœuds de sa copie, prévision de base non finie, colonnes différentes du
fit. Modes temporels, en plus : `temporal_hierarchy` mal formée, `temporal_level` /
`temporal_origin` sans hiérarchie temporelle ou invalides, `node_level` sans `hierarchy`, étiquette
temporelle inconnue, agrégat mal daté, grille fine indétectable ou ne pavant pas les périodes,
réconciliateur ou intervalles insample (fit, `reconcile`, `diagnose`) ; au predict, période
incomplète.

**Modes temporel et cross-temporel (session 7, AD-16, AD-17)**

- **Modes** (déduits au fit) : cross-section (`temporal_hierarchy=None`), **temporel**
  (`hierarchy=None`, `temporal_hierarchy={...}` : tout niveau non temporel et non date est un niveau
  de copie, une série = une copie), **cross-temporel** (les deux).
- **Index** : `(copie..., nœud..., niveau temporel, date)`. `temporal_level` (nom ou position ;
  défaut : niveau juste avant la date) porte le nom du niveau temporel de chaque ligne (clés de
  `temporal_hierarchy`) ; `hierarchy` / `node_level` sont lus sur les autres niveaux (`node_level`
  par défaut : niveau précédant le niveau temporel). Étiquette inconnue → `ValueError`.
- **`temporal_hierarchy`** (format hierarchicalforecast) : `{nom: nombre de pas fins}`, entiers
  positifs distincts, un niveau à `1` (grille fine), chaque valeur divise la plus grande `m`
  (niveaux non emboîtés entre eux admis : 12/4/3/1 → structure groupée). Niveaux triés du plus
  agrégé au plus fin ; `hierarchy_levels_` = noms temporels (temporel) ou `'<cs>//<te>'`
  (cross-temporel, convention `get_cross_temporal_tags`) : clés de `model_combination`.
- **Grille fine et calendrier** : fréquence détectée au fit sur les seules lignes du niveau fin
  (`temporal_freq_`, réutilisée au predict ; indétectable → `ValueError`). Période du niveau le plus
  agrégé = fréquence fine × `m` (`'12MS'`, `'4QE-DEC'`, `'24h'`) alignée par
  `get_period_boundaries` sur l'époque Unix (années civiles pour `MS`/`ME`×12 et `QS`/`QE`×4, jours
  pour `h`×24) ou sur `temporal_origin` (exercices fiscaux, semaines du lundi, périodes d'origines).
  Une période doit contenir exactement `m` dates de la grille fine (`B`×5, `2MS` déphasé →
  `ValueError`). Nœud `j` d'un niveau de `n` pas = pas `[j·n, (j+1)·n)` de la période, nommé
  `'<niveau>-<j+1>'`.
- **Datation** (Q7, Q10) : grille étiquetée par le début (`S`, et `D`, `h`, `B`, `min`) → premier
  pas fin du nœud ; par la fin (`E`, et `W-<jour>`) → dernier pas fin. Agrégat daté autrement →
  `ValueError` (au fit comme au predict). Contrairement à `aggregate_temporal` (périodes comptées
  depuis la première date de chaque série du jeu passé, agrégat daté par sa dernière date), les
  périodes sont calendaires et communes à toutes les séries : pas d'`aggregation_type`.
- **Moteur** : colonne de réconciliation = (copie, début de période du niveau le plus agrégé) au lieu
  de la date ; `S_te` d'**une** période, fixée au fit. Pour tout réconciliateur non insample
  (`BottomUp`, `MinTrace` `ols` / `wls_struct`, `TopDown` `forecast_proportions`), `P` ne dépend que
  de `S` et la matrice d'un horizon de `p` périodes est `I_p ⊗ S_te` : réconcilier période par
  période est identique, aucun `S` propre à l'horizon, rien recalculé ni modifié au predict. Appel à
  `reconcile` en mode non temporel (`unique_id` = nœud, `ds` = début de période), comme la
  cross-section.
- **Périodes complètes** : au predict, chaque période de chaque copie contient tous les nœuds
  (temporels, ou cs × temporels) → sinon `ValueError` (« incomplete period »). Au fit, aucune
  exigence (aucune donnée insample lue ; `y` validé mais non lu).
- **Insample refusés** : réconciliateur `insample` (`mint_shrink`, `wls_var`, `ERM`...) au fit et
  dans `reconcile()` / `diagnose()` ; intervalles `bootstrap` / `permbu` / `conformal` → `ValueError`.
  `normality` fonctionne (colonnes `-lo-` / `-hi-` de `X`).
- **Splitters** (session 15e, AD-33) : `PanelOutOfSampleSplit` compte `test_size` lignes **par
  entité** depuis une date ; ici entité = (nœud, niveau temporel) : un niveau annuel a une ligne par an
  et un agrégat daté en fin de période n'a pas la date de début → plis incomplets, refusés au predict.
  Avec `test_size='YE'`, un splitter générique teste des années complètes, mais ne lit que la date de
  chaque ligne : il ne peut pas écarter un agrégat daté du début de sa période qui chevauche le gap.
  `tsforecast.crossvals.PeriodOutOfSampleSplit` (splitter sklearn : `split` générateur,
  `get_n_splits`, clonable) découpe `n_splits` blocs adjacents de `test_periods` périodes complètes
  finissant à la dernière période de `X` (même calendrier que l'adapter) ; entraînement = lignes dont le
  nœud se termine au moins `gap + 1` pas fins avant le test (un agrégat qui chevauche le gap n'entre
  pas). `cv=` de `cross_val_score` / `GridSearchCV`, imbricable dans `cross_validate`. Aligné sur
  l'alias de période (AD-34) : dernière période écartée si aucune série ne la couvre entièrement, série
  incomplète d'une période testée signalée et non testée, `test_indices` (dates), `max_train_size` en pas
  fins.
- **Entraînement en périodes incomplètes** : admis. La réconciliation temporelle ne lit aucune ligne
  d'entraînement ; une étape XY retirant au fit les périodes incomplètes ne servirait qu'à des
  réconciliateurs temporels insample (refusés). Documenté (concepts crossvals et adapters, tutoriel).
- **Lignes indexées par origine** (Q14, AD-29) : l'agrégation porte sur les dates de l'index, donc sur
  les origines ; la ligne « année » somme les cibles des origines de l'année. Pour des années **cibles**
  civiles avec un horizon de `h` pas : `temporal_origin` = début d'une période cible − `h` pas de la
  grille fine, même valeur passée à `PeriodOutOfSampleSplit` (prouvé par un test : mêmes prévisions qu'avec
  l'index par date cible), ou indexation par date cible en amont, équivalente pour la seule
  réconciliation (même gap en lignes). Aucun paramètre d'horizon (AD-01). Recette et exemple exécuté
  (grille mensuelle, `h = 2`) dans la page concept et le tutoriel.
- **Raison du refus insample en temporel** : hierarchicalforecast ne l'implémente pas en temporel, et
  l'unité d'observation y est la période du niveau le plus agrégé (covariance des 17 nœuds d'une année
  estimée sur un vecteur d'erreurs par année d'entraînement) ; ce n'est pas une question de fuite.
- **Cross-temporel** : pas de méthode native en 1.5.3 (`get_cross_temporal_tags` ne fait que croiser
  les noms ; le tutoriel fait une passe temporelle **sur les prévisions de base**, cohérente dans la
  seule dimension temporelle). Une passe unique sur `S_ct = S_cs ⊗ S_te` par copie (lignes
  réordonnées : agrégats groupés par niveau croisé, bloc identité `(feuille cs, pas fin)` en bas) :
  `ỹ = S_ct P ŷ` vérifie toutes les contraintes des deux dimensions. Pour `BottomUp`, `ols`,
  `wls_struct`, `P_ct = P_cs ⊗ P_te` : deux passes enchaînées (dans un ordre ou l'autre) donnent le
  même résultat (test numérique pour `ols`) ; pour `MinTrace(nonnegative=True)` (programme
  quadratique) elles ne commutent pas et seule la passe unique est cohérente. `TopDown` /
  `MiddleOut` refusés (un nœud `(feuille, trimestre)` a deux parents) ; accepté en temporel seul sur
  des niveaux en chaîne (12/3/1). Copie inconnue : acceptée pour un arbre ou en temporel seul,
  refusée pour une hiérarchie de niveaux d'index.
- `summing_matrix(copy)` : `S_te` (index des nœuds temporels, nommé comme le niveau temporel) ou
  `S_ct` (`MultiIndex` nœud cs + nœud temporel), d'une période.

### 5.4 Agrégation d'experts en ligne native (BOA, MLpol)

**Décision du 2026-11-26 (AD-18)** : plus d'`OperaAdapter` ni de dépendance à opera (non publié sur
PyPI, inactif depuis 2024). Les algorithmes sont implémentés dans `tsforecast`. AgACI de MAPIE n'en
tient pas lieu : il agrège des bornes d'intervalles d'ACI, pas des prévisions de modèles hétérogènes,
et MAPIE 1.6.0 ne l'implémente pas (§ 2.3). **Implémenté en session 10 (AD-22).**

**Emplacement** : ce n'est pas un adapter (aucun paquet tiers) : sous-paquet `tsforecast/ensemble/`,
qui réexporte `OnlineAggregator` et `Loss`.
- `_algorithms.py` : noyau pur, numpy seul. `Loss` / `make_loss` (`"mse"`, `"mae"`, `"pinball"` de
  niveau `quantile`, ou `Loss(value, gradient)`) ; `excess_losses(weights, experts, y, loss,
  gradient)` : excès de perte de chaque expert sur le mélange, linéarisé
  (`loss'(p, y)·(x_k − p)`) ou non (`loss(x_k, y) − loss(p, y)`), **moyenné sur les lignes du tour** ;
  états figés `BOAState`, `MLpolState` ; registre `ALGORITHMS = {nom: (init, weights, update)}` de
  fonctions pures `(état, excès) -> état` ; `run(algorithme, état, experts, y, tours, perte, gradient)`.
  Le même noyau servira à AgACI (perte pinball) sans changement.
- `online.py` : `OnlineAggregator(RegressorMixin, MetaEstimatorMixin, BaseEstimator)`.

**Algorithmes** (paramètre `aggregation`), fidèles aux articles (choix de l'utilisateur, AD-22) :
- `"BOA"` — procédure entièrement adaptative de Wintenberger (2017) : `π_k ∝ η_k·exp(−η_k·L_k)·π_0k`
  (avant le premier tour : `π_0`) ; à chaque tour, étendue `E = 2^(k+1)` avec `2^k ≥ max|ℓ|`,
  `k ≥ −20` ; `L += ½(ℓ(1 + η_{t−1}ℓ) + E·1{η_{t−1}ℓ > ½})` ; `η = min(1/E, sqrt(log(1/π_0)/Σℓ²))`.
- `"MLpol"` — Gaillard, Stoltz et van Erven (2014) : `p_k ∝ η_k·(R_k)₊`, regrets `r = −ℓ`, taux à
  étendue inconnue d'opera R `1/η += r² + B_t² − B_{t−1}²` parti de `1/η = 0` (invariant d'échelle) ;
  tant qu'aucun regret n'est positif, poids `init_weights` (uniformes par défaut).
- **Écarts d'opera-python (commit `9f82033`), non reproduits** : BOA avec `E = 2^k`, cumul régularisé
  avec `η_t` au lieu de `η_{t−1}`, terme correctif `+E·1{ηr > ½}` sur le regret (signe et sens
  inversés), a priori ignoré (`log(1/K)`), compteurs démarrés à `2^-20` ; MLpol avec `1/η` démarré à
  `2^20` (dépend de l'échelle de `y`). Écart mesuré sur le jeu de référence (8 tours, 3 experts) :
  jusqu'à 0,20 sur un poids et 0,13 sur une prévision pour BOA.

**Modes** :
1. **méta-estimateur** : `experts=[("ridge", Ridge()), ...]`, paramètres imbriqués
   `experts__<nom>__<param>` (et `experts__<nom>` pour remplacer un expert). `fit` :
   1. prévisions **hors échantillon** des experts (un clone par couple expert × pli, `joblib`
      `n_jobs`). `cv` entier (défaut 5) : les `cv` derniers blocs de `n_dates // (cv + 1)` dates
      consécutives, communs aux entités, chacun prévu par des experts ajustés sur toutes les dates
      antérieures (fenêtre croissante, sans gap) — un splitter de panel de `tsforecast` compte
      `test_size` en lignes par entité, ses plis se chevauchent dès qu'il y a des trous. Ou un
      splitter fourni (lignes présentées triées entité puis date ; plis chevauchants → `ValueError`) ;
      les lignes de la première fenêtre ne sont pas agrégées ;
   2. agrégation séquentielle dans l'ordre des dates ;
   3. réajustement des experts sur tout l'entraînement (`experts_`).
2. **`experts="passthrough"`** : les colonnes de `X` sont des prévisions d'experts ; toutes les lignes
   sont agrégées.

- **Tours par date** : en `pooling="global"`, les lignes d'une même date forment un tour (mêmes poids,
  excès de perte moyen) : traiter A puis B ferait lire `y_A(t+h)` pour pondérer B à la même origine ;
  le résultat ne dépend pas de l'ordre des entités. `"per_entity"` : une agrégation par entité, plus
  la globale, toujours tenue, dont les poids prévoient une entité inconnue. Sur une série, les deux
  sont identiques (pas d'`entity_weights_`).
- `predict` : poids finaux, jamais mis à jour ; `ndarray` dans l'ordre des lignes de `X`.
- `partial_fit(X, y)` : `fit` si non ajusté ; sinon lignes toutes postérieures à `last_date_` (règle
  globale, y compris en `per_entity` : l'agrégation globale reste chronologique), experts non
  réajustés, entité nouvelle partie de l'état initial ; `fit(A)` puis `partial_fit(B)` en passthrough
  = `fit(A ∪ B)` (testé) ; algorithme changé depuis `fit` → `ValueError`.
- Attributs : `weights_` (`Series` globale), `entity_weights_` (`DataFrame` entité × expert, per_entity
  sur un panel), `weights_history_` (poids de chaque ligne agrégée avant sa cible, ordre
  chronologique), `target_history_` (cibles de ces lignes), `oos_predictions_` (méta et passthrough, AD-32), `experts_`, `expert_names_`, `prior_`, `state_`,
  `entity_states_`, `entity_names_`, `last_date_` (unité de l'entrée).
- **Coût** : `n_experts × (n_plis + 1)` ajustements par `fit` en mode méta, × plis externes en
  validation croisée, × candidats en `GridSearchCV` (3 experts, `cv=5`, 5 plis, 10 candidats : 900).
  Moyens : moins de plis internes, `max_train_size` d'un splitter fourni, `n_jobs`, et pour régler
  l'agrégation seule, passthrough sur `oos_predictions_` (aucun réajustement ; même résultat, testé).
- **Fuite** : les poids finaux ne lisent que des cibles d'entraînement ; avec `h > 1`, l'historique
  interne des poids est un chemin en ligne idéalisé (documenté).
- **Oracles et regret (AD-32)** : `oracle_report(forecasts, y, prediction=None, *, loss, quantile,
  pooling)` (`oracle.py`, rend un `OracleReport` figé : `weights` oracle × expert, `losses` cumulées par
  date avec `aggregation` puis `expert` / `convex` / `linear`, `regrets` = agrégation − oracle, `loss`) et
  `OnlineAggregator.oracle_report()` sur la séquence d'entraînement (`oos_predictions_`, tenu aussi en
  passthrough, `target_history_`, prévision `Σ prévisions × weights_history_`). Noyau `_oracles.py`
  (numpy + scipy) : une date = un tour de perte moyenne (poids de ligne `1/n_t`) ; `mse` linéaire par
  `lstsq`, convexe par réduction exacte à un NNLS (`w = u/Σu`, `[B; s·1ᵀ]u = [0; s]`, `B = √c(X − y1ᵀ)`) ;
  `mae` / `pinball` par programme linéaire HiGHS ; `Loss` fournie par SLSQP puis L-BFGS-B
  (`ConvergenceWarning`), choix du solveur par le type de `loss`. Oracles fixés sur toute la séquence ;
  en `per_entity`, une séquence par entité (index `(entité..., oracle)` et `(entité..., date)`).
- **Vérification** : valeurs de référence calculées une fois avec opera-python dans un environnement
  jetable du scratchpad, recopiées en littéraux dans `tests/unit/ensemble/test__algorithms.py` (BOA
  et MLpol × `mse` / `mae` × avec / sans gradient, 8 tours, 3 experts) : MLpol par opera tel quel,
  l'état initial d'opera (`1/η = 2^20`) injecté dans le noyau ; BOA par une copie d'opera corrigée des
  trois lignes ci-dessus, `η_0 = Σℓ²_0 = 2^-20` injectés ; écart ≤ 1e-14 en relatif. Propriétés :
  tours calculés à la main, simplexe, invariance d'échelle, pinball(0,5) ≡ mae, convergence vers
  l'expert dominant, regret moyen décroissant sur une séquence alternée. Batterie de contrat (deux
  cas, `native_reference=None` : les littéraux en tiennent lieu).

### 5.5 Modèles de fondation (Hugging Face) : `FoundationModelAdapter`

**Réalisé en session 12 (AD-23)** : adapter, protocole, registre, backends `chronos` (Chronos-2 et
Chronos-Bolt) et `callable`. **Session 13 (AD-24)** : backends `timestral` et `t0`, sans changement
du protocole.

Il n'existe pas d'API commune (§ 2.3). D'un côté, un **adapter** unique porte toute la logique
sklearn et `tsforecast` : index, panels, calcul des pas, absence de fuite, quantiles et lots. De
l'autre, des **backends** minces traduisent une requête en appel au paquet tiers ; le churn de
l'écosystème leur est confiné.

```
tsforecast/adapters/foundation/
├── __init__.py          # réexports (repris par tsforecast.adapters pour l'adapter et le registre)
├── adapter.py           # FoundationModelAdapter
├── protocol.py          # BackendCapabilities, ForecastRequest, ForecastResult, ForecastBackend, same_level
├── registry.py          # register_backend, available_backends, resolve_backend, load_backend, clear_model_cache
├── _series.py           # grilles par entité, fenêtres futures, rang des entités, niveaux de quantiles (numpy, pandas)
└── backends/
    ├── callable.py      # CallableBackend : tout modèle branché par une fonction
    ├── chronos.py       # ChronosBackend, load_chronos (Chronos-2, Bolt ; T5 refusé)
    ├── timestral.py     # TimestralBackend, load_timestral
    ├── t0.py            # T0Backend, load_t0
    └── _tensors.py      # conversions tableau en lecture seule <-> tenseur, communes
```

**Protocole** (`protocol.py`)
- `BackendCapabilities` (figée) :
  - `past_covariates`, `known_covariates` ;
  - `missing_values` : NaN acceptés dans le contexte et les covariables ;
  - `multivariate` : sinon, une série par cible ;
  - `max_context` : tronqué par l'adapter ;
  - `max_prediction_length` : au-delà, `ValueError` ;
  - `quantile_levels` : niveaux appris, ou `None` pour tout niveau de ]0, 1[ ;
  - `interpolates_quantiles` : si `False`, l'adapter demande les niveaux appris qui encadrent la
    demande et interpole linéairement.
- `ForecastRequest` (figée) : une requête = une longueur de prévision commune.
  - `context` : un tableau `(n_cibles, T_i)` par série, longueurs libres, plus ancien d'abord,
    NaN = manquant ; la dernière colonne est la dernière date d'entraînement ;
  - `prediction_length`, `quantile_levels` (croissants) ;
  - `past_covariates` : un tableau `(C_p, T_i)` par série ;
  - `known_covariates` : un tableau `(C_k, T_i + H)` par série, NaN = inconnu ;
  - noms des covariables, `freq`, `options` (les `predict_kwargs`, figés) ;
  - les tableaux sont des **vues en lecture seule** : un backend ne peut pas altérer les contextes
    mémorisés.
- `ForecastResult(quantiles)` : forme `(n_séries, n_cibles, H, n_niveaux)`, contrôlée par l'adapter
  (forme et valeurs finies, sinon `ValueError` qui nomme le backend).
- `ForecastBackend` (`Protocol`, `runtime_checkable`) : un attribut `capabilities` et une méthode
  `predict(request)`, sans état entre deux appels.
- Couverture des familles :
  - Chronos-2 : dicts ; le passé des covariables connues va dans `past_covariates`, leurs pas
    prévus dans `future_covariates` ;
  - Bolt : tenseurs 1-D ;
  - Timestral : un appel par requête ; les séries courtes sont remplies à gauche par NaN jusqu'à la
    plus longue, covariables comprises ; `known_covariates (B, C, T+H)` telles quelles ; l'adapter
    demande les niveaux appris encadrants (`interpolates_quantiles=False`) ;
  - t0 : un `TimeSeries` par série (cibles puis covariables passées comme variables du contexte,
    covariables connues en `future_covariates`), `TimeSeries.batch`, un seul `predict` par requête ;
    au-delà de `max_horizon` (1 024 pas), un appel par longueur de contexte ; `quantile_levels=None`.

**Registre et cache** (`registry.py`)
- `register_backend(name, load, *, prefixes, package, extra, replace=False)`. `load` a la forme
  `(model_id, *, device, **backend_kwargs)`.
- Backends enregistrés à l'import du module, sans importer leur paquet :

  | nom | préfixes | paquet | extra |
  |---|---|---|---|
  | `chronos` | `amazon/chronos`, `autogluon/chronos` | `chronos` | `adapters-chronos` |
  | `timestral` | `mistralai/timestral-` | `timestral` | aucun : `requirement=TIMESTRAL_REQUIREMENT` (AD-27) |
  | `t0` | `theforecastingcompany/t0-` | `t0` | `adapters-t0` |
- Résolution :
  - `backend` est un nom enregistré (cas d'un chemin local) ;
  - sinon, le préfixe de `model_id` le plus long gagne, sans tenir compte de la casse ;
  - inconnu : `ValueError` qui liste les préfixes.
- `backend` peut aussi être un **objet** backend : il est utilisé tel quel, sans cache, et
  `model_id` doit valoir `None`.
- Cache du processus :
  - clé `(nom, model_id, device, backend_kwargs figés)`, verrou de chargement ;
  - valeur non hachable dans `backend_kwargs` : `ValueError` ;
  - `clear_model_cache()` libère les modèles ;
  - le paquet est contrôlé par `import_optional` **avant** le cache, donc un paquet manquant est
    signalé même si le modèle est déjà chargé.
- Interaction avec sklearn :
  - le modèle chargé n'est ni un paramètre ni un attribut ajusté. Le `fit` mémorise les arguments
    de chargement, et le `predict` relit le cache, ou recharge dans un processus neuf ;
  - `clone`, `pickle` et `return_estimator=True` ne copient donc jamais les poids (testé) ;
  - un `set_params` après le `fit` ne change pas le modèle utilisé par `predict` ;
  - avec `n_jobs=1`, un chargement sert à tous les plis et candidats de même clé (testé à travers
    `cross_val_score` et `GridSearchCV`) ;
  - avec `n_jobs>1`, une copie par processus, et les threads de torch se concurrencent :
    déconseillé (docstring).

**API**

```python
FoundationModelAdapter(model_id=None, *, backend=None, context_length=None, quantile=0.5,
                       covariates="auto", device="cpu", batch_size=None,
                       backend_kwargs=None, predict_kwargs=None)
fit(X, y) ; predict(X) -> ndarray ; predict_quantiles(X, quantile_levels=(0.1, 0.5, 0.9)) -> DataFrame
```

Attributs ajustés : `backend_name_`, `capabilities_`, `covariates_` (`'known'`, `'past'` ou
`None`), `context_length_`, `context_` (un tableau `(n_cibles, T_e)` en lecture seule par entité),
`context_covariates_`, `layout_`, `target_names_`, `n_features_in_`, `feature_names_in_`.

**Sémantique**
- `fit` : aucun entraînement.
  - Le modèle est chargé par le cache et ses capacités sont lues.
  - Grille de chaque entité, de sa première date à sa dernière cible observée `L_e` (AD-36) ; trous
    et cibles NaN internes en NaN ; seuls les `min(context_length, max_context)` derniers pas sont
    gardés. En mode `'known'`, les covariables des lignes finales sans cible sont rangées par entité
    (`_trailing_covariates`, NaN sur une date sans ligne).
  - `ValueError` dans ces cas : grille irrégulière, entité sans valeur observée dans son contexte,
    NaN pour un modèle qui les refuse, valeurs infinies, covariables non numériques, `quantile` hors
    de la plage apprise.
  - `covariates='auto'` donne `'known'` si le modèle l'accepte, sinon `'past'`, sinon `None`, sans
    avertissement. Une valeur explicite non prise en charge lève une `ValueError`.
- `predict` : **un appel par pas**.
  - Une ligne à `k` pas (`steps_between` depuis la dernière cible observée de son entité) reçoit le
    dernier pas d'une prévision de longueur `k` ; une ligne datée au plus à la dernière date
    d'entraînement est refusée ; `max_prediction_length` se compte depuis `L_e`.
  - En mode `'known'`, cette prévision reçoit les covariables du contexte, puis celles des lignes
    finales sans cible et les lignes de X de l'entité aux pas 1..k. Un pas absent des deux est NaN,
    jamais une valeur inventée. Si le modèle refuse les NaN : `ValueError` (message renvoyant vers
    `MaskUnpublishedTarget`) ; s'il les accepte, un pas sans aucune covariable connue lève un
    `UserWarning` qui nomme ses dates et renvoie vers `MaskUnpublishedTarget` (seul cas où les
    covariables du gap seraient perdues sans signal ; filtre `IGNORE_UNKNOWN_STEPS` des tests qui
    franchissent un gap volontairement).
  - Une ligne lit donc X de son origine et des lignes antérieures de son entité, **jamais d'une
    origine postérieure**.
  - Sans covariables connues, la prévision d'une ligne ne dépend pas des autres lignes de X (testé
    sur Chronos-2 : ligne seule = lot à 1e-5 près).
  - Mise en lots : groupes par `k`, entités dans l'ordre de leurs étiquettes (indépendant de l'ordre
    des lignes), lots d'au plus `batch_size` séries ; nombre d'appels `Σ_k ⌈n_k / batch_size⌉`.
  - `ValueError` dans ces cas : entité inconnue, ligne non postérieure à l'entraînement, `k >
    max_prediction_length`.
  - Plusieurs cibles : jointes si `multivariate`, sinon une série par (ligne, cible).
- Quantiles :
  - `predict` renvoie le niveau `quantile` (médiane par défaut ; aucune famille n'a de vraie
    moyenne) ;
  - `predict_quantiles(X, quantile_levels)` renvoie un `DataFrame` indexé comme X, une colonne
    `float64` par niveau (nom `quantile`), ou des colonnes `(target, quantile)` pour plusieurs
    cibles. Les niveaux sont un argument de méthode, pas du constructeur (principe d'AD-13) ;
  - niveaux uniques dans ]0, 1[ et dans la plage apprise, sinon `ValueError` (au lieu du bornage
    silencieux de Chronos) ;
  - croisements non corrigés.
- `GridSearchCV` ne règle que l'inférence : `model_id`, `context_length`, `quantile`, `covariates`,
  `device`, `backend__<param>` d'un objet backend qui expose `get_params` (`CallableBackend` :
  `backend__function`, capacités).

**Mesures sur `autogluon/chronos-2-small`, CPU, session 12**
- Premier chargement : 54 s, téléchargement compris. `predict` de 9 lignes (3 entités, pas 3 à 5,
  covariables connues) : 0,11 s.
- **Un appel unique lit le futur** : X modifié au pas 5 d'une prévision de 5 pas change le pas 3 de
  0,14. D'où l'appel par pas.
- **La longueur de prévision change les prévisions** au-delà d'un patch de sortie (16 pas) : le
  pas 3 vaut −0,502 avec `H = 3` et −0,543 avec `H = 20`.
- En mode `'known'`, prédire une ligne seule ou avec ses lignes antérieures diffère, jusqu'à 3,0 sur
  le jeu de la batterie (`y = 2·x1 − x2`, apprentissage en contexte) : c'est l'information
  disponible à l'origine de la ligne.
- Règle 11 : quantiles égaux au pipeline appelé directement, à `rtol = 1e-5` (Chronos-2 avec et
  sans covariables, Bolt).

**Capacités déclarées**

| | Chronos-2 | Bolt | Timestral | t0 |
|---|---|---|---|---|
| covariables passées / connues | oui / oui | non | selon la configuration chargée (oui / oui pour 5M) | oui / oui |
| plusieurs cibles | oui | non | oui | oui |
| contexte maximal | 8 192 | 2 048 | 32 768 (`max_context`) | aucun |
| horizon maximal | aucun | aucun | aucun | aucun |
| niveaux | appris, interpolés | appris, interpolés | appris seulement (interpolés par l'adapter) | tout niveau de ]0, 1[ |

**Options par défaut des paquets, conservées** (`predict_kwargs` les change) : Timestral applique
`symmetric_averaging` et `clip_nonnegative` ; t0 n'applique aucun de ses quatre ajustements (sa
documentation recommande de les activer tous) mais ignore une covariable connue constante sur le
contexte (`drop_constant_covariates`).

**Mesures sur `Timestral-5M` et `t0-gamma`, CPU, session 13**
- Timestral-5M (21 Mo) : chargement 9 s, téléchargement compris ; un appel de 40 à 60 pas : 0,02 s ;
  64 séries de 512 pas : 0,26 s.
- t0-gamma (1 Go) : premier chargement 382 s, téléchargement compris ; pic mémoire 1,85 Go par
  exemplaire ; un appel d'une série de 60 pas : 0,05 s ; 32 séries de 512 pas : 1,35 s.
- **Lecture du futur dans un appel unique**, comme Chronos-2 : X modifié au pas 5 d'une prévision de
  5 pas change le pas 3 de 0,30 (Timestral) et 0,09 (t0). L'appel par pas reste nécessaire.
- Sans covariables, le pas 3 ne dépend pas de la longueur de prévision (H = 3, 20, 32, 40), à
  l'arrondi près.
- Lot rempli contre série seule : écart relatif ≤ 1e-5 (Timestral, y compris sur deux blocs) et
  ≤ 1e-4 (t0, une passe). **t0 au-delà de 1 024 pas** : dans un lot de longueurs inégales, la série
  courte s'écarte de 14 % de sa prévision seule, d'où un appel par longueur.
- Règle 11 : quantiles égaux au paquet appelé directement (`rtol` 1e-5 Timestral, 1e-4 t0 ; 1e-6 avec
  `batch_size=1`) : séries et panels déséquilibrés, covariables connues, passées et absentes, cibles
  multiples, options, horizons longs.

**Limites et coût** (ce qu'il vaut mieux ne pas promettre)
- Le `fit` n'apprend rien. La validation croisée mesure un modèle figé ; régler `context_length` sur
  peu de plis sur-apprend les plis.
- Le modèle extrapole la série des lignes indexées par origine sans en voir les dates : le calendrier
  n'entre que par X. La stratégie directe (un estimateur par `h`) refait l'extrapolation de la même
  série décalée.
- En pseudo-temps réel, le contexte s'arrête `gap` pas avant l'origine ; X est l'information
  récente. Avec le `gap` du splitter, les lignes du gap, absentes de X, sont déclarées inconnues ;
  avec `MaskUnpublishedTarget` et un splitter à `gap=0` (AD-36), leurs covariables sont lues comme en
  temps réel.
- Pas de prédiction in-sample, ni d'entité sans historique. Les grilles irrégulières sont refusées.
- Coût d'une validation croisée : `n_plis × n_candidats × Σ_k ⌈n_k/batch⌉` passes avant, `fit`
  quasi gratuit, un chargement par processus et par clé. Un test long multiplie les appels (365
  lignes journalières → 365 appels).
- Pas d'égalité bit à bit entre périphériques, versions ou révisions de poids (`revision=` dans
  `backend_kwargs` les fige). Pas d'intervalles calibrés, pas de gain garanti par les covariables.
- Non couverts : GPU (non testé), *fine-tuning* (hors périmètre), Chronos-T5 (refusé, inférence par
  tirages), covariables catégorielles (X numérique seulement).
- Licences (docstrings) : Chronos et t0 Apache-2.0 ; Timestral : paquet Apache-2.0, **poids
  « Modified MIT » interdits à qui travaille pour une entreprise de plus de 20 M$ de chiffre
  d'affaires mensuel** (licence commerciale de Mistral). Le registre ne contrôle rien : c'est à
  l'utilisateur de le vérifier.
- t0 : au-delà de 1 024 pas, le quantile d'un niveau dépend aussi des autres niveaux demandés
  (mesuré sur 1 200 pas : niveaux 0,1 et 0,9 seuls contre demandés ensemble, écart de 1 à 6 % de
  l'intervalle 0,1–0,9 ; médiane inchangée à l'arrondi près), donc `predict` et `predict_quantiles`
  peuvent différer ; prévision non finie remplacée par 0 par le
  paquet, que le contrôle de l'adapter ne peut donc pas voir ; option de chargement mal orthographiée
  ignorée en silence.
- Modèles non testés : Timestral 28M, 123M, 209M ; t0-beta, t0-alpha. Exports ONNX de t0 non pris en
  charge. Covariables catégorielles de Timestral non exposées (X numérique seulement).

**Tests** :
- support :
  - `tests/support/forecast_backends.py` : `DriftBackend`, factice et déterministe ; ses capacités
    sont des paramètres, et il somme **toutes** les covariables connues reçues après le contexte,
    comme un modèle qui lirait le futur. Aussi `RecordingBackend` et `counting_loader` ;
  - cas `foundation_drift_case` et `foundation_chronos_case` (`adapter_cases.py`) ;
  - références `drift_reference` (calculée à la main) et `chronos_reference` (un `predict_quantiles`
    par ligne), dans `native_references.py` ;
- `tests/unit/adapters/foundation/` : `test_adapter.py` (batterie complète et scénarios à valeurs
  exactes), `test_registry.py`, `test_protocol.py`, `test__series.py`, `backends/test_callable.py`,
  `backends/test_chronos.py` ;
- `test_chronos.py` contient la correspondance hors ligne (paquets `chronos` et `torch` simulés) et
  le réel, marqué `slow` et `network` : batterie, règle 11 sur tous les niveaux, Bolt-tiny, X
  postérieur jamais lu, ligne seule = lot ; `test_timestral.py` et `test_t0.py` suivent le même plan
  (paquets simulés ; Timestral-5M et t0-gamma réels) ;
- références natives communes : `foundation_quantiles` et une fonction par paquet
  (`<paquet>_row_quantiles`), cas `foundation_timestral_case` et `foundation_t0_case` ;
- `tests/integration/adapters/test_foundation.py` : batterie de workflow, factice et les trois modèles
  réels ;
- couverture des modules `foundation/` : 100 %.

### 5.6 `AutoGluonAdapter` (reporté)

**Décision du 2026-11-26 (AD-19)** : adapter souhaité, mais **reporté** tant qu'AutoGluon plafonne
`pandas<2.4` (1.6.3 et `master`, § 2.3) : il ne peut pas cohabiter avec `pandas>=3`. Déclencheur :
publication d'une version d'AutoGluon acceptant pandas 3 (jalon « 2.0 Release », ticket #5730).
Les sessions A1–A2 de `ADAPTERS_PROMPTS.md` ne commencent qu'alors ; elles revérifient d'abord
l'API, qui peut avoir changé.

Points de conception connus, à trancher en plan mode à ce moment (Q13) :
- **Horizon fixé au constructeur** : `TimeSeriesPredictor(prediction_length=...)` entraîne ses
  modèles pour un nombre de pas donné, alors qu'ici le nombre de pas est déduit des index au
  `predict`. Pistes : `prediction_length` déduit au `fit` d'un paramètre de capacité
  `max_steps` (une ligne plus lointaine → `ValueError` explicite, jamais de décalage), ou un mode
  `'row'` sur `TabularPredictor` (régression ligne à ligne de `y` sur `X`, comme le mode `'row'` de
  `DartsAdapter`), qui ne pose pas la question.
- **Covariables** : `known_covariates_names` (connues sur l'horizon) contre covariables passées ;
  les lignes du `gap`, absentes de `X`, ne peuvent pas servir de covariables connues.
- **Coût et état disque** : AutoGluon entraîne de nombreux modèles (`presets`, `time_limit`) et les
  écrit sous `path` ; `clone` et `GridSearchCV` (un répertoire par pli, nettoyage), `n_jobs`,
  déterminisme (graines), durée d'une validation croisée.
- Extra `adapters-autogluon` (`autogluon.timeseries` et / ou `autogluon.tabular`), job CI séparé
  vu le poids des dépendances (torch).

---

## 6. Dépendances et packaging

- Extras (`[project.optional-dependencies]`) :
  - un par paquet : `adapters-sktime`, `adapters-darts`, `adapters-hierarchical`,
    `adapters-chronos` (session 12 : `chronos-forecasting>=2.3.2,<3`, qui tire torch, transformers
    et accelerate) et `adapters-t0` (session 13 : `tfc-t0[torch]>=0.6.1,<1`) ; **aucun extra pour
    Timestral** (AD-27) ;
  - deux agrégats (AD-23) : `adapters-light` regroupe sktime, darts et hierarchical, sans modèle de
    fondation ni torch ; `adapters-all` = `adapters-light` + `adapters-chronos` + `adapters-t0` ;
  - `adapters-autogluon` plus tard (§ 5.6) ;
  - bornes `>=x,<y` comme le reste du `pyproject.toml` ;
  - Timestral (AD-27) : paquet absent de PyPI, et PyPI refuse un paquet dont une dépendance publiée
    est une référence directe. La référence Git figée sur le commit
    `a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff` est dans le groupe de dépendances `timestral`
    (inclus dans `notebooks`), hors des métadonnées publiées ; `allow-direct-references` est retiré,
    donc toute référence directe réintroduite dans `[project]` fait échouer le build. Le backend
    importe timestral à l'usage et son `ImportError` donne la commande `pip install` de la référence
    Git (`TIMESTRAL_REQUIREMENT`, `requirement=` de `import_optional` et `register_backend`). Une
    simple contrainte `timestral>=1` avec `tool.uv.sources` est écartée : `pip` chercherait sur PyPI
    un nom qui n'y existe pas, que n'importe qui pourrait réserver. Le job CI `package` construit les
    distributions, refuse toute référence directe publiée et lance `twine check --strict` ;
  - l'extra `adapters-opera` est supprimé (session 10) : l'agrégation native (AD-18, AD-22) n'a
    aucune dépendance hors du cœur ; `uv.lock` régénéré sans opera.
- `uv.lock` régénéré en session 12 :
  - ajouts : chronos-forecasting 2.3.2, torch 2.15.0, transformers 5.24.1, accelerate 1.16.0,
    huggingface-hub 2.5.0, et les bibliothèques CUDA de Linux (marqueurs de plateforme) ;
  - mises à jour imposées : click 8.2.1 → 8.5.1, idna 3.10 → 3.20, nvidia-nccl-cu13 aligné sur
    torch ;
  - aucune version de `main` changée pour pandas, numpy ou scikit-learn.
- `uv.lock` régénéré en session 13 : cinq ajouts seulement (timestral 1.0.0, tfc-t0 0.6.1,
  jaxtyping 0.3.11, rotary-embedding-torch 0.9.2, wadler-lindig 0.1.8), aucune version modifiée.
- Groupe `notebooks` (hors `default-groups`) : `xgboost`, `tslearn`, `statsforecast` /
  `mlforecast` si le notebook en a besoin, plus les extras d'adapters. `dev` et `docs` restent ceux
  de `main` (ne pas retirer `docs` de `default-groups`).
- CI : job `tests-adapters` séparé, `uv sync --group dev --extra adapters-light` depuis la
  session 12 : pas de torch ni de bibliothèques CUDA. Tests rapides uniquement : les tests de
  l'adapter de fondation passent par le backend factice et des paquets `chronos` / `torch` simulés,
  et les tests `network` ne tournent pas en CI.
- Installation locale : suivre les notes de la mémoire du projet (pas de `pip` dans `.venv`,
  attribut ReadOnly des dossiers sous OneDrive, `uv sync --no-install-project --inexact`).

---

## 7. Tests

- Arborescence : `tests/unit/adapters/<adapter>/` (paquet si > ~1 200 lignes) et
  `tests/integration/adapters/`. En-têtes de module en anglais, `tests/support` réutilisé
  (`datasets.py`, `splits.py`, `perturbations.py`).
- Chaque module de test commence par `pytest.importorskip("<paquet>")`. La collecte des doctests
  d'un adapter est ignorée quand son paquet manque : `conftest.py` **racine** (seul chargé par
  `pytest --doctest-modules tsforecast`), table module d'adapter → paquet, `find_spec` ; il porte
  aussi les exclusions transitoires (AD-10).
- **Batterie de contrat commune** : `tests/support/adapter_contract.py` (AD-09). `AdapterCase`
  décrit un adapter (`make_estimator`, `wrapped_param`, `param_grid`, `package` / `extra`,
  `supports_panel`, `local_model`, `row_regressor`, `invalid_params`, `make_data`,
  `frame_method`, tolérances) ; une fonction `check_*` par règle ; deux mixins :
  `AdapterContractTests` (règles 1–3, 7–10, à brancher sous `tests/unit/adapters/`) et
  `AdapterWorkflowContractTests` (règles 4–6, sous `tests/integration/adapters/`). Branchement :
  `pytest.importorskip("sktime")` puis
  `class TestSktimeContract(AdapterContractTests): case = AdapterCase(...)`. Jeux :
  `build_adapter_series` / `build_adapter_panel` de `tests/support/datasets.py`. La batterie est
  validée par `tests/support/test_adapter_contract.py` (adapters de référence `RowRegressorAdapter`
  et `LastValueAdapter` de `tests/support/estimators.py`, mutants détectés). Règles :
  1. `clone(est)` puis `fit` ne modifie pas l'objet tiers d'origine ; `get_params` stable ;
  2. sortie `ndarray` de longueur `len(X)`, dans l'ordre des lignes de `X` (test avec lignes
     mélangées) ;
  3. série temporelle **et** panel (équilibré et déséquilibré) ;
  4. `cross_val_score` avec `TSOutOfSampleSplit` et `PanelOutOfSampleSplit` (`gap > 0`) ;
  5. `GridSearchCV` sur au moins un paramètre imbriqué ;
  6. dans `XYPipeline` (avec `DropNaNTarget`) et dans `sklearn.pipeline.Pipeline` ;
  7. **absence de fuite** : modifier `y` après la dernière ligne d'entraînement ne change pas la
     prédiction ;
  8. prédiction indépendante du `gap` quand le modèle est un pur régresseur ligne à ligne ;
  9. erreurs explicites (entité inconnue d'un modèle local, paquet manquant, paramètre invalide) ;
  10. conventions de dates de `main` (`with_datetime_resolution` × `datetime_units`) quand
      l'adapter renvoie des dates ;
  11. **équivalence au paquet natif** (AD-20) : sur des données que le paquet tiers sait traiter
      seul (série régulière, panel équilibré, sans trou), le même modèle ajusté directement par
      l'API du paquet (horizon relatif `fh = gap + 1, ...` pour sktime, `predict(n)` pour darts,
      `aggregate` + `HierarchicalReconciliation.reconcile` pour hierarchicalforecast, pipeline du
      paquet pour un modèle de fondation) donne les mêmes prévisions que l'adapter, à
      `rtol` / `atol` près (modèles déterministes, graines fixées). Champ
      `AdapterCase.native_reference` (fonction `(X_train, y_train, X_test, fh) -> ndarray` qui appelle
      le paquet sans passer par `tsforecast`, sortie dans l'ordre des lignes de `X_test` ; `fh` =
      horizon relatif `(gap + 1, ..., gap + n_test)` des dates de test, fourni par le découpage de la
      batterie pour que la référence ne le déduise pas des dates comme l'adapter, AD-21) et champ
      `AdapterCase.native_gaps` (défaut `(0, 2)` ; `(0,)` pour un modèle qui lit `X` sur toutes les
      dates jusqu'à la prévision) ; règle sautée quand `native_reference` vaut `None`. Les situations
      propres à l'adapter (panel déséquilibré, trous, mode `'row'` de darts à travers un gap, lignes
      in-sample) n'ont pas d'équivalent natif : elles restent couvertes par des valeurs exactes
      calculées à la main.

  Session 9 (règle 11) : `check_native_equivalence(case, kind, gap)` (série et panel équilibré,
  gaps de `native_gaps`, 3 dates de test, tolérances du cas `rtol=1e-7` / `atol=1e-9`), test
  `test_native_equivalence` d'`AdapterContractTests` ; références dans
  `tests/support/native_references.py` (aucun import de `tsforecast`). Validée sur
  `RowRegressorAdapter` (régression sklearn) et `LastValueAdapter` (dernière valeur + drift × `fh`),
  mutant `ShiftedHorizonAdapter` (un pas de trop) détecté. Cas couverts :
  - batterie — sktime `NaiveForecaster()`, `YfromX(LinearRegression())` ; darts `'row'`
    `LinearRegressionModel` et `RandomForestModel` (régresseur sklearn mutualisé, lignes triées entité
    puis date, ordre des échantillons de darts), `NaiveSeasonal(K=1)` (local), `LinearRegressionModel(lags=3)`
    (global) ; hierarchicalforecast `BottomUp`, `ols` (moyenne), `mint_shrink` (un modèle par niveau,
    insample) sur l'arbre, `ols` sur les niveaux pays / régions — un `reconcile` par copie ;
  - `TestNativeEquivalence` de `test_sktime.py` — drift, `ExponentialSmoothing(trend='add')`,
    `ThetaForecaster(deseasonalize=False)`, `SARIMAX(order=(1, 0, 0))` avec `X` (gap 0) ; de
    `test_darts.py` — `ExponentialSmoothing()`, `LinearRegressionModel(lags=3, lags_past_covariates=2,
    lags_future_covariates=[0])` (gap 0) (`sktime_native_cases` / `darts_native_cases` de
    `adapter_cases.py`) ;
  - `TestNativeEquivalence` de `hierarchicalforecast/test_temporal.py` — temporel `BottomUp` / `ols`
    (`aggregate_temporal` + `reconcile(temporal=True)`), cross-temporel `BottomUp` / `ols` (arbre et
    niveaux, deux passes natives), série et panel, deux années de test ; `mint_shrink` refusé des deux
    côtés.

  Écarts d'API rencontrés (aucun n'empêche la comparaison) : `aggregate` ne construit pas un arbre à
  feuilles de profondeurs différentes sans dupliquer la feuille (`S_df` de l'arbre écrit à la main) ;
  `aggregate_temporal` date un agrégat par son dernier pas fin et compte les périodes depuis la
  première date de chaque série (comparaison par `(unique_id, temporal_id)`, fenêtre ouverte sur un
  début d'année) ; pas de cross-temporel natif (deux passes : cross-section par niveau temporel, les
  `ds` des niveaux coïncidant, puis temporel par nœud ; égales à la passe unique pour `BottomUp` /
  `ols`) ; `ThetaForecaster()` désaisonnalise en multiplicatif, refusé par statsmodels sur une cible
  non positive ; un modèle lisant `X` exige nativement `X` sur le gap. Aucun écart de prévision
  trouvé (≤ 6e-16 en relatif).

  Session 15g (AD-36) : champ `AdapterCase.trailing_rows` (`None` : non pris en charge, règles
  sautées — cas hiérarchiques ; `'dropped'` : lignes finales retirées, prévisions du splitter à gap —
  sktime naive / `YfromX`, darts linear / forest / seasonal / lagged ; `'covariates'` : `X` des lignes
  finales lus — fondation drift, Chronos-2, Timestral, t0) ; découpage `split_with_hidden_gap`
  (entraînement augmenté des `GAP_DATES` lignes du gap, cibles `NaN`). Règles ajoutées :
  12. **lignes finales sans cible** (`check_trailing_rows`) : prévisions finies ; en `'dropped'`, égales
      à l'ajustement arrêté avant le gap ;
  13. **entité sans cible observée** (`check_entity_without_target`, modèle local de panel) :
      `ValueError` au `fit` ;
  14. **pipeline masqué** (`check_masked_pipeline`, workflow) : `XYPipeline([MaskUnpublishedTarget(2),
      adapter])` validé par le splitter du cas à `gap=0` ; mêmes tests que le splitter à gap, prévisions
      finies et inchangées par un décalage `LEAK_OFFSET` des cibles cachées, égales au splitter à gap en
      `'dropped'`.
  Variante lignes finales de la règle 11 (`check_native_equivalence(..., trailing=True)`, gap 2) :
  l'adapter ajusté sur entraînement ∪ gap (cibles `NaN`) contre `native_reference(X_train, y_train,
  X_gap ∪ X_test, fh=1..gap+n)` restreinte aux lignes de test, sans changer la signature des
  références ; cas natifs : sktime drift / ES / Theta (`'dropped'`), `SARIMAX` (`'covariates'`) ; darts
  `ExponentialSmoothing` (`'dropped'`), `lagged_covariates` (`'covariates'`). Références de
  `tests/support/estimators.py` mises à la règle ; mutants `TrailingAsHolesAdapter` (pas comptés
  depuis la dernière ligne d'entraînement) et `EmptyEntityAdapter` (entité sans cible acceptée)
  détectés.

  Session 4 : `AdapterCase.handles_training_holes` (un adapter qui refuse les trous
  d'entraînement doit lever `ValueError` dans le contrôle `XYPipeline`) ; le contrôle
  `GridSearchCV` cherche sur les dates d'entraînement et prédit les dates de test postérieures.
  Session 6 : `AdapterCase.make_splitter` (défaut `default_splitter` : `TSOutOfSampleSplit` pour une
  série) ; les cas hiérarchiques prennent `PanelOutOfSampleSplit` pour tous les jeux (une série
  hiérarchique a un niveau de nœuds). Jeux `build_hierarchy_nodes` / `build_hierarchy_levels`
  (`tests/support/datasets.py`, `y` cohérent, `m1` / `m2` bruités) ; cas
  `hierarchical_{bottomup,ols,mint_shrink,levels}_case` (`tests/support/adapter_cases.py`).
  Session 7 : jeux `build_temporal_hierarchy` / `build_cross_temporal_hierarchy` (années,
  trimestres, mois ; `y` cohérent dans les deux dimensions) ; cas
  `hierarchical_{temporal,cross_temporal}_case`, soumis aux seules règles 1, 9 (paramètres
  invalides, paquet manquant) : les autres découpent des fenêtres de test sur des dates arbitraires,
  qu'un adapter temporel refuse (périodes incomplètes) ; elles sont couvertes par
  `tests/unit/adapters/hierarchicalforecast/test_temporal.py` et
  `tests/integration/adapters/test_hierarchicalforecast_temporal.py` (`PeriodOutOfSampleSplit`).
  Session 15c : jeu `build_hierarchy_decompositions` (`HIERARCHY_DECOMPOSITIONS = {'a': [['b', 'c'],
  ['d', 'e']], 'c': ['f', 'g']}`, `e` = `a − d` écrite à la main) et option `decompositions=True` de
  `build_cross_temporal_hierarchy` ; cas `hierarchical_decompositions_case` (`mint_shrink`, moyenne de
  `m1` et `m2`, grille `ols` / `mint_shrink`), référence native = `reconcile` de hierarchicalforecast sur
  un `S_df` écrit à la main dans une **autre base** (`d` dépendante, l'adapter rend `e` dépendante),
  donc preuve d'invariance à la base (règles 1-3, 7-11 unit, 4-6 workflow) ;
  `tests/unit/adapters/hierarchicalforecast/test__decompositions.py` (liste blanche, diagnostics à la
  main) et `test_decompositions.py` (projection analytique `ŷ − W C'(C W C')⁻¹ C ŷ` pour `ols`,
  `wls_var`, `mint_cov`, `mint_shrink` ; invariance à l'ordre des décompositions pour ces réconciliateurs
  et `ERM('closed')`, données incohérentes comprises ; intervalles ; refus ; `diagnose` ; copies ;
  cross-temporel contre la projection sur les contraintes jointes ; feuille d'écart) ; `TestDecompositions`
  de `test__structure.py` (`C S = 0`, rang, entiers, décompositions emboîtées, formes invalides).
  Session 12 :
  - cas `foundation_drift_case` (backend factice `DriftBackend`, hors ligne) : batterie complète,
    règle 11 contre une référence calculée à la main ;
  - cas `foundation_chronos_case` (`autogluon/chronos-2-small`, marqué `slow` et `network`) :
    batterie complète, règle 11 contre `Chronos2Pipeline.predict_quantiles` appelé pas par pas,
    `rtol=1e-5` ;
  - le paquet manquant est contrôlé même modèle en cache.
- Commande locale : `.venv/Scripts/python.exe -m pytest tests/unit/adapters -q -p no:cacheprovider`.
  Tests réels des modèles de fondation : `-m "slow or network"`. Le premier lancement télécharge
  `autogluon/chronos-2-small` (environ 110 Mo) et `amazon/chronos-bolt-tiny` (environ 36 Mo) dans
  le cache Hugging Face.

---

## 8. Notebook `5 - Adapters.ipynb`

- Cellule markdown de présentation en tête ; imports publics uniquement (pas de `_safe_split`).
- Section 2 (cadre de prévision) alignée sur `pseudo_real_time_forecast.md` de `main` :
  construction supervisée **par entité**, `gap = h + d - 1`, splitters de `tsforecast`.
- Un même gabarit par adapter :
  1. principe et mapping vers l'API du paquet tiers ;
  2. série temporelle ;
  3. panel ;
  4. dans une `Pipeline` / `XYPipeline` ;
  5. `cross_val_score` ;
  6. `GridSearchCV` ;
  7. limites et pièges.
- Section hierarchicalforecast : cross-section (série temporelle et panel), temporel (série et
  panel), multi-modèle, cross-temporel, `cross_val_score`, `GridSearchCV` ; contrôles numériques de
  cohérence affichés.
- Données synthétiques déterministes (graine fixée), exécution complète sur CPU en quelques
  minutes ; le notebook est exécuté de bout en bout avant de rendre la main (nbclient, cf. mémoire
  du projet) et sauvegardé avec ses sorties.

---

## 9. Questions ouvertes (à trancher en plan mode, avec l'utilisateur)

| Id | Question | Proposition par défaut |
|---|---|---|
| Q1 | Rattrapage de `main` : `merge` ou `rebase` ? | **Tranchée (AD-04)** : `git merge --no-commit --no-ff main` |
| Q2 | Renommer le notebook selon la numérotation de `main` (`5 - Adapters.ipynb`) ? | **Tranchée (AD-37)** : `notebooks/5 - Adapters.ipynb` |
| Q3 | Paquet tiers incompatible avec pandas 3 / Python 3.13 | **Tranchée (AD-05, AD-06)** : tous compatibles ; aucun plafond ajouté au cœur ; bug pandas 3.1 de darts : plafond `pandas<3.1` dans l'extra `adapters-darts` (AD-25) |
| Q4 | opera incompatible ou abandonné | **Tranchée (AD-07, puis AD-18)** : SHA figé en session 1 ; abandonné le 2026-11-26 au profit d'une agrégation native BOA / MLpol (§ 5.4), opera ne servant plus qu'à calculer une fois des valeurs de référence des tests ; fait en session 10 (AD-22) |
| Q5 | `HierarchicalForecastAdapter` : `reconciler` (singulier) seul, ou aussi `reconcilers` (liste) ? | **Tranchée (AD-13)** : `reconciler` seul ; `reconcile(X, reconcilers=None)` pour comparer |
| Q6 | Étiquette des lignes d'agrégat (`""`, `"Total"`, `"__all__"`) | **Tranchée (AD-13)** : `"Total"` (paramètre `aggregate_label`) |
| Q7 | Ancrage temporel des agrégats (début de période / période cible) | **Tranchée (AD-13)** : selon la position de la grille fine (`S` → début, `E` → fin) ; ancrage sur les origines documenté |
| Q8 | Backends de fondation à livrer en premier | **Tranchée (AD-23)** : Chronos (Chronos-2 et Chronos-Bolt ; T5 refusé) + `callable` en session 12, Timestral et t0 en session 13 |
| Q9 | Sort des fichiers `ADAPTERS_*.md` avant fusion dans `main` | Les supprimer ; le contenu utile passe dans `docs/concepts/adapters.md` |
| Q10 | Datation des agrégats temporels sur une grille sans position (`D`, `h`, `B`, `W-SUN`) | **Tranchée (AD-16)** : premier pas fin (`D`, `h`, `B`, `min`), sauf `W-<jour>` (semaine étiquetée par son dernier jour, convention de `get_labelled_period`) → dernier pas fin ; pas de paramètre |
| Q11 | Utilitaire public d'agrégation des feuilles vers tous les nœuds (`y` sommé, exogènes agrégés comme `aggregate(exog_vars=...)`), pour construire les jeux des modèles de base de chaque niveau | Hors périmètre de la session 6 ; à décider avant la session 8 (notebook) |
| Q12 | Compatibilité MAPIE (prédictions conformes) et AgACI | Hors chantier actuel. Vérifier en session dédiée : `SplitConformalRegressor` / `TimeSeriesRegressor` sur chaque adapter (MAPIE garde les DataFrames, donc les index) ; EnbPI tire des blocs avec remise, donc probablement des couples (entité, date) dupliqués que `TemporalLayout` refuse ; AgACI à construire sur l'ACI de MAPIE et le noyau d'agrégation native (perte pinball) |
| Q13 | `AutoGluonAdapter` : horizon fixé au constructeur d'AutoGluon (`prediction_length`) contre nombre de pas déduit des index ; mode `TimeSeriesPredictor` ou `TabularPredictor` (`'row'`) | À trancher en session A1, quand AutoGluon acceptera pandas 3 (§ 5.6) |
| Q14 | Réconciliation temporelle de lignes indexées par origine : décalage de `h` pris en charge par l'adapter, ou documenté ? | **Tranchée (AD-29)** : Garder `temporal_origin` (début de période − `h` pas), sans paramètre d'horizon (AD-01) ; recette documentée et exemple exécuté dans le tutoriel ; indexation par date cible en amont mentionnée comme équivalente. Session 15b |
| Q15 | `HierarchicalForecastAdapter` : combinaison des prévisions de base par un estimateur sklearn (`OnlineAggregator`...) | **Tranchée (AD-28)** : `model_combination` accepte un régresseur seul (cloné au fit, réglable par `model_combination__<paramètre>`), pas dans un dict (AD-30) ; prévisions combinées des lignes d'entraînement hors échantillon si le réconciliateur les lit. Session 15b |
| Q16 | Agrégat construit de plusieurs manières (PIB par les revenus et par la demande) : feuilles distinctes, contrainte linéaire entre elles | **Tranchée (AD-31)** : arbre à décompositions multiples (`{"a": [["b", "c"], ["d", "e"]]}`, emboîtables) ; base de séries libres (matrice `S` à coefficients ±1) passée à hierarchicalforecast ; `MinTrace` `ols` / `wls_var` / `mint_shrink` / `mint_cov` et `ERM('closed')` seuls acceptés (indépendants de la base). Session 15c |
| Q17 | `OnlineAggregator` : accès aux oracles (meilleur expert, meilleure combinaison convexe ou linéaire) et au regret | **Tranchée (AD-32)** : fonction `oracle_report` de `tsforecast.ensemble` et méthode `OnlineAggregator.oracle_report()` (prévisions et cibles stockées au fit) ; solveurs exacts pour `mse`, `mae`, `pinball`, optimisation locale pour `Loss` ; scipy déclaré. Session 15d |
| Q18 | Tests en périodes calendaires complètes dans les splitters de `tsforecast.crossvals` ; place de `period_splits` | **Tranchée (AD-33)** : `test_size` accepte un alias de période dans les huit splitters (hors et dans l'échantillon), période incomplète en fin de données écartée ; `period_splits` remplacé par `tsforecast.crossvals.PeriodOutOfSampleSplit`, calendrier dans `tsforecast/utils/time/hierarchy.py` ; splitters clonables. Session 15e |
| Q19 | Préparation d'une grille régulière (`IndexRegularizer`) pour les adapters | **Tranchée (AD-35)** : fonctions en amont `snap_to_grid`, `diagnose_grid` (`GridDiagnosis`), `regularize(freq=)` ; harmonisation des positions par `convert_position` existant ; pas d'étape de pipeline ; contrôle de grille commun aux adapters (`check_regular_grid`), messages renvoyant vers ces fonctions. Session 15f |
| Q20 | Covariables `X` connues sur le `gap` sans cible publiée | **Tranchée (AD-36)** : `tsforecast.xy.MaskUnpublishedTarget(gap=h + d − 1)`, première étape d'un `XYPipeline` (refus sinon), avec un splitter à `gap=0` ; coupure commune `cutoff_` = dernière date d'entraînement − `gap` dates de la grille ; sktime, darts et fondation lisent les lignes finales sans cible comme covariables connues, pas comptés depuis la dernière cible observée. Session 15g |

---

## 10. Journal des décisions

| Id | Date | Session | Décision | Raison |
|---|---|---|---|---|
| AD-01 | 2026-11-25 | préparation | Les adapters ne décalent jamais rien ; l'horizon est déduit des index | Principe central (§ 1) |
| AD-02 | 2026-11-25 | préparation | `predict` renvoie un `ndarray` dans l'ordre des lignes de `X` | Compatibilité scorers / `cross_val_predict` (§ 3.3) |
| AD-03 | 2026-11-25 | préparation | Modèles de fondation : un adapter + des backends enregistrés | Pas d'API commune dans l'écosystème (§ 5.5) |
| AD-04 | 2026-11-25 | 1 | Rattrapage par `git merge --no-commit --no-ff main` ; `crossvals/base.py` et `uv.lock` pris de `main` (lock régénéré) | Pas de réécriture des commits de la branche ; `get_n_splits` déjà sur `main` |
| AD-05 | 2026-11-25 | 1 | Extras `adapters-sktime` (sktime ≥ 1.3.0), `adapters-darts` (darts ≥ 0.48.1), `adapters-hierarchical` (hierarchicalforecast ≥ 1.5.3, utilsforecast ≥ 0.2.17), `adapters-opera`, `adapters-all` ; groupe `notebooks` (`adapters-all`, xgboost, tslearn) hors `default-groups` ; groupe `adapters` de la branche supprimé | Versions minimales supportant pandas 3 (3.1 pour sktime) ; statsforecast / mlforecast exigent `pandas<3` et ne servent pas |
| AD-06 | 2026-11-25 | 1 | Pas de plafond `pandas<3.1` dans `adapters-darts` malgré le bug pandas 3.1 de darts 0.48.1 ; `uv.lock` reste sur pandas 3.0.6 | Ne pas contraindre le cœur ; à revoir en session 4 (relever le plancher de darts dès le correctif publié) |
| AD-07 | 2026-11-25 | 1 | opera figé sur `9f8203363ba75206e9beb02002e3420037456200`, `scipy` déclaré dans l'extra | Dépôt non publié sur PyPI et inactif depuis 2024 ; BOA, MLpol, MLprod et FTRL passent sous pandas 3 ; réimplémentation laissée à la session 9 |
| AD-08 | 2026-11-25 | 2 | API de `_base` du § 4 : `check_adapter_input` (via `validate_data`) remplace `set_fitted_feature_info` ; `iter_entity_blocks` de `tsforecast.panel.utils` remplace `split_by_entity` / `iter_entities` ; dates `Period` refusées (`TypeError`, conversion par `to_timestamp()`) ; `steps_between` par grille `date_range` + `get_indexer` | Réutiliser l'existant ; une grille gère multiplicateurs et ancrages, que `xy/rolling._period_ordinals` (privé) ne gère pas |
| AD-09 | 2026-11-25 | 2 | Batterie de contrat en fonctions `check_*` (style `check_estimator`) + mixins unit / workflow, dans `tests/support/adapter_contract.py`, auto-validée sur deux adapters de référence et des mutants ; `test_init.py` (sous-processus, ~2 s, marqué `slow`) lancé explicitement par le job CI `tests-adapters` | Partagée par les tests unit et integration de chaque adapter ; une batterie qui ne détecte rien ne vaut rien |
| AD-10 | 2026-11-25 | 2 | `conftest.py` racine : doctests d'un adapter ignorés si son paquet manque ; exclusions **transitoires** des doctests de `hierarchicalforecast.py` (ne se parse pas, session 6) et de `sktime.py` (exemple faux, session 3) ; `hierarchicalforecast.py` dans `EXCLUDED_PREFIXES` de `scripts/check_conventions.py` et non exporté par `tsforecast.adapters` (session 6 : retirer ces trois exclusions) | `check_conventions --rule all` vert sans toucher aux modules réécrits plus tard |
| AD-11 | 2026-11-25 | 3 | `SktimeAdapter` : paramètre `fh` supprimé (horizon absolu tiré des dates de `X`) ; ajustement par la vectorisation de sktime (`pd-multiindex` / hiérarchique) ; prévision hybride (un appel sktime si `X` est ignoré ou complet sur toutes les entités et dates, sinon un appel par entité par `forecasters_`, sinon `ValueError` pour un forecaster à panel natif) ; capacités lues sur les tags sktime (`capability:exogenous`, `capability:non_contiguous_X`, `capability:missing_values`, `requires-fh-in-fit`) ; exclusion transitoire des doctests de `sktime.py` (AD-10) levée ; contrôle d'aller-retour `set_params(**get_params())` de la batterie comparant les valeurs des paramètres (objets imbriqués réduits à leur classe) | sktime n'a qu'un horizon commun à toutes les entités : un forecaster qui lit `X` échoue sur un test incomplet (panel déséquilibré) ; le `set_params` de sktime remplit un cache privé qui change l'empreinte `joblib` sans changer les paramètres |
| AD-12 | 2026-11-25 | 4 | `DartsAdapter` : plus de paramètres forcés (`lags=None`, `lags_future_covariates=[0]`...) ; mode déduit de `extreme_lags` : `'row'` (régression ligne à ligne, série factice `NaN` d'un pas par suite contiguë de lignes, segments contigus à l'entraînement), `'global'` et `'local'` (extrapolation de l'historique, `ValueError` si `X` manque sur le gap) ; pas d'option de covariables statiques ; batterie : `handles_training_holes`, `GridSearchCV` ajusté sur l'entraînement | Forcer la régression réduit darts à une régression sklearn sur `X` ; l'extrapolation ouvre les modèles locaux et autorégressifs de darts ; darts n'accepte que des covariables statiques numériques (l'utilisateur ajoute ses indicatrices dans `X`) ; un modèle qui extrapole ne prédit pas les lignes d'entraînement |
| AD-13 | 2026-11-25 | 6 | Q5 : `reconciler` singulier (`None` → `BottomUp()`) pour `predict` et `GridSearchCV`, `reconcile(X, reconcilers=None)` pour comparer ; Q6 : `aggregate_label="Total"` ; Q7 : datation des agrégats temporels selon la position de la grille fine (`S` → première date de la période, `E` → dernière ; grille sans position : Q10) ; `level`, `intervals_method`, `num_samples`, `seed` arguments de `reconcile()`, diagnostics par `diagnose(X, reconcilers, atol)`, `is_balanced` interne | Le constructeur ne porte que ce qui change `predict` ; un seul réconciliateur par estimateur garde `GridSearchCV` naturel ; une grille `QE` étiquette ses périodes par leur fin, une grille `QS` par leur début |
| AD-14 | 2026-11-25 | 6 | `HierarchicalForecastAdapter` en sous-paquet (`adapter.py`, `_structure.py`, `reshape.py`) ; format long ; `hierarchy` en liste de niveaux d'index (nœuds appris au fit, par copie) ou dict `{parent: [enfants]}` sur `node_level` (niveaux `depth_<d>`) ; niveaux non date restants = copies indépendantes réconciliées séparément (copie inconnue acceptée pour un arbre sans besoin insample) ; `S` construit par l'adapter (identifiants chaînes, feuilles en bas) ; `reconcile` public de hierarchicalforecast appelé par copie sur des copies profondes des réconciliateurs et de `level` ; `forecast_columns` (pas d'`exog_vars`) ; `model_combination` `None` / `"mean"` / `{niveau: colonne}`, nommée `combined` ; insample mémorisé au fit, prévisions de base hors échantillon produites pli par pli (`cross_validate(return_estimator=True, return_indices=True)` : `cross_val_predict` refuse les splitters temporels) ; `TopDown` / `MiddleOut` refusés sur structure groupée ou feuilles hors du niveau le plus fin ; `stack_nodes` / `unstack_nodes` exportés par `tsforecast.adapters` | `reconcile` mute réconciliateurs et `level` ; chaque date se réconcilie seule (`P` ne dépend que de `S` et de l'insample) ; des copies indépendantes ne partagent pas leurs covariances d'erreurs ; les réconciliateurs stricts de hierarchicalforecast lisent le niveau le plus fin des *tags* comme le bas ; les données larges de l'auteur (`value_a..value_e`) passent par `stack_nodes` |
| AD-15 | 2026-11-25 | 6 | Exclusions d'AD-10 levées (`conftest.py` racine : `tsforecast/adapters/hierarchicalforecast/adapter.py` collecté si hierarchicalforecast est installé ; `EXCLUDED_PREFIXES = ()` ; adapter exporté) ; champ `AdapterCase.make_splitter` ajouté à la batterie de contrat | Le module se parse et ses doctests passent ; une série hiérarchique a toujours un `MultiIndex`, que `TSOutOfSampleSplit` refuse |
| AD-16 | 2026-11-26 | 7 | Modes temporel (`hierarchy=None`) et cross-temporel de `HierarchicalForecastAdapter` : niveau temporel dans l'index (`temporal_level`, défaut juste avant la date) ; `temporal_hierarchy` en pas fins, chaque valeur divisant la plus grande ; grille fine détectée sur les lignes du niveau fin (`temporal_freq_`) ; périodes calendaires = fréquence fine × `m` alignée sur l'époque Unix ou sur `temporal_origin` (nouveau paramètre) ; Q10 : agrégat daté par son premier pas fin, son dernier sur une grille étiquetée par la fin (`E`, `W-<jour>`) ; `S_te` d'une période fixée au fit, colonnes = (copie, période) ; périodes complètes exigées au predict seulement ; réconciliateurs et intervalles insample refusés (`ValueError`) ; fonction publique `period_splits` (plis de périodes complètes, gap en pas fins, agrégats chevauchant le gap exclus) ; pas d'`aggregation_type` ; cas de contrat temporels limités aux règles indépendantes de la fenêtre de test | Un réconciliateur non insample a un `P` bloc-diagonal par période : aucun `S` propre à l'horizon ; l'ancrage calendaire rend les périodes indépendantes de la fenêtre d'entraînement (fenêtres glissantes) et communes aux séries d'un panel déséquilibré ; `temporal_origin` couvre exercices fiscaux, semaines et lignes indexées par origine ; les splitters de `tsforecast` comptent des lignes par entité, incompatibles avec des niveaux temporels de grilles différentes |
| AD-17 | 2026-11-26 | 7 | Cross-temporel en une passe sur `S_ct = S_cs ⊗ S_te` par copie (niveaux `'<cs>//<te>'`, bloc identité replacé en bas) ; `TopDown` / `MiddleOut` refusés (structure non stricte) | Aucune méthode native en 1.5.3 ; cohérence dans les deux dimensions par construction ; égale aux deux passes enchaînées pour `BottomUp`, `ols`, `wls_struct` (`P_ct = P_cs ⊗ P_te`, testé), seule cohérente pour `nonnegative=True` ; la composition du tutoriel (passe temporelle sur les prévisions de base) n'est pas cohérente en cross-section |
| AD-18 | 2026-11-26 | planification | `OperaAdapter` et l'extra `adapters-opera` abandonnés ; agrégation d'experts en ligne native (BOA, MLpol) dans un sous-paquet hors `adapters` (proposition `tsforecast/ensemble/`, à confirmer), noyau de mises à jour pur à perte interchangeable ; valeurs de référence calculées une fois avec opera hors du dépôt | opera non publié sur PyPI et inactif depuis 2024 ; AgACI (non implémenté dans MAPIE 1.6.0) agrège des bornes d'ACI, pas des prévisions de modèles : il ne remplace pas l'agrégation de prévisions, mais pourra s'appuyer sur le même noyau |
| AD-19 | 2026-11-26 | planification | `AutoGluonAdapter` ajouté au périmètre mais reporté (sessions A1–A2 hors séquence) jusqu'à une version d'AutoGluon acceptant pandas 3 | AutoGluon 1.6.3 et `master` déclarent `pandas>=2.0,<2.4` : non installable avec `pandas>=3` |
| AD-20 | 2026-11-26 | planification | Règle 11 de la batterie de contrat (équivalence au paquet natif, champ `AdapterCase.native_reference`) ; session dédiée insérée juste après la session 8, avant l'agrégation native et les modèles de fondation | Seule preuve que l'adapter ne change pas le modèle (horizon, covariables, ordre) ; l'infrastructure existe ainsi avant que les adapters suivants ne s'y branchent, et un défaut trouvé sur sktime, darts ou hierarchicalforecast est corrigé avant les notebooks et la documentation suivants |
| AD-21 | 2026-11-26 | 9 | Règle 11 : `native_reference(X_train, y_train, X_test, fh)` (horizon relatif fourni par la batterie, écart à la signature `(X_train, y_train, X_test)` prévue) et `native_gaps` ; série et panel équilibré, gaps 0 et 2, 3 dates de test, tolérances inchangées des cas ; modèles hors batterie dans des classes `TestNativeEquivalence` ; références hiérarchiques par copie, `S_df` de l'arbre écrit à la main, cross-temporel natif = deux passes enchaînées | Une référence qui déduirait l'horizon des dates refait le calcul de l'adapter au lieu de le contrôler ; SARIMAX et les modèles darts à covariables ne passent pas les règles à gap (X absent du gap), d'où une comparaison seule ; `aggregate` ne sait pas construire l'arbre des jeux ; hierarchicalforecast n'a pas de réconciliation cross-temporelle ; aucun écart trouvé, aucun adapter corrigé |
| AD-22 | 2026-11-27 | 10 | Sous-paquet `tsforecast/ensemble/` (`_algorithms.py` noyau numpy pur, `online.py`), `OnlineAggregator` et `Loss` exportés ; algorithmes **fidèles aux articles** (BOA : figure de la procédure adaptative de Wintenberger, a priori `π_0`, `c = 20` ; MLpol : taux d'opera R parti de `1/η = 0`) et non à opera-python ; tours par date en `global` (excès de perte moyen) ; `per_entity` tient aussi l'agrégation globale (entité inconnue) ; `weights_` (`Series` globale) et `entity_weights_` (`DataFrame`) séparés ; `init_weights` = a priori de BOA, poids de repli de MLpol ; `cv` entier = blocs de dates communs ; paramètres imbriqués `experts__<nom>__<param>` par `get_params` / `set_params` surchargés (`MetaEstimatorMixin` au lieu de `_BaseComposition`) ; `partial_fit` exige des lignes postérieures à toutes les lignes agrégées ; littéraux de référence d'opera (MLpol tel quel, BOA corrigé) avec injection de l'état initial d'opera | opera-python s'écarte de la figure de BOA sur trois lignes et rend MLpol dépendant de l'échelle (`1/η_0 = 2^20`) ; traiter séparément les entités d'une même date lirait des cibles inconnues en temps réel ; un attribut dont le type dépend d'un paramètre gêne l'utilisateur ; `_BaseComposition` nomme `<nom>__<param>`, le prompt exige `experts__ridge__alpha` ; un splitter de panel compte `test_size` en lignes par entité, ses plis se chevauchent sur des données trouées (`DropNaNTarget`) ; une règle globale de postériorité garde l'agrégation globale chronologique |
| AD-23 | 2026-11-27 | 12 | `FoundationModelAdapter` en sous-paquet `tsforecast/adapters/foundation/` ; protocole `BackendCapabilities` / `ForecastRequest` (contextes `(n_cibles, T_i)` de longueurs libres, covariables passées `(C, T_i)` et connues `(C, T_i + H)`, vues en lecture seule) / `ForecastResult` `(n, V, H, Q)` / `ForecastBackend` structurel ; registre à préfixes (le plus long gagne, sans casse), objet backend accepté tel quel ; cache du processus par (backend, `model_id`, `device`, `backend_kwargs`), modèle jamais paramètre ni attribut, paquet contrôlé avant le cache ; **un appel par pas** (ligne à `k` pas = dernier pas d'une prévision de longueur `k`, covariables connues des pas 1..k seulement) au lieu d'un appel de `max(pas)` par entité ; `covariates='auto'` (connues, sinon passées, sinon aucune) **sans avertissement**, valeur explicite non prise en charge → `ValueError`, au lieu d'une dégradation avertie ; `quantile_levels` argument de `predict_quantiles` et non du constructeur ; niveau hors de la plage apprise → `ValueError` ; interpolation linéaire par l'adapter pour un modèle qui n'interpole pas ; entités d'une requête dans l'ordre de leurs étiquettes ; backends `chronos` (Chronos-2, Bolt ; **T5 refusé**) et `callable` (`CallableBackend`, capacités en paramètres à plat) ; Q8 tranchée ; extras `adapters-chronos`, `adapters-light` (sans torch), `adapters-all` = léger + chronos ; job CI `tests-adapters` sur `adapters-light` | Mesuré sur `chronos-2-small` : un appel unique fait lire à un pas les covariables des pas suivants (X du pas 5 → +0,14 au pas 3), donc une ligne lirait une origine postérieure ; au-delà d'un patch de sortie, la longueur de prévision change les premiers pas (−0,502 contre −0,543). Un avertissement serait répété à chaque pli, et une demande explicite ne doit jamais être dégradée en silence. Le constructeur ne porte que ce qui change `predict` (principe d'AD-13). Chronos borne en silence les niveaux hors plage, et seul Timestral n'interpole pas. Ordonner les entités par étiquette rend les lots indépendants de l'ordre des lignes. T5 tire des trajectoires au hasard, donc ses prévisions ne sont pas reproductibles. torch de PyPI entraîne les bibliothèques CUDA sous Linux : l'utilisateur des adapters classiques et la CI n'en ont pas besoin |
| AD-24 | 2026-11-27 | 13 | Backends `timestral` et `t0`, protocole inchangé ; préfixes `mistralai/timestral-` et `theforecastingcompany/t0-` ; **options par défaut des paquets conservées** (`predict_kwargs` pour les changer) ; Timestral : un appel par requête, séries remplies à gauche par NaN, niveaux appris seulement (interpolation par l'adapter) ; t0 : `TimeSeries.from_array` + `TimeSeries.batch` (et non `batch_series`), un appel par requête, un appel par longueur de contexte au-delà de `max_horizon`, covariables passées en variables du contexte (rôle cible, voie documentée du paquet, et non `HISTORICAL`), `quantile_levels=None` ; extras `adapters-timestral` (référence Git directe sur `a534bdbd`, `allow-direct-references`) et `adapters-t0` ajoutés à `adapters-all` ; conversions de tenseurs partagées (`backends/_tensors.py`, reprises par `chronos`) ; références natives communes aux trois familles | Mesuré : le remplissage à gauche est neutre pour Timestral (positions comptées depuis le premier patch observé) ; `batch_series` rend des `group_ids` incompatibles avec `future_covariates`, alors que `TimeSeries.batch` donne les mêmes valeurs et porte les covariables connues ; au-delà d'une passe, le déroulé de t0 garde une fenêtre de la largeur du lot (série courte : 14 % d'écart avec sa prévision seule) ; la règle 11 compare au paquet tel qu'on l'appelle par défaut |
| AD-25 | 2026-11-27 | 15 | Plafond `pandas>=3.0,<3.1` dans l'extra `adapters-darts`, hérité par `adapters-light` et `adapters-all` ; remplace AD-06 sur ce point ; le cœur reste à `pandas<4` ; `uv.lock` sans changement de version | Bug reproduit (darts 0.48.1, pandas 3.1.1 : `TypeError` des modèles de régression sur séries journalières, modes `'row'` et `'global'`), aucune version corrective de darts sur PyPI ; décision de l'utilisateur. À lever quand le plancher de darts pourra être relevé |
| AD-26 | 2026-11-27 | 15 | `SktimeAdapter` : sur un panel, une `TypeError`, `ValueError` ou `NotImplementedError` de sktime survenant alors qu'une entité a moins de trois dates d'entraînement est relancée en `ValueError` explicite (erreur d'origine chaînée) ; aucun refus préalable | L'échec dépend du forecaster, de l'ordre des entités et de la fréquence portée par le niveau de dates : `YfromX` et plusieurs configurations prévoient correctement des entités courtes, qu'un refus au `fit` rejetterait |
| AD-27 | 2026-12-02 | hors session | Extra `adapters-timestral` supprimé ; référence Git de timestral dans le groupe de dépendances `timestral` (inclus dans `notebooks`) ; `allow-direct-references` retiré ; `import_optional` et `register_backend` acceptent `requirement=` (commande d'installation hors de ts-forecast), utilisé par le backend `timestral` ; job CI `package` (build, aucune référence directe publiée, `twine check --strict`) | Publication sur PyPI : une référence directe dans les dépendances publiées est refusée ; le code du backend reste dans le paquet (import différé), seule son installation se fait à part |
| AD-28 | 2026-12-02 | 15b | Q15 : `model_combination` accepte un régresseur (commun à tous les nœuds, `combiner_`) et `{niveau: colonne ou régresseur}` (un clone par niveau, ajusté sur les lignes du niveau, `combiners_`) (forme retirée par AD-30) ; clone au fit, jamais modifié ; ajustement sur les colonnes de prévisions de base (intervalles et exogènes exclus), index intact, lignes à cible et prévisions finies ; `model_combination__<paramètre>` par le `get_params` profond de `BaseEstimator` ; insample : prévision combinée des lignes d'entraînement hors échantillon par `Σ X × weights_history_` pour `OnlineAggregator('passthrough')`, `ValueError` pour tout autre régresseur (méta compris) dès que la réconciliation lit les lignes d'entraînement ; intervalles `normality` refusés pour une combinaison par régresseur ; module privé `_combination.py` ; référence native = combinaison ajustée à la main puis `reconcile` de hierarchicalforecast | Une prévision ajustée sur sa propre cible sous-estime les erreurs que lisent `mint_shrink`, `wls_var`, `ERM` et les intervalles insample ; les poids d'avant chaque date de l'agrégateur en ligne sont hors échantillon sans ajustement supplémentaire, alors que des plis internes pour un régresseur quelconque coûteraient `n_plis + 1` ajustements et retireraient la première fenêtre de l'insample ; un régresseur ne fournit aucun intervalle de sa prévision ; le type d'un attribut ne dépend pas d'un paramètre (principe d'AD-22) ; `adapter.py` dépassait 1 500 lignes |
| AD-29 | 2026-12-02 | 15b | Q14 : aucun paramètre d'horizon ; recette `temporal_origin` = début d'une période cible − `h` pas de la grille fine (même valeur pour `period_splits`) documentée dans la page concept et le tutoriel (exemple exécuté : grille mensuelle, années civiles, `h = 2`) ; indexation par date cible en amont mentionnée comme équivalente pour la seule réconciliation ; raison du refus insample en temporel énoncée | Principe central (AD-01) : l'horizon se lit dans les index, jamais dans un paramètre ; en temporel, l'unité d'observation est la période du niveau le plus agrégé, une covariance de tous les nœuds temporels ne s'estime pas sur un vecteur d'erreurs par année (et hierarchicalforecast ne l'implémente pas) |
| AD-30 | 2026-12-02 | 15b | Retour sur AD-28 : le régresseur n'est admis que seul (`combiner_`) ; `{niveau: colonne ou régresseur}` et `combiners_` retirés, un régresseur dans un dict → `ValueError` | Complexité (ajustement et règle insample par niveau, attribut, cas de contrat et référence native dédiés) sans gain sensible : `OnlineAggregator(pooling='per_entity')` apprend déjà des poids par nœud, plus fins qu'un choix par niveau ; le régresseur seul garde ce que la combinaison en amont ne donne pas (réajustement pli par pli en validation croisée, réglage conjoint, insample hors échantillon) ; décision de l'utilisateur |
| AD-31 | 2026-12-02 | 15c | Q16 : `{parent: [[enfants], [enfants]]}` dans l'arbre (liste plate = une décomposition, emboîtables, niveaux `depth_<d>` inchangés) ; base de séries libres `S = [A; I]` à coefficients ±1 (feuille dépendante = dernière feuille sous le dernier enfant de chaque décomposition supplémentaire) passée telle quelle à hierarchicalforecast, sans projection écrite par l'adapter ; liste blanche `MinTrace` `ols` / `wls_var` / `mint_shrink` / `mint_cov` (`nonnegative=False`, sous-classes comprises) et `ERM('closed')`, refus explicites de `BottomUp` (et de `reconciler=None`, sans défaut propre à la structure), `TopDown`, `MiddleOut`, `wls_struct`, `emint`, `nonnegative=True`, `ERM` `reg` / `reg_bu`, intervalles `permbu` ; `diagnose` : blocs `parent − Σ enfants` par décomposition (`level` = `'PIB = salaires + profits + impots'`) avant `Overall` ; cross-temporel par Kronecker, `ols` seul ; référence native = `reconcile` de hierarchicalforecast sur un `S_df` écrit à la main dans une autre base (hierarchicalforecast sait traiter la structure : pas de référence analytique à la place) ; écart statistique documenté (feuille d'écart) | hierarchicalforecast 1.5.3 ne contrôle que le bloc identité de `S` et sa formule `P = J − J W U (U'W U)⁻¹ U'` vaut pour tout bloc `A` : `S P` est la projection sous contraintes, indépendante de la base. Mesuré sur `a = b + c = d + e + f` dans deux bases, données d'entraînement incohérentes comprises : `ols`, `wls_var`, `mint_shrink`, `mint_cov`, `ERM('closed')` et intervalles `normality` / `bootstrap` / `conformal` identiques (≤ 2e-14), égalité à la projection analytique (4e-15) ; écarts de `BottomUp` 21, `ERM('reg_bu')` 28, `wls_struct` 5 (somme de ligne nulle), `emint` 1,5 ; `ERM('closed')` vaut `H_S Y Ŷ⁺ ŷ` (projecteur orthogonal), accepté sur décision de l'utilisateur ; `PERMBU` exige une hiérarchie stricte. Une erreur explicite garde le défaut documenté ; libellés complets des décompositions choisis par l'utilisateur. Hors périmètre, signalé : le `P` d'`ERM` (toute structure) dépend du nombre de dates réconciliées ensemble (`h = min(...)` dates d'entraînement), donc de la taille de `X` |
| AD-32 | 2026-12-02 | 15d | Q17 : oracles `expert`, `convex`, `linear` (sans constante, comme `oracle()` d'opera R ; « shifting » hors périmètre) calculés sur toute la séquence ; une date = un tour, perte moyenne de ses lignes ; `mse` exact (`lstsq` ; simplexe par réduction à `scipy.optimize.nnls`, vérifiée contre l'énumération des supports à 1e-9), `mae` / `pinball` par `linprog` HiGHS, `Loss` par SLSQP / L-BFGS-B avec `ConvergenceWarning` ; fonction pure `oracle_report` → `OracleReport` (`weights`, `losses`, `regrets`, `loss`) et méthode sans argument ; `target_history_` ajouté et `oos_predictions_` tenu aussi en passthrough (choix de l'utilisateur), prolongés par `partial_fit` ; `POOLINGS` déplacé dans `_algorithms.py` ; `scipy>=1.10,<2` déclaré dans les dépendances du cœur ; page concept : tableau `pooling` / splitter `PerEntity` | Les oracles convexe et linéaire optimisent sur les prévisions : un historique de pertes ne suffit pas, et repasser `X` / `y` exige de reproduire exactement l'union des lignes de `fit` et `partial_fit` ; la perte moyenne par date est celle que l'agrégation réduit ; scipy était déjà importé sans être déclaré (`aggregation_constraint.py`) et scikit-learn 1.9 l'exige à partir de 1.10 ; un splitter `PerEntity` évalue des modèles locaux alors que le refit de `GridSearchCV` en ajuste un mutualisé |
| AD-33 | 2026-12-02 | 15e | Q18 : `test_size` des huit splitters de `tsforecast.crossvals` accepte un alias de période (`'YE'`, `'2QE'`, `'YE-JUN'`, tout alias de `get_period_boundaries`) : un pli = toutes les lignes datées dans une période calendaire (celle qui contient la date de la ligne), les `n_splits` dernières **complètes** par défaut, celle de chaque `test_indices` sinon (indice dans une période incomplète refusé) ; dernière période incomplète (date de grille suivant la dernière date avant la fin de la période, grille détectée par `detect_common_frequency`) **ni testée ni apprise** ; `gap` et `max_train_size` en lignes ; panel : périodes et complétude lues sur toutes les dates, entité testée sur ses lignes de la période, entité absente signalée ; `PerEntity` : sur les dates de l'entité ; dans l'échantillon : dernière période complète ou union des périodes des `test_indices` ; module privé `crossvals/_periods.py`. `period_splits` supprimé au profit de `PeriodOutOfSampleSplit(temporal_hierarchy, n_splits=2, *, test_periods=1, gap=0, temporal_level=None, temporal_origin=None)` (`crossvals/period.py`, `BaseCrossValidator`, `n_splits` ≥ 1, `groups` ignoré avec avertissement, règles inchangées) ; calendrier (`TemporalSpec`, `parse_temporal_hierarchy`, `TemporalCalendar`, `period_bounds`, `temporal_level_codes`, `fine_frequency`) dans `tsforecast/utils/time/hierarchy.py`, `_detect_common_frequency` de `adapters/_base.py` devenu `tsforecast.utils.frequency.detect_common_frequency` ; `get_params` / `set_params` (mixin `_SplitterParamsMixin`) sur tous les splitters ; entraînement en périodes complètes non exigé (documenté) | Un splitter qui ne lit que la date d'une ligne ne peut pas écarter un agrégat qui chevauche le gap : seul un splitter qui connaît la période couverte le peut ; une fonction qui rend une liste ne se règle ni ne se clone, et une validation imbriquée devait recalculer les plis à la main ; `crossvals` ne doit pas dépendre des adapters ; une période inachevée n'est pas une période calendaire (choix de l'utilisateur), et rien ne la rend apprenable sans fuite vers les plis suivants ; un alias admis dans l'échantillon garde un même type de paramètre dans les deux familles (choix de l'utilisateur) ; `sklearn.base.clone` échouait sur tous les splitters (choix de l'utilisateur : tous clonables) ; nom `PeriodOutOfSampleSplit` choisi par l'utilisateur ; la réconciliation temporelle ne lit aucune ligne d'entraînement |
| AD-34 | 2026-12-02 | 15e | `PeriodOutOfSampleSplit` aligné sur l'alias de période : série = niveaux d'index hors niveau temporel et date, complète dans une période si elle y porte tous les nœuds des niveaux temporels qu'elle a dans `X` ; dernière période de `X` ni testée ni apprise si aucune série ne la couvre entièrement ; dans une période testée, série incomplète signalée et non testée (pli sans ligne de test → `ValueError`) ; `test_indices` = dates seulement (positions et couples refusés), chacune ouvrant un pli de `test_periods` périodes coupé à la dernière période testable, date dans une période incomplète ou hors de `X` refusée ; `max_train_size` en pas fins (nœud entièrement dans la fenêtre précédant le `gap`) ; champ `first` ajouté à `TemporalPlacement` | Demande de l'utilisateur (alignement sur les splitters génériques) ; une série incomplète testée ferait échouer la réconciliation temporelle au predict ; une position ou un couple désigne une ligne d'un niveau temporel, alors qu'un pli doit porter sur tous les nœuds de toutes les séries ; `gap` étant compté en pas fins, la fenêtre l'est aussi ; complétude jugée sur les niveaux portés pour qu'un jeu du seul niveau fin reste découpable |
| AD-35 | 2026-12-03 | 15f | Q19 : audit d'`IndexRegularizer` (trous comblés en lignes `NaN`, date hors grille écartée avec avertissement ou `ValueError`, positions mélangées refusées en mode global, densification d'une entité moins fréquente en mode global gardée et documentée, fériés d'une grille `B` en lignes `NaN`) ; ajouts dans `tsforecast/utils/frequency/regularizer.py` : `snap_to_grid(data, freq, time_col, panel_cols, origin)` (étiquette de la période selon la convention de `resample` : dernière date de grille ≤ date sur une grille de début ou sans position, première ≥ jour de la date sur une grille de fin ou hebdomadaire ; une grille commune à toutes les entités, durée fixe calée sur l'horloge, fréquence calendaire sur la date la plus ancienne ou `origin` ; deux lignes d'une entité dans une période → `ValueError`), `diagnose_grid(data, freq, ...)` → `GridDiagnosis` figé (`entities`, `missing`, `off_grid`, `frequency`, `is_regular`), `regularize(..., freq=)` ; pas de fonction d'harmonisation des positions (`convert_position` le fait déjà) ; `check_regular_grid(layout, needs, anchor=)` dans `adapters/_base.py`, appelé par sktime (fit et predict), darts et fondation, `GRID_HINT` ajouté aux erreurs de `steps_between`, de `TemporalLayout.from_index` (grilles différentes) et de `fine_frequency` ; documentation : « Préparer une grille régulière » (concept et tutoriel des adapters), grille régulière dans la page concept et le tutoriel des utilitaires | Recaler ou régulariser change les dates ou le nombre des lignes, alors que `predict` rend une prévision par ligne reçue : la préparation précède le jeu supervisé ; `SktimeAdapter` acceptait en silence une date hors grille (seules la première et la dernière date d'une entité étaient contrôlées), décision de l'utilisateur de corriger ; rapport figé choisi par l'utilisateur ; la densification est la forme d'entrée de `HighFrequencyImputer` (choix de l'utilisateur : garder) ; la convention de `resample` rend le recalage prévisible ; signalé hors périmètre : darts `'global'` refuse des lignes `NaN` par une erreur sklearn peu explicite, darts `'local'` (`NaiveDrift`) les accepte ; périodes semi-mensuelles du paquet (1–15 / 16–fin) distinctes de la grille pandas `SMS` (1 et 15) |
| AD-36 | 2026-12-03 | 15g | Q20 : étape XY `MaskUnpublishedTarget(gap=0)` (`tsforecast/xy/publication.py`) : `fit_transform(X, y)` rend `X` et une copie de `y` (`float64`, `Series` / `DataFrame` / tableau) à `NaN` sur les lignes datées après `cutoff_` ; `cutoff_` = date de grille `gap` pas avant la dernière date d'entraînement, **commune** à toutes les entités (une entité arrêtée tôt garde ses cibles publiées), grille `freq_` par `detect_common_frequency`, dans l'unité des dates d'entrée ; `gap=0` ne cache rien ; `transform(X)` / `transform(X, y)` rendent leurs entrées ; refus : `gap` non entier ≥ 0, dates `Period` ou non temporelles, grille indétectable ou dernière date hors grille, aucune ligne ≤ `cutoff_` ; `XYPipeline._fit` refuse un `MaskUnpublishedTarget` précédé d'une étape autre que `None` / `'passthrough'`. Socle : `TemporalLayout.select`, `find_trailing_rows` → `TrailingRows` (lignes finales, `L_e` par code, entités sans cible), `last_dates` à NaT pour une entité vide. Adapters : sktime, darts et fondation lisent les lignes finales sans cible comme covariables connues (§ 3.2, 5.1, 5.2, 5.5) ; batterie : règles 12–14 et variante lignes finales de la règle 11 (§ 7) ; documentation : section 8 du tutoriel pseudo temps réel, § 2.1 / 3.1 / 5.5 du tutoriel des adapters, « Covariables connues sur le `gap` » (concept des adapters), concepts des extensions sklearn et de la validation croisée, page API | Un splitter ne rend que des indices : seule une étape de pipeline peut masquer `y`, et c'est la donnée de la production (cibles déjà `NaN`), donc un même code pour valider et prévoir. Coupure commune choisie par l'utilisateur (information exacte d'une origine ; avec `gap=0`, `PanelOutOfSampleSplit` entraîne toutes les entités jusqu'à `T − 1`). Masque en première étape choisi par l'utilisateur : une étape antérieure lirait les cibles cachées. Pas comptés depuis la dernière cible observée : même distance qu'avec le splitter à gap, d'où l'équivalence (règle 12) ; refus compté depuis la dernière ligne d'entraînement. Alternatives écartées : paramètre de splitter (aucun canal pour changer `y` dans `cross_validate`) ; paramètre d'adapter « ignorer les `g` dernières cibles » (horizon ramené dans l'adapter contre AD-01, sans effet pour les régressions ni pour les étapes lisant `y`, inutile en production) ; lignes du gap dans le test avec un scorer qui les ignore (scorers sklearn aveugles à l'index, `cross_val_predict` pollué, lignes prévues pour rien, chemin de code distinct de la production). Changements de comportement : sktime voyait des cibles finales `NaN` comme des valeurs manquantes avec un cutoff à la dernière ligne ; fondation : une cible finale `NaN` était un manquant du contexte (prévision 6,0 → 7,0 dans `test_trailing_target_values_end_the_context`) ; « valeur observée hors du contexte gardé » n'est plus possible qu'avec plusieurs cibles. Signalé hors périmètre : `HierarchicalForecastAdapter` et `OnlineAggregator` ne lisent pas les lignes finales ; les experts d'un `OnlineAggregator` méta ne voient pas les covariables du gap ; notebook (session 15h). Complément (même session) : le masque reste facultatif — un splitter à `gap = h + d − 1` est sans fuite et donne les mêmes prévisions pour les régressions ligne à ligne et les modèles sans `X` — ; un avertissement en l'absence de masque a été écarté (le pipeline ne voit ni le splitter, ni `h`, ni `d`, et avertirait aussi là où le masque n'apporte rien) ; l'erreur sur une étape placée avant le masque est gardée (fuite silencieuse sinon, alors que placer le masque en premier ne coûte rien, `X` n'étant pas modifié) ; incitations retenues, au point où l'information se perd : `UserWarning` de `FoundationModelAdapter` en mode `'known'` quand un pas avant une ligne à prévoir n'a aucune covariable connue et que le modèle accepte les valeurs manquantes (seul cas de perte silencieuse ; sktime et darts lèvent déjà une `ValueError` qui renvoie vers le masque), et tableau « gap du splitter ou masque » (tutoriel pseudo temps réel, concept de validation croisée) |
| AD-37 | 2026-12-04 | 16 | Q2 : notebook des adapters renommé `5 - Adapters.ipynb` ; pages API `docs/api/adapters/` et `docs/api/ensemble/` | Numérotation de `main` (le numéro 4 est pris par les fréquences mixtes) ; choix de l'utilisateur |
