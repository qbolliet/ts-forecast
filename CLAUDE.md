# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**ts-forecast** est un package Python pour le traitement et la validation de séries temporelles et de données de panel. Il fournit des outils compatibles avec sklearn pour :
- La validation croisée temporelle (time-aware cross-validation)
- La gestion des délais de publication (publication delays)
- L'emploi de modèles de prévision tiers comme régresseurs sklearn, et l'agrégation de leurs prévisions
- L'imputation de données multi-fréquences avec suivi de provenance
- Le traitement robuste de données temporelles
- L'exposition de métriques prêtes pour le tracking d'expériences (MLflow)

## Structure du Projet

### Arborescence des modules

```
tsforecast/
├── adapters/      # Modèles tiers en régresseurs sklearn : sktime, darts, hierarchicalforecast, foundation/
├── base/          # Classes de base des transformateurs temporels
├── crossvals/     # Validation croisée respectant l'ordre temporel
├── delays/        # Délais de publication (inférence, application, inversion)
├── ensemble/      # Agrégation d'experts en ligne (BOA, MLpol) : OnlineAggregator
├── imputation/    # Imputation multi-fréquences (HighFrequencyImputer), _components/, _engine/
├── panel/         # Transformations par entité + utilitaires panel
├── xy/            # Pipeline et mixin pour transformateurs (X, y)
├── tracking/      # Constructeurs de métriques pour trackers (MLflow, ...)
└── utils/         # Utilitaires temporels transversaux (sous-paquets)
```

### `tsforecast/adapters/`
Régresseurs sklearn enveloppant des paquets de prévision tiers. Contrat commun : `__init__` ne fait que
stocker, l'objet tiers n'est jamais modifié ; `X` indexé par dates ou `(entité..., date)` ; l'horizon se lit
dans les index, jamais dans un paramètre ; `predict` rend un `ndarray` dans l'ordre des lignes de `X` ;
grille régulière exigée quand le modèle la demande ; les dernières lignes d'entraînement sans cible
(`MaskUnpublishedTarget`) donnent les covariables connues des premiers pas (sktime, darts, fondation).
Un modèle dont la prédiction d'une ligne ne dépend que de ses variables et de ses étiquettes déclare
`predict_rowwise(X)` (étiquettes répétées admises, égal à `predict` sur des étiquettes uniques ; `predict`
refuse toujours les doublons) : SHAP et LIME de `tsforecast.explain` l'appellent ligne à ligne.
Importer le paquet n'importe aucun paquet tiers (import différé, `ImportError` nommant l'extra).
- `_base.py` : socle commun — `TemporalLayout`, `find_trailing_rows`, `steps_between`,
  `check_regular_grid`, `restore_row_order`, `check_adapter_input` (`unique=False` : étiquettes répétées
  admises) (`import_optional` vient de `tsforecast/utils/_optional.py`)
- `sktime.py` : `SktimeAdapter` — horizon absolu tiré des dates de `X` ; panel au format natif, prévision
  entité par entité quand le forecaster lit un `X` incomplet
- `darts.py` : `DartsAdapter` — mode `mode_` déduit du modèle : `'row'` (régression ligne à ligne,
  seul mode avec `predict_rowwise`), `'global'` ou `'local'` (extrapolation de l'historique) ;
  `get_params` / `set_params` surchargés
- `hierarchicalforecast/` : `HierarchicalForecastAdapter`, réconciliateur en format long (transversal,
  temporel, cross-temporel ; agrégats à plusieurs décompositions ; `model_combination`, dont un régresseur ;
  `reconcile`, `diagnose`), et `stack_nodes` / `unstack_nodes` (`reshape.py`) ; `_structure.py`,
  `_temporal.py`, `_decompositions.py`, `_combination.py` privés
- `foundation/` : `FoundationModelAdapter` (`adapter.py` : `fit` mémorise le contexte, un appel du modèle
  par nombre de pas, `predict_quantiles`) ; `protocol.py` (`ForecastBackend`, `BackendCapabilities`,
  `ForecastRequest`, `ForecastResult`) ; `registry.py` (`register_backend`, `available_backends`,
  `clear_model_cache`, cache des modèles par processus) ; `backends/` : `chronos`, `timestral`, `t0`,
  `CallableBackend`

Extras : un par paquet (`adapters-sktime`, `-darts`, `-hierarchical`, `-chronos`, `-t0`), `adapters-light`
(sans torch) et `adapters-all` ; Timestral n'a pas d'extra (référence Git, groupe de dépendances
`timestral`). Les doctests d'un adapter ne sont collectés que si son paquet est installé.

### `tsforecast/base/`
Classes abstraites et mixins pour construire des transformateurs sklearn
temporels (`transformers.py`) :
- `TimeSeriesTransformerMixin` : gestion de l'index temporel
- `PanelTimeSeriesTransformer` : classe de base séries / panel
- `ReversibleTransformerMixin` : transformations réversibles

### `tsforecast/crossvals/`
- `base.py` : `OutOfSampleSplit`, `InSampleSplit`, mixin `_SplitterParamsMixin`
  (`get_params` / `set_params` lus sur le constructeur : tout splitter passe par `sklearn.base.clone`)
- `time_series.py` : `TSOutOfSampleSplit`, `TSInSampleSplit`
- `panel.py` : `PanelOutOfSampleSplit`, `PanelInSampleSplit`,
  `PanelOutOfSampleSplitPerEntity`, `PanelInSampleSplitPerEntity`
- `_periods.py` : `test_size` donné en alias de période (`'YE'`, `'2QE'`, `'YE-JUN'`) — chaque pli teste
  une période calendaire complète (les `n_splits` dernières, ou celle de chaque `test_indices`) ; la
  dernière période, incomplète si les données s'arrêtent avant sa fin (grille détectée), n'est ni testée
  ni apprise ; `gap` et `max_train_size` restent en lignes ; panel : périodes lues sur toutes les dates,
  `PerEntity` : sur celles de l'entité ; aussi dans l'échantillon
- `period.py` : `PeriodOutOfSampleSplit(temporal_hierarchy, n_splits=2, test_indices=, max_train_size=,
  test_periods=, gap=, temporal_level=, temporal_origin=)` — hiérarchies temporelles au format long
  (`(..., niveau temporel, date)`) : teste des périodes complètes du niveau le plus agrégé (calendrier de
  `HierarchicalForecastAdapter`), les dernières ou celles des dates de `test_indices` ; dernière période
  écartée si aucune série ne la couvre, série incomplète d'une période testée signalée et non testée ;
  n'entraîne que les lignes dont le nœud finit `gap + 1` pas fins avant le test (un agrégat qui chevauche
  le gap n'entre pas), dans une fenêtre de `max_train_size` pas fins

Tous les splitters suivent le contrat sklearn (`split()`, `get_n_splits()`) et
sont donc utilisables directement avec `sklearn.model_selection.cross_validate`.

### `tsforecast/ensemble/`
Agrégation en ligne de prévisions d'experts et ses oracles (numpy, pandas, sklearn, scipy) :
- `_algorithms.py` : noyau pur, numpy seul — `Loss` / `make_loss` (`'mse'`, `'mae'`, `'pinball'`,
  ou perte et gradient fournis), `excess_losses` (excès de perte de chaque expert sur le mélange
  d'un tour, linéarisé ou non, moyenné sur les lignes du tour), états figés `BOAState` / `MLpolState`
  et fonctions pures `init` / `weights` / `update` du registre `ALGORITHMS`, `run` (séquence de tours) ;
  BOA suit la procédure adaptative de Wintenberger (2017), MLpol celle de Gaillard, Stoltz et van Erven
  (2014) avec un taux invariant d'échelle (inverse parti de 0, croissance de l'étendue des regrets)
- `online.py` : `OnlineAggregator(experts, aggregation=, loss=, loss_gradient=, quantile=,
  init_weights=, pooling=, cv=, n_jobs=)`, régresseur sklearn :
  - `experts` = liste `(nom, estimateur)` (méta-estimateur : prévisions **hors échantillon** des experts
    par plis internes — `cv` entier = derniers blocs de `n_dates // (cv + 1)` dates communes, ou
    splitter sans plis chevauchants —, agrégation, puis réajustement `experts_`) ou `'passthrough'`
    (colonnes de `X` = prévisions d'experts) ; paramètres imbriqués `experts__<nom>__<paramètre>`
  - séquence jouée par date ; `pooling='global'` : les lignes d'une date forment un tour (mêmes
    poids), `'per_entity'` : une agrégation par entité plus la globale (poids d'une entité inconnue)
  - `predict` : poids finaux, jamais mis à jour ; `predict_rowwise` : étiquettes répétées admises (en
    méta, un expert sans `predict_rowwise` reçoit les lignes sans index) ; `partial_fit` : lignes postérieures à `last_date_`,
    experts non réajustés ; attributs `weights_`, `entity_weights_`, `weights_history_`,
    `target_history_`, `oos_predictions_` (prévisions agrégées, méta comme passthrough)
  - coût du mode méta : `n_experts × (n_plis + 1)` ajustements par `fit` ; pour régler l'agrégation
    seule, passthrough sur `oos_predictions_`
  - `oracle_report()` : oracles et regrets de la séquence d'entraînement (`oos_predictions_`,
    `target_history_`, `weights_history_`)
- `_oracles.py` : noyau numpy + scipy des oracles (meilleur expert, meilleure combinaison convexe,
  meilleure combinaison linéaire) : moindres carrés / NNLS sur le simplexe pour `'mse'`, programme
  linéaire pour `'mae'` / `'pinball'`, optimisation locale pour une `Loss` ; une date = un tour de perte moyenne
- `oracle.py` : `oracle_report(forecasts, y, prediction=, loss=, quantile=, pooling=)` → `OracleReport`
  figé (`weights`, `losses` et `regrets` cumulés par date, par entité en `'per_entity'`)

### `tsforecast/delays/`
- `data_manager.py` : `compare_and_detect_delays()` — inférence de délais depuis
  deux jeux de données ; `return_report=True` renvoie aussi un `DelayDetectionReport`
- `report.py` : `DelayDetectionReport`, `DelayFitReport` (attribut ajusté `fit_report_`
  de `PublicationDelayTransformer`), `ColumnDelayRecord` — rapports immuables
  (`summary()`, `to_dict()` JSON, `to_frame()`) ; le logger `tsforecast.delays.*`
  n'émet que `summary()` (INFO), aucun handler n'est configuré par le paquet
- `calculator.py` : `calculate_applicable_delay()` — délai applicable à une
  observation
- `transformers.py` : `PublicationDelayTransformer` (orchestrateur), plus les
  briques `ShiftTransformer`, `MaskTransformer`, et les fabriques
  `create_delay_transformer_factory()`, `prepare_entity_kwargs_from_delays()`

### `tsforecast/imputation/`
**Implémentation courante** : `HighFrequencyImputer` (`high_frequency_imputer.py`) — impute les colonnes de
basse fréquence sur une grille plus fine, en cascade, avec suivi de provenance.
Ajusté avec `y`, il augmente un jeu d'entraînement : `fit_transform(X, y)` est la
passe d'entraînement (`X` et `y` sur la grille), `transform` la passe de prédiction
(`X` seul, sur ses lignes d'entrée, `y` rendu inchangé) ; `y` n'est pas covariable
de `X` sauf `target_as_covariate=True` (décisions D47 / D48 de la spec).

`high_frequency_imputer.py` ne contient que la classe : `__init__`, attributs ajustés et
orchestration de `fit` / `transform` / `inverse_transform`. `fit` et `transform` partagent la même
préparation (`prepare_work_frame`) et la même exécution d'étape (`StageRunner.execute_step`) :
le `fit` construit chaque étape puis l'exécute, le `transform` rejoue le plan figé.

`__init__.py` réexporte `HighFrequencyImputer` et les types lus dans les attributs ajustés
(`ImputationPlan`, `ImputationStep`, `MaterializationWay`, `ProvenanceType`, `PROVENANCE_DTYPE`,
`CellOrigin`, `CELL_ORIGIN_DTYPE`, `Taint`) ; `__all__` est explicite. `_components/` et
`_engine/` sont des détails d'implémentation (préfixe `_`), importés par chemin de module :
`_components/` rassemble des briques réutilisables à API propre, `_engine/` les étapes de
l'algorithme de `HighFrequencyImputer` extraites de la classe.

Étapes de l'algorithme, dans `_engine/` (`tsforecast.imputation._engine.<module>`) :
- `params.py` : validateurs purs des paramètres du constructeur (`validate_*`)
- `frequency_layout.py` : `FrequencyLayout` (figé) et `plan_frequencies` — fréquence de chaque
  couple (entité, colonne), catégories de variables, progression des étapes
- `preparation.py` : `prepare_work_frame(imputer, X, y, fitting=...)` — phases communes au fit et
  au transform (alignement de `y`, frame de travail, fenêtres, transformateur additif, provenance)
- `run_context.py` : `FittedComponents` (configurés une fois au fit, relus par toute passe) et
  `_RunContext` (état d'une passe, jamais stocké sur l'imputeur)
- `grids.py` : grilles de prédiction et masques de fenêtre d'une étape
- `row_scaling.py` : `TrainingRows`, `RowScaler` — diviseurs par ligne des jeux mutualisés
- `stage_runner.py` : `StageRunner` — `fit_stage`, `execute_step` (unique, fit et rejeu)
- `replay.py` : `replay_plan` et contrôles du transform (fréquences, fenêtre, entités nouvelles)
- `output.py` : assemblage de la sortie (`assemble_output`) et gestes de l'inversion
- `warnings.py` : `WarningAccumulator` — un avertissement par famille et par passe

Composants auxiliaires de `HighFrequencyImputer`, dans `_components/`
(`tsforecast.imputation._components.<module>`) :
- `imputation_plan.py` : `ImputationPlan`, `ImputationStep` — état ajusté complet
- `provenance.py` : `ImputationProvenanceTracker`, `ProvenanceType` (10 niveaux),
  `PROVENANCE_DTYPE` (dtype catégoriel des matrices de provenance), `CELL_ORIGIN_DTYPE`
  (catégoriel ordonné des origines de cellules), primitives de souillure (`Taint`,
  `resolve_model_provenance`, `max_origin` / `max_cell_origin`, ...)
- `covariate_materializer.py` : `CovariateMaterializer` — production de
  `X_train` / `X_pred` (invariant central : jamais de dégradation fit → predict)
- `aggregation_constraint.py` : `AggregationConstraint` — recale les sous-périodes
  sur le total observé
- `stage_scaler.py` : `StageScaler` — mise à l'échelle de fréquence d'une étape
- `variable_orderer.py` : `VariableOrderer` — ordre des variables (`'frequency'`
  ou `'cv'`), expose `scores_` / `fallback_keys_`
- `training_set_builder.py` : jeu d'entraînement mutualisé inter-entités
- `imputation_window.py` : `ImputationWindowCalculator`, `ImputationScope`
- `target_frequency_validator.py` : `TargetFrequencyValidator`

`FrequencyAligner` (agrégation / interpolation de variables choisies) et `IndexRegularizer`
(`is_regular()`, `regularize()`) ne sont pas utilisés par `HighFrequencyImputer` : ce sont des
utilitaires de `tsforecast/utils/frequency/` (`aligner.py`, `regularizer.py`), de même que la
détection de fréquence (`FrequencyDetector`, `detect_frequency()`, ...).

### `tsforecast/panel/`
- `transformers.py` : `PanelwiseTransformer` — applique un transformateur
  indépendamment à chaque entité d'un panel (parallélisable via joblib)
- `utils.py` : `is_panel_data()`, `get_entity_levels()`, `get_unique_panel_entities()`,
  `normalize_entity_key()`, `get_entity_mask()`, `resolve_entity_column_frequencies()`,
  `get_entity_codes()` / `factorize_row_keys()` (codes entiers d'entités et de clés composites,
  sans tuple par ligne), `check_entity_labels()` (refus des étiquettes d'entité manquantes, en
  niveaux d'index ou en colonnes : jamais d'entité `NaN` écartée en silence par un `groupby`), ...

### `tsforecast/xy/`
- `transformers.py` : `XYTransformerMixin` — transformateurs qui transforment
  simultanément `X` et `y` ; `XYPanelTimeSeriesTransformer` — classe de base
  validée (séries / panel) des transformateurs XY, dont hérite `HighFrequencyImputer` ;
  `DropNaNTarget` — retire les lignes sans cible juste avant l'estimateur (au `fit`
  et au `score`, jamais au `predict`) ; `is_xy_transformer()` — une étape est XY si et
  seulement si elle hérite de l'une de ces deux classes de base (jamais par sa signature)
- `pipeline.py` : `XYPipeline` — remplacement direct de `sklearn.pipeline.Pipeline`
  gérant le passage de `y` à travers les étapes XY (les autres étapes : comportement de
  `Pipeline`) ; les méthodes de prédiction (`predict`, `predict_proba`, ...) refusent `y` ;
  les paramètres par ligne (`sample_weight`) suivent les lignes gardées (lues sur l'index) ;
  `memory=` met en cache les étapes ; compatible `GridSearchCV`, `cross_validate`,
  metadata routing ; un `MaskUnpublishedTarget` précédé d'une étape active est refusé au `fit`
- `publication.py` : `MaskUnpublishedTarget(gap=)` — étape XY qui cache, au `fit_transform`
  seulement, les cibles des lignes datées après `cutoff_` (dernière date d'entraînement moins `gap`
  dates de la grille détectée, coupure commune aux entités) ; `gap = h + d − 1` remplace le `gap` du
  splitter (splitter à `gap=0`), les adapters lisant les dernières lignes sans cible comme covariables
  connues ; `transform` rend ses entrées inchangées ; première étape d'un `XYPipeline`
- `rolling.py` : `RollingAggregator` — étape XY d'agrégation sur une période calendaire
  glissante (`window='Q'`), par entité ; `fit_transform` agrège `X` et `y`, `transform`
  agrège `X` seul et rend `y` inchangé (même convention que `HighFrequencyImputer`) ;
  fenêtre passée sur une grille de fin de période, future sur une grille de début
  (`alignment='auto'`) ; fenêtres incomplètes → NaN

### `tsforecast/tracking/`
- `metrics.py` : `imputation_metrics()`, `delay_metrics()`, `detection_metrics()`,
  `split_summary()` —
  transforment l'état ajusté d'un composant en `dict[str, float]` plat,
  directement loggable via `mlflow.log_metrics`. Aucune dépendance à MLflow.

### `tsforecast/utils/`
Utilitaires transversaux, organisés en sous-paquets (chacun expose une classe
`*Normalizer`, une classe `*Converter` et des fonctions utilitaires) :
- `utils/_optional.py` : `import_optional` — import différé d'un paquet tiers optionnel, avec l'extra à
  installer dans le message (`adapters`, `explain`)
- `utils/_constants.py` : constantes transverses (mois / jours, classification des
  bases de fréquence, tables de durées) — source unique, ne dépend que de la stdlib ;
  les constantes propres à un seul module restent locales à celui-ci
- `utils/frequency/` : `FrequencyNormalizer`, `FrequencyConverter`,
  `FrequencyDetector` (`detector.py`), `normalize_frequency()`, `to_pandas_freq()`,
  `detect_common_frequency()` (grille commune aux entités d'un panel),
  `is_higher_frequency()`, `get_frequency_order()`, `FrequencyAligner` (`aligner.py`),
  `IndexRegularizer` / `is_regular()` / `regularize(freq=)` / `snap_to_grid()` (recalage de chaque
  date sur l'étiquette de sa période, doublons refusés) / `diagnose_grid()` → `GridDiagnosis`
  (fréquence, trous et dates hors grille par entité) (`regularizer.py`), ...
- `utils/duration/` : `DurationNormalizer`, `DurationConverter`,
  `normalize_duration()`, `convert_duration()`, `get_duration_nanoseconds()`
  (durée entière exacte d'une unité, source unique du calcul de délais), ...
- `utils/position/` : `PeriodPositionNormalizer`, `PeriodPositionConverter`,
  `normalize_position()`, `flip_position()`, ...
- `utils/time/` : `resolve_date()`, `timeseries_to_string()` /
  `string_to_timeseries()`, `get_period_start()` / `get_period_end()`,
  `get_period_boundaries()`, `get_labelled_period()` (période qu'étiquette une date d'une
  grille de données : une période multipliée suit la grille, non l'epoch), `as_exact_unit()` (`resolution.py` : unité de stockage des
  dates sans arrondi, source unique de la règle d'unité de sortie) ; `hierarchy.py` : calendrier des
  hiérarchies temporelles (`TemporalSpec`, `parse_temporal_hierarchy`, `TemporalCalendar`,
  `period_bounds` — période de nombreuses dates, une fois par période —, `temporal_level_codes`,
  `fine_frequency`), partagé par `crossvals` et `HierarchicalForecastAdapter`
- `utils/validation/` : `validate_temporal_data()`, `restore_original_structure()`,
  `validate_entities_grouped()`, `validate_sorted_within_groups()`
- `utils/parse/` : `parse_frequency()`, `build_frequency_string()`
- `utils/abc/` : `TemporalNormalizer`, `TemporalConverter` (classes abstraites)

## Documentation

La documentation détaillée vit dans `docs/` (site mkdocs, `mkdocs.yml`). Pour
chaque composant principal : une page *concept*, un *tutoriel*, une page *API*
générée par mkdocstrings.
- Point d'entrée : `docs/index.md`
- Concepts : `docs/concepts/`
- Tutoriels : `docs/tutorials/`
- Intégration MLflow / tracking : `docs/guides/mlflow_tracking.md`
- Référence API : `docs/api/`
- Schémas : PNG exportés dans `docs/assets/images/`, sources draw.io dans `docs/assets/drawio/`
  (même nom de base, exclues du site par `exclude_docs`) ; un schéma modifié se réexporte en PNG

Build local : `uv run mkdocs serve` (ou `uv run mkdocs build --strict`).

Les tutoriels présentent le paramétrage par des tableaux d'arguments (en français, groupés par rôle),
sans bloc de signature, suivis d'un lien vers la page API. Chaque tableau d'arguments est encadré par
`<!-- doc-args: tsforecast.module.Nom -->` et `<!-- /doc-args -->` : la règle `doc-args` de
`scripts/check_conventions.py` vérifie que ses noms (cellule de la première colonne, entre accents
graves) sont exactement les paramètres de la signature (constructeur pour une classe, méthode sans
`self` pour une cible `tsforecast.module.Classe.methode`, sans `*args` / `**kwargs`). Les exemples de code des tutoriels s'exécutent et leurs sorties en commentaire sont
celles de l'exécution.

### Conventions de rédaction des textes en français

Ces conventions s'appliquent à toute la documentation en français : `docs/`, `README.md`, cellules
markdown des notebooks et documents rédigés pour l'auteur. Elles ne concernent pas les commentaires de
code, qui restent en formulations nominales (voir « Commentaires internes »).

- Le texte est clair et concis, et sa lecture est fluide.
- Chaque phrase a un verbe conjugué. Les phrases nominales sont à éviter. Les titres, les légendes et
  les cellules de tableau peuvent rester nominaux.
- Les phrases sont courtes. Une phrase longue articulée par des « ; » ou des « : » est découpée en
  plusieurs phrases. Ces signes sont réservés aux cas où ils clarifient le propos sans heurter la
  lecture, par exemple un « : » avant une énumération à puces.
- Les incises entre tirets (« - », « – » ou « — ») sont à éviter. L'information devient une phrase, une
  proposition relative ou une courte parenthèse.
- L'impératif n'est pas employé. Le présent de l'indicatif le remplace.
  - ❌ « Déclarez la variable avant l'ajustement. »
  - ✅ « La variable est déclarée avant l'ajustement. »
- Dans une énumération d'instructions, par exemple les étapes d'un tutoriel, l'infinitif est admis
  (« Déclarer la variable »), jamais l'impératif.
- La version française fait référence. Si un texte existe aussi en anglais, la version anglaise est
  corrigée ensuite pour lui correspondre.

## Objectifs Fonctionnels

### ✅ Implémenté
- Validation croisée temporelle (in-sample et out-of-sample) pour séries et panels
- Détection et inférence de délais de publication ; application / inversion via
  transformateurs sklearn
- Détection automatique de fréquence
- Imputation multi-fréquences en cascade avec suivi de provenance
  (`HighFrequencyImputer`)
- Normalisation et conversion de fréquences, durées, positions
- Validation robuste de données temporelles et panel ; manipulation de dates et
  périodes
- Métriques de tracking plates pour MLflow (`tsforecast.tracking`)
- Agrégation d'experts en ligne BOA / MLpol, séries et panels (`tsforecast.ensemble`)
- Oracles et regrets de l'agrégation (`oracle_report`)
- Adapters sklearn de modèles tiers : sktime, darts, hierarchicalforecast, modèles de fondation (Chronos,
  Timestral, t0, fonction quelconque) (`tsforecast.adapters`)
- Tests en périodes calendaires et découpage des hiérarchies temporelles (`PeriodOutOfSampleSplit`)
- Préparation d'une grille régulière (`diagnose_grid`, `snap_to_grid`, `regularize`) et masquage des cibles
  non publiées (`MaskUnpublishedTarget`)

### 🚧 À implémenter
- `AutoGluonAdapter` (reporté jusqu'à une version d'AutoGluon acceptant pandas 3)
- Agrégation multi-fréquences dédiée (traitée dans un package séparé)
- Support de régresseurs / classifieurs CUDA
- Calcul d'intervalles de confiance par bootstrapping ; conformal prediction
- Test de Diebold & Mariano (+ correction de Harvey)
- Méthodes d'interprétabilité
- Helper `crossval_score` dédié (aujourd'hui : passer par
  `sklearn.model_selection.cross_validate`)

## Conventions de Code

### Style et Typage
- **Type hints** : Utiliser systématiquement les annotations de type (`typing`, `pandas`, `numpy`)
- **Compatibilité sklearn** : Les transformateurs et splitters doivent suivre la convention sklearn (méthodes `fit()`, `transform()`, `split()`, etc.)

### pandas ≥ 3.0
Le paquet requiert `pandas>=3.0,<4` et `scikit-learn>=1.9,<2` (pas de support de pandas 2).
- **Copy-on-Write** : aucun chaînage d'affectation (`df['a'][m] = v`, `df.loc[m]['a'] = v`) —
  écrire `df.loc[m, 'a'] = v` ; une fonction ne modifie jamais un objet reçu (copie, puis
  résultat renvoyé) ; les tableaux de `.to_numpy()` / `.values` / `np.asarray(df)` sont en
  **lecture seule** : `np.array(...)` ou `.to_numpy(copy=True)` avant toute écriture en place.
- **Résolution des dates explicite** : pandas infère l'unité (`s`, `ms`, `us`, `ns`), `us` par
  défaut pour des chaînes ; toute conversion en entiers passe par `as_unit('ns')` avant `.asi8` /
  `astype('int64')` (ou par `.value` d'un `Timestamp` / `Timedelta`, toujours en ns) ; la durée
  d'une période est `(periods + 1).start_time - periods.start_time`, jamais
  `end_time - start_time + 1 ns` (`end_time` n'est pas à la nanoseconde).
- **Unité des dates en sortie = unité de l'entrée** : toute date rendue par un composant public (index, niveau
  temporel, colonne `datetime64`, `Timestamp`) est dans l'unité de l'entrée de référence, via
  `tsforecast.utils.time.as_exact_unit(dates, unit)` appliqué à la sortie (les calculs internes gardent leur
  unité exacte ; instants et valeurs ne changent jamais). Entrée de référence : l'axe temporel de la donnée
  (index, dernier niveau d'un panel, colonne `time_col`) ; pour une date scalaire, l'unité de `pd.Timestamp(date)`
  (`us` pour un `datetime`, un `Period` ou une chaîne) ; deux jeux comparés : le jeu principal (`new_data`) ;
  `X` et `y` : celle de `X`. Un paramètre date scalaire (`download_date`, `prediction_date`, `origin`,
  `test_indices`) ne fixe jamais l'unité. Date non représentable dans l'unité cible : jamais d'arrondi, la plus
  grossière des unités plus fines qui la représente (une grille à `100ms` de dates en `s` passe en `ms`) ; hors de
  la plage de l'unité (`ns` : 1677-09-21 – 2262-04-11) : `OutOfBoundsDatetime`. Les tests le vérifient par
  `with_datetime_resolution` × `datetime_units` (`assert datetime_units(result) == {…: unit}`).
- **Dtype chaîne** : libellés et colonnes de chaînes sont en dtype `str` (NaN comme manquant) ;
  ne pas tester `dtype == object` ; `dtype=object` explicite seulement pour des valeurs
  hétérogènes (tuples, `None`) ; une énumération est catégorielle (voir ci-dessous).
- **Dtype des chaînes en sortie** (sorties publiques : colonnes, niveaux d'index, attributs ajustés) :
  - chaîne **produite par le paquet** (fréquence, unité, point de référence, origine, source, libellé
    d'étape) : `dtype='str'` **explicite**, quel que soit le contenu (vide, tout manquant) ; manquant =
    `NaN`, jamais `None` ;
  - **libellé repris de l'entrée** (noms de colonnes, entités) : dtype que pandas infère des valeurs
    (`str` pour des chaînes), les niveaux d'entité gardant celui des données ; un résultat **vide** a les
    dtypes (colonnes et niveaux) d'un résultat non vide ;
  - **vocabulaire fermé d'énumération** (`ProvenanceType`) : dtype catégoriel `PROVENANCE_DTYPE`
    (matrices de provenance, colonne `emitted_provenance`), jamais `object` ni `str` ; un membre s'écrit
    tel quel (`.loc[...] = membre`, `mask(cond, membre)`), une cellule se relit en simple chaîne et se
    compare par `==` à un membre (jamais `is` / `isinstance`) ; un `reindex` qui ajoute des colonnes les
    crée en `float` : `astype(PROVENANCE_DTYPE)` avant tout marquage ; l'origine d'une cellule
    (`CellOrigin`) suit la même règle avec `CELL_ORIGIN_DTYPE`, catégoriel **ordonné** (registres
    d'origines, `row_origin`) ;
  - **clés composites** (entité multi-niveaux, couple entité × période ou entité × fréquence) : codes
    entiers (`get_entity_codes`, `factorize_row_keys`), jamais un tuple par ligne ni un `apply(axis=1)`
    (chaque ligne y devient une Series `object`) ; un calcul scalaire inévitable se fait une fois par
    combinaison distincte, puis se diffuse ;
  - colonnes numériques et booléennes d'une sortie publique : dtype explicite même vide ou tout `None`
    (`float64` avec NaN, `Int64` pour un décompte facultatif, `boolean` pour des booléens avec manquants) ;
  - `object` explicite, avec un commentaire au site, seulement pour des valeurs hétérogènes : tuples,
    `Period`, `feature_names_in_` (convention sklearn) ;
  - hors pandas (dict, kwargs, scalaires), une chaîne manquante est `None` ; les tableaux `object` internes
    restent libres, l'harmonisation se fait à la frontière publique ;
  - tests : `dtype == 'str'` (vrai sous les deux stockages, python et pyarrow), `string_dtypes`
    (`tests/support/perturbations.py`) ; l'extra optionnel `pyarrow` est exercé par un job CI dédié.
- **Alias de fréquence** : alias pandas actuels seulement (`ME`, `QE`, `YE`, `SME`, `h`, `min`,
  `s`...) ; les codes de base du paquet (`'M'`, `'Q'`, `'Y'`, `'SM'`) ne vont jamais à pandas sans
  `default_position` (`build_frequency_string`, `to_pandas_freq`).
- **`concat`** : écarter les entrées vides avant de concaténer (elles comptent dans les dtypes du
  résultat) ; préciser `sort=` dès que l'axe non concaténé peut être un `DatetimeIndex`.
- **`groupby`** : un niveau unique se passe en scalaire (`level=0`), une liste de longueur 1 donne
  des clés en tuples ; `DataFrame.stack()` conserve les cellules vides (`.dropna()` explicite).

### Commentaires et Documentation

#### Commentaires internes (FRANÇAIS)
- Écrire en **français**, en formulations **nominales** :
  - ✅ `# Vérification des arguments`
  - ❌ `# Vérifier les arguments`
- **Densité attendue** : les commentaires d'une fonction, lus seuls, racontent son déroulement.
  Un code clair ne dispense pas de commentaire, et la docstring ne remplace pas les commentaires.
- **Emplacements obligatoires**, pour tout code écrit ou modifié :
  1. au-dessus de **chaque classe, fonction et méthode** (privées, propriétés, `__init__` et
     fonctions internes comprises ; avant les décorateurs) : son rôle en une ligne
     (`# Méthode auxiliaire de localisation des lignes`) ; les champs d'une dataclass sont
     commentés un à un ;
  2. à chaque **étape logique** d'un corps de fonction : un commentaire avant chaque bloc de
     quelques lignes (vérification, extraction, calcul, construction, appel à un paquet tiers) ;
  3. à chaque **variable intermédiaire**, en particulier dictionnaires, listes et tableaux : son
     contenu, clé → valeur, forme, ordre ou alignement
     (`# Dictionnaire enfant -> parent`, `# Code de la copie de chaque ligne`) ;
  4. à chaque **boucle** (et compréhension non triviale) : ce qui est parcouru et ce que le
     parcours produit ; les accumulateurs sont définis avant la boucle ;
  5. à chaque **branche** (`if` / `elif` / `else`, `try` / `except`, retour anticipé) : le cas
     traité (`# Cas d'une copie inconnue`).
- Un commentaire peut couvrir deux ou trois lignes de même nature ; il dit l'intention dans le
  vocabulaire du domaine, sans paraphraser la syntaxe (❌ `# Incrémentation de i`)
- Ajouter le **pourquoi** quand une **contrainte technique ou sémantique permanente** du code actuel
  le demande (voir « Règles de rédaction du code » ci-dessous), jamais une justification historique
- Exemple de densité (modules de référence : `tsforecast/adapters/hierarchicalforecast/`) :
  ```python
  # Fonction de séparation des combinaisons de niveaux d'index en copies et nœuds
  def _split_entities(layout, spec):
      """..."""
      # Dictionnaire clé de copie -> code (ordre de première apparition)
      lookup = {}
      # Code de copie et clé de nœud de chaque combinaison distincte de niveaux d'index
      entity_copy, node_keys = [], []
      # Une seule analyse par combinaison distincte, diffusée ensuite par les codes des lignes
      for entity in layout.entities:
          # Séparation des étiquettes de copie et de nœud
          copy_key, node_key = spec.split_key(entity)
          # Attribution d'un nouveau code à une copie jamais rencontrée
          entity_copy.append(lookup.setdefault(copy_key, len(lookup)))
          node_keys.append(node_key)
      # Clés de copie dans l'ordre de leurs codes
      return list(lookup), np.array(entity_copy, dtype=np.intp), node_keys
  ```

#### Règles de rédaction du code (commentaires, docstrings, en-têtes)

Le package n'a pas encore d'utilisateurs : le code doit être lisible par quelqu'un qui n'a
**aucune connaissance de l'historique de l'implémentation ni des documents de conception**.

**1. Autoportance.** Aucun commentaire ni aucune docstring (code **et** tests) ne renvoie à un
document ou à un numéro extérieur au fichier : numéro de paragraphe (`§3.2`, « section 4 »),
décision (`D47`), spécification (« voir la spec »), invariant (`I11`), anomalie (`ANO-FREQ-073`,
`[CODE]`), prompt, ticket. On **énonce la règle** au lieu de la citer.
  - ❌ `# Invariant I11 : jamais de dégradation fit → predict`
  - ✅ `# La prédiction ne dispose jamais de moins d'information que l'entraînement`

**2. Pas d'historique ni de justification de décision.** Décrire ce que le code **est**, pas ce
qu'il était ni pourquoi il a changé : proscrire « auparavant », « désormais », « corrigé »,
« remplace l'ancien… », « contrairement à la version précédente », « pour corriger le bug ».
L'historique relève de `git log` et des messages de commit. Une
contrainte technique durable (« les mois de 28 jours imposent un calcul en entiers exacts »)
reste bienvenue, sans son récit.

**3. En-tête de fichier.** Chaque fichier `.py` commence par une docstring de module
(`""" … """`), **en anglais**, première instruction du fichier, de 1 à 4 phrases : ce que le
fichier contient (rôle, principaux symboles publics ; pour un fichier de tests : symboles testés
et familles de scénarios). Elle est elle-même autoportante (règles 1 et 2). Les `__init__.py`
décrivent le paquet et ce qu'il réexporte. Les fichiers texte de configuration (`.yml`, `.yaml`,
`.toml`) commencent par un commentaire `#` équivalent en anglais. Exemptés : JSON, verrous
(`uv.lock`), fichiers générés ; un notebook commence par une cellule markdown de présentation.

**4. Fichiers de tests courts.** Un fichier de tests ne dépasse pas environ **1 200 lignes** ; au-delà
il est remplacé par un **paquet** de même nom (sans préfixe `test_`) contenant plusieurs fichiers
thématiques (fixtures partagées dans le `conftest.py` du paquet). Chaque fichier créé reçoit son
en-tête (règle 3).

**5. Doctests exécutables.** Les exemples `Examples:` des docstrings sont des doctests qui
**passent** : imports explicites, données minuscules et déterministes, sortie stable
(`pytest --doctest-modules tsforecast`). Pas de `+SKIP`.

**Vérification mécanique** : `python scripts/check_conventions.py --rule all` (règles `refs`,
`header`, `length`, `doctest`, `doc-args` bloquantes ; `history` à relire).

#### Docstrings (ENGLISH)
- Convention **Google Style** obligatoire
- Inclure systématiquement :
  - Description concise de la fonction/classe
  - `Args:` avec types et descriptions
  - `Returns:` avec type et description
  - `Raises:` pour les exceptions possibles
  - `Examples:` avec cas d'usage concrets, sous forme de doctest qui passe (règle 5 ci-dessus)

**Exemple de docstring :**
```python
def validate_temporal_data(
    data: Union[pd.Series, pd.DataFrame],
    time_col: Optional[str] = None,
    strict: bool = True
) -> pd.DataFrame:
    """Validate and prepare time series or panel data.

    Args:
        data: Time series or panel data to validate
        time_col: Name of the time column (if None, uses index)
        strict: If True, raises errors; if False, attempts corrections

    Returns:
        Validated DataFrame with proper temporal index

    Raises:
        ValueError: If validation fails and strict=True

    Examples:
        >>> dates = pd.date_range('2023-01-01', periods=5)
        >>> series = pd.Series([1, 2, 3, 4, 5], index=dates)
        >>> validated = validate_temporal_data(series)
    """
```

### Constantes
- **Réutiliser avant de redéfinir** : avant d'écrire une constante (ou un littéral
  « magique » : `7`, `5`, `12`, tables de durées, abréviations de mois / jours...),
  chercher dans `tsforecast/utils/_constants.py` (`Grep` sur le nom ou la valeur)
  et l'importer si elle existe — ne jamais la dupliquer localement.
- **Constante transverse manquante** : si elle est susceptible de servir à plusieurs
  modules (vocabulaire calendaire, classification de fréquences, durées), l'ajouter
  dans `utils/_constants.py` puis l'importer, plutôt que de la définir dans le module
  appelant.
- **Constante propre à un module** : seule une constante vraiment spécifique à un
  seul module reste locale à celui-ci (préfixe `_`).
- Remplacer aussi les littéraux équivalents à une constante existante (ex. `/ 7`
  → `/ DAYS_PER_WEEK`) lorsqu'on touche à la ligne.

### Notebooks
- Illustrer les **cas d'usage variés** de chaque classe/fonction
- Montrer l'impact des **différents paramètres** sur le comportement
- Inclure des exemples avec données réelles (séries temporelles, panels)

## Stratégie de Tests

### Framework et Organisation
- **Framework** : `pytest` pour tous les tests
- **Structure** :
  ```
  tests/
  ├── conftest.py        # pytest_plugins, marquage auto unit/integration
  ├── run_tests.py        # --mode all | unit | integration | fast | coverage, --path
  ├── support/            # jeux de données, fixtures et doublures partagés
  │   ├── datasets.py      # constructeurs purs (notebook 2, PANEL-X, ...)
  │   ├── fixtures.py      # fixtures pytest, enregistrées via pytest_plugins
  │   ├── perturbations.py # désordre, noms spéciaux, positions, résolution des dates, ...
  │   └── estimators.py    # SpyEstimator, FailingEstimator, ...
  ├── unit/               # miroir EXACT de tsforecast/ (+ scripts/ : tests de scripts/)
  │   ├── adapters/         # test__base.py, test_<module>.py, foundation/ et hierarchicalforecast/ (paquets)
  │   ├── base/  ensemble/  panel/  tracking/  xy/
  │   ├── crossvals/        # base/ et panel/ (paquets), test_time_series.py, test_period.py,
  │   │                     #   test_periods.py (alias de période de test_size)
  │   ├── delays/           # test_calculator.py, test_data_manager.py, ...
  │   ├── imputation/       # high_frequency_imputer/ (paquet) ; _components/ : un test_<module>.py
  │   │                     #   ou un paquet par module de tsforecast/imputation/_components/ ;
  │   │                     #   _engine/ : un test_<module>.py par module de _engine/
  │   └── utils/
  │       ├── abc/  duration/  parse/  position/  time/  validation/
  │       └── frequency/     # test_normalizer.py, test_utils.py, test_regularizer.py,
  │                          #   detector/, converter/ et aligner/ (paquets)
  └── integration/
      ├── adapters/  crossvals/  delays/  ensemble/  imputation/  pipeline/
      └── input_contract/  # entrées jamais modifiées, entrées en lecture seule, libellés str
  ```
- **Règle de miroir** : `tsforecast/<paquet>/<module>.py` ↔ `tests/unit/<paquet>/test_<module>.py`.
  Un module source trop gros pour un seul fichier de test devient un **paquet** de même nom
  sans préfixe `test_` (ex. `tests/unit/utils/frequency/converter/`) dès que le fichier de
  tests dépasse environ **1 200 lignes** (règle 4 de « Règles de rédaction du code »).
- **Frontière unit / integration** : *unit* = un composant de `tsforecast/` sur des données
  petites, à valeurs d'or calculables ; *integration* = plusieurs composants publics
  enchaînés, ou un composant sur des jeux réalistes.

### Priorités de Test

#### 1. Cas limites (Edge Cases)
Focus principal sur les **cas limites** car le package manipule des index pandas :
- Données non triées (temporal order)
- Index dupliqués
- Entités manquantes dans les panels
- Fréquences irrégulières
- Valeurs manquantes (NaN)
- Datasets vides ou avec une seule observation

#### 2. Robustesse aux index
Vérifier la robustesse à :
- **Dés-ordonnancement** : Données intentionnellement mal triées
- **Index mixtes** : Combinaisons de DatetimeIndex, RangeIndex, MultiIndex
- **Noms de colonnes** : Colonnes avec caractères spéciaux, espaces
- **Types de dates** : datetime64, Period, Timestamp
- **Résolution des dates** : mêmes instants en `s`, `ms`, `us` et `ns`
  (`with_datetime_resolution`, classes `TestDatetimeResolution`) — le résultat ne doit pas en dépendre

#### 3. Validation temporelle
Tester spécifiquement :
- Détection correcte de fréquences (régulières et irrégulières)
- Gestion des gaps temporels
- Comportement avec différentes fréquences (horaire, journalier, mensuel, etc.)
- Transitions de fréquence (mixed-frequency)

### Exécution des Tests

**Commande de base :**
```bash
uv run tests/run_tests.py --mode all
```

**Options disponibles :**
- `--mode coverage` : suite complète avec couverture et contrôle du seuil de 90 % par module
- `--mode fast` : tous les tests sauf `slow`
- `--path <cible>` : fichier, dossier ou node id passé directement à pytest
- `--mode all` : Tous les tests
- `--mode unit` : Tests unitaires uniquement
- `--mode integration` : Tests d'intégration
- `--mode conventions` : lance `scripts/check_conventions.py --rule all` (échoue si une règle bloquante est violée)
- `--mode doctest` : `pytest --doctest-modules tsforecast`

**Vérification des conventions de rédaction :**
```bash
python scripts/check_conventions.py --rule all --format summary
python scripts/check_conventions.py --rule refs tsforecast --format detail
python scripts/check_conventions.py --verify-code-unchanged HEAD  # seuls les docstrings diffèrent
```

**Tests ciblés :**
```bash
# Tester un module spécifique
uv run pytest tests/unit/crossvals/

# Tester une classe spécifique
uv run pytest tests/unit/crossvals/test_time_series.py::TestTSOutOfSampleSplit

# Tester avec verbosité
uv run pytest -v tests/

# Exclure les tests lents
uv run pytest -m "not slow" tests/
```

### Couverture de Code
- **Outil** : `pytest-cov` (lignes **et** branches) mesure, localement et en CI ; Codecov publie
  (lecture de `coverage.xml`). Configuration : `[tool.coverage.*]` dans `pyproject.toml`,
  `codecov.yml` (statut `project` informatif, `tests/` et `notebooks/` ignorés).
- **Seuil** : **≥ 90 %** par module de `tsforecast/{utils,delays,imputation,base,crossvals,panel,xy}`.
  `uv run python tests/run_tests.py --mode coverage` lit `coverage.json` et échoue en listant
  les modules fautifs.
- **Mesure locale** : `uv run pytest --cov=tsforecast --cov-branch tests/` (rapports `term-missing`,
  `htmlcov/`, `coverage.xml`, `coverage.json` via `--mode coverage`).
- **CI** : `.github/workflows/tests.yml` — pull request vers `main` : suite `-m "not slow"` sans
  couverture ; push sur `main` : même suite avec couverture, envoi à Codecov (secret
  `CODECOV_TOKEN`, `if: always()`), puis tests `slow` dans un job séparé. Aucun déclenchement
  sur les pushs des autres branches.
- **Badges** (`README.md`) : statut du workflow, couverture globale, et un badge par paquet via les
  *components* Codecov (`badge.svg?component=<paquet>`), un par paquet listé ci-dessus.
