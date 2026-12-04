# Prompts des sessions — branche `qb-adapters`

Ce fichier liste, dans l'ordre, les sessions Claude Code qui mènent à bien le chantier des
adapters. Chaque session s'appuie sur `ADAPTERS_ARCHITECTURE.md` (contrat commun, spécifications,
questions ouvertes, journal des décisions).

**Mode d'emploi**

1. Avant la première session, committer ces deux fichiers sur `qb-adapters` pour que les diffs des
   sessions suivantes ne contiennent que le travail de la session
   (`docs: add adapters architecture and session prompts`).
2. Pour chaque session : ouvrir une **nouvelle** session Claude Code, régler le modèle (`/model`) et
   l'effort, activer le plan mode si indiqué (Shift+Tab), coller le bloc « Prompt ».
3. En fin de session : relire le diff, ajuster le message de commit proposé, committer soi-même.
   Une session ne commence que sur un arbre de travail propre.

**Choix des modèles.** Opus pour les sessions de conception, d'audit et d'implémentation non
triviale (rattrapage de `main`, contrat commun, hierarchicalforecast, équivalence au paquet natif,
agrégation d'experts native, modèles de fondation, AutoGluon) ;
Sonnet pour les sessions qui appliquent un contrat déjà fixé (notebook, backends supplémentaires,
documentation). Haiku n'est recommandé pour aucune session : toutes demandent du jugement sur des
API tierces mouvantes ou sur des questions de fuite temporelle.

**Plan mode.** Activé quand la session doit d'abord produire un diagnostic ou un design que vous
devez valider (audit, conception, résolution de conflits) ; désactivé quand le contrat est fixé.

| # | Session | Modèle | Effort | Plan mode |
|---|---|---|---|---|
| 1 | Rattrapage de `main` et dépendances | Opus | high | Oui |
| 2 | Socle commun, packaging, infrastructure de tests | Opus | high | Oui |
| 3 | Audit et correction de `SktimeAdapter` | Opus | high | Oui |
| 4 | Audit et correction de `DartsAdapter` | Opus | high | Oui |
| 5 | Notebook : cadre de prévision et sections sklearn → darts | Sonnet | medium | Non |
| 6 | `HierarchicalForecastAdapter` : conception et cross-section | Opus | xhigh | Oui |
| 7 | `HierarchicalForecastAdapter` : temporel et cross-temporel | Opus | high | Oui |
| 8 | Notebook : section hierarchicalforecast | Sonnet | high | Non |
| 9 | Équivalence des adapters au paquet natif | Opus | high | Oui |
| 10 | Agrégation d'experts en ligne native (BOA, MLpol) | Opus | high | Oui |
| 11 | Notebook : section agrégation d'experts | Sonnet | medium | Non |
| 12 | Modèles de fondation : adapter, protocole, backends Chronos et `callable` | Opus | xhigh | Oui |
| 13 | Modèles de fondation : backends Timestral et t0 | Sonnet | high | Non |
| 14 | Notebook : section modèles de fondation | Sonnet | medium | Non |
| 15 | Documentation : page concept et tutoriel des adapters | Sonnet | high | Oui |
| 15b | `HierarchicalForecastAdapter` : combinaison par un estimateur, `temporal_origin` | Opus | high | Oui |
| 15c | `HierarchicalForecastAdapter` : agrégat aux décompositions multiples | Opus | xhigh | Oui |
| 15d | `OnlineAggregator` : oracles et regrets | Opus | high | Oui |
| 15e | Crossvals : tests en périodes calendaires, place de `period_splits` | Opus | high | Oui |
| 15f | Grille régulière : audit d'`IndexRegularizer` et préparation des données | Opus | high | Oui |
| 15g | Covariables connues sur le `gap` | Opus | xhigh | Oui |
| 15h | Notebook et documentation : illustration des sessions 15b à 15g | Sonnet | high | Non |
| 16 | Documentation : pages API, navigation, CLAUDE.md, README | Sonnet | medium | Non |
| 17 | Revue finale de la branche | Opus | high | Non |
| A1 | `AutoGluonAdapter` (reportée : AutoGluon acceptant pandas 3) | Opus | high | Oui |
| A2 | Notebook et documentation : AutoGluon (reportée) | Sonnet | medium | Non |

Les sessions 3–4 et 6–7 sont indépendantes une fois la session 2 faite. La session 9 vient
ensuite : elle crée la règle d'équivalence au paquet natif de la batterie de contrat, à laquelle
les sessions 10, 12 et A1 se branchent, et un défaut qu'elle trouve se corrige avant les notebooks
et la documentation suivants. Les sessions 10 et 12 sont indépendantes l'une de l'autre ; les
sessions de notebook suivent celle de leur composant. A1–A2 sont hors séquence : elles
n'attendent que la compatibilité d'AutoGluon avec pandas 3. L'ordre ci-dessus minimise les
conflits. Les sessions 15b et 15c modifient toutes deux `HierarchicalForecastAdapter` et se suivent ;
15d, 15e et 15f sont indépendantes ; 15g vient après 15e et 15f (elle touche les adapters et le
découpage) ; 15h illustre le tout dans le notebook, avant la session 16.

---

## 0. Règles communes (rappelées par chaque prompt)

- Lire `CLAUDE.md` puis `ADAPTERS_ARCHITECTURE.md` avant toute action.
- **Ne jamais committer** : ni `git commit`, ni `git merge --continue`, ni `git rebase`, ni
  `git push`, ni `git stash`. `git add` seulement si une opération l'exige (résolution de conflits).
- Aucun commentaire, docstring ou test ne cite `ADAPTERS_ARCHITECTURE.md`, `ADAPTERS_PROMPTS.md`,
  leurs sections ou leurs identifiants (règle d'autoportance de `CLAUDE.md`).
- Une décision qui tranche une question ouverte ou s'écarte du document d'architecture s'inscrit
  dans son § 10 (journal des décisions), et le § 9 est mis à jour.
- Tests avec `.venv/Scripts/python.exe -m pytest ... -q -p no:cacheprovider` ; conventions avec
  `.venv/Scripts/python.exe scripts/check_conventions.py --rule all` ; notebooks exécutés en mémoire
  avec `nbformat` + `nbclient` et `PYTHONPATH` à la racine du repo (cf. mémoire du projet).
- Rester dans le périmètre de la session ; signaler (sans corriger) ce qui en sort.
- Fin de session : lancer les tests pertinents, afficher `git status` et `git diff --stat`, résumer
  ce qui a été fait, ce qui reste et les points à relire, puis proposer un message de commit au
  format conventionnel (`type(scope): résumé`, corps en puces).

---

## Session 1 — Rattrapage de `main` et dépendances

**Modèle** : Opus · **Effort** : high · **Plan mode** : oui

**Prompt**

```text
Lis CLAUDE.md, ADAPTERS_ARCHITECTURE.md (§ 2, § 6, § 9) et les règles communes du § 0 de
ADAPTERS_PROMPTS.md, que tu appliques strictement (en particulier : tu ne commites jamais).

Objectif : mettre la branche qb-adapters à jour avec main (465 commits de retard) et remettre ses
dépendances en phase, sans perdre le travail de la branche.

1. Plan (plan mode) : inventorie les fichiers modifiés des deux côtés depuis la base commune
   (git merge-base HEAD main), prévois les conflits (pyproject.toml, uv.lock,
   tsforecast/crossvals/base.py, notebooks renommés sur main, artefacts suivis comme
   coverage.xml / htmlcov / site) et propose une résolution pour chacun. Vérifie, pour sktime,
   darts, hierarchicalforecast (et ses dépendances statsforecast / utilsforecast si besoin),
   opera (Git, figé sur un SHA ; scipy à déclarer), xgboost et tslearn, la dernière version
   compatible Python 3.13 + pandas 3 + scikit-learn 1.9 + numpy 2.3 (métadonnées PyPI, notes de
   version). Présente-moi les incompatibilités et la question Q3 / Q4 du § 9 avant d'agir.
2. Après validation : git merge --no-commit --no-ff main, résolution des conflits (prendre main
   pour crossvals/base.py : get_n_splits y existe déjà ; garder default-groups de main ; ne pas
   réintroduire sktime dans le groupe dev).
3. pyproject.toml : extras d'adapters conformes au § 6 (adapters-sktime, adapters-darts,
   adapters-hierarchical, adapters-opera, adapters-all sans espace ; pas encore ceux des modèles de
   fondation), groupe notebooks hors default-groups, en-têtes et commentaires du fichier au style
   de main. Régénère uv.lock (uv lock).
4. Installe dans .venv les extras d'adapters et le groupe notebooks (procédure de la mémoire du
   projet : pas de pip, attribut ReadOnly, uv sync --no-install-project --inexact).
5. Vérifie : suite rapide de main inchangée (pytest -m "not slow"), import de chaque paquet
   tiers, import de chaque module d'adapter. Le module hierarchicalforecast.py ne s'importe pas
   (erreurs de syntaxe connues) : ne le corrige pas, note-le. Corrige uniquement les erreurs
   d'import ou d'API introduites par les montées de version dans sktime.py, darts.py et opera.py
   (corrections minimales, l'audit complet vient en sessions 3, 4 et 9).
6. Liste dans ton résumé : versions retenues, conflits résolus et comment, ce qui casse encore.

Ne termine pas le merge : je relis et je committe moi-même.
```

**Critères de fin** : merge en cours, sans conflit restant ; `uv.lock` régénéré ; suite rapide
de `main` verte ; versions des paquets tiers documentées dans le résumé.

**Message de commit suggéré**

```text
Merge branch 'main' into qb-adapters

- Bring the adapters branch up to date with main (pandas 3, scikit-learn 1.9, Python 3.13)
- Resolve conflicts in pyproject.toml, uv.lock and crossvals/base.py (main's get_n_splits kept)
- Declare adapter extras (sktime, darts, hierarchicalforecast, opera pinned to a commit) and a
  notebooks dependency group
- Minimal API fixes in the sktime, darts and opera adapters after the dependency upgrades
```

---

## Session 2 — Socle commun, packaging, infrastructure de tests

**Modèle** : Opus · **Effort** : high · **Plan mode** : oui

**Prompt**

```text
Lis CLAUDE.md, ADAPTERS_ARCHITECTURE.md (§ 3, § 4, § 6, § 7) et les règles communes du § 0 de
ADAPTERS_PROMPTS.md (tu ne commites jamais).

Objectif : poser le socle partagé par tous les adapters, sans encore réécrire les adapters.

1. Plan : propose l'API exacte de tsforecast/adapters/_base.py (§ 4) en réutilisant au maximum
   tsforecast.panel.utils, tsforecast.utils.frequency, tsforecast.utils.validation et
   tsforecast.utils.time (cherche d'abord ce qui existe, n'en réimplémente rien). Propose aussi la
   batterie de tests de contrat commune (§ 7) sous forme d'un module de tests paramétrable par
   adapter (fabrique d'estimateur, jeux série et panel), et la stratégie de collecte des doctests
   quand un paquet optionnel manque. Attends ma validation.
2. Implémente _base.py (docstrings Google anglaises avec doctests passants, commentaires
   français) et ses tests unitaires.
3. Réécris tsforecast/adapters/__init__.py : imports directs (plus de __getattr__ qui masque les
   erreurs), chaque module d'adapter n'important ses paquets tiers que dans ses méthodes via
   import_optional. Adapte sktime.py, darts.py et opera.py sur ce seul point. hierarchicalforecast.py
   ne s'importe pas encore : neutralise son import dans __init__ proprement et signale-le (il sera
   réécrit en session 6).
4. Infrastructure de tests : tests/unit/adapters/ (en-têtes, conftest), marqueur network déclaré
   dans pyproject.toml, collecte conditionnelle des doctests des adapters, job CI tests-adapters
   dans .github/workflows/tests.yml (tests rapides, sans modèles de fondation).
5. Vérifie : suite rapide complète, doctests (pytest --doctest-modules tsforecast),
   scripts/check_conventions.py --rule all, et que import tsforecast.adapters fonctionne dans un
   environnement sans aucun paquet optionnel (simule-le si besoin).
```

**Critères de fin** : `_base.py` testé ; batterie de contrat prête à être branchée sur chaque
adapter ; `import tsforecast.adapters` sans dépendance optionnelle ; CI adaptée.

**Message de commit suggéré**

```text
feat(adapters): add shared adapter toolkit and contract test suite

- tsforecast/adapters/_base.py: optional imports, temporal layout analysis, step counting
  between dates, row-order restoration, fitted feature info
- Direct imports in tsforecast.adapters; third-party packages imported lazily in methods
- Shared contract tests (clone, row order, series and panel, cross_val_score, GridSearchCV,
  pipelines, leakage), conditional doctest collection, network marker, adapters CI job
```

---

## Session 3 — Audit et correction de `SktimeAdapter`

**Modèle** : Opus · **Effort** : high · **Plan mode** : oui

**Prompt**

```text
Lis CLAUDE.md, ADAPTERS_ARCHITECTURE.md (§ 1, § 2.2, § 3, § 5.1, § 7) et les règles communes du
§ 0 de ADAPTERS_PROMPTS.md (tu ne commites jamais).

Objectif : vérifier qu'il n'y a ni erreur ni inefficience dans tsforecast/adapters/sktime.py, puis
le rendre conforme au contrat commun.

1. Plan = rapport d'audit. Pour chaque défaut (ceux du § 2.2 et ceux que tu trouves) : symptôme,
   scénario minimal qui le démontre (exécute-le), gravité, correction proposée. Points à
   instruire en priorité : sémantique de fh (relatif au cutoff vs dates des lignes de test, gap > 0,
   test_size > 1), panel (mtypes pd-multiindex / hiérarchiques, X et y convertis de façon
   cohérente), forecasters qui exigent X sur les dates du gap, mutation du forecaster, sortie non
   réalignée, coût des conversions. Attends ma validation.
2. Corrige selon le § 5.1 : clone du forecaster dans forecaster_, horizon absolu construit depuis
   les dates de X, get_params / set_params de BaseEstimator, sortie ndarray dans l'ordre de X,
   erreurs explicites. Supprime le paramètre fh s'il n'a plus de sens (le dire dans le résumé).
3. Branche la batterie de contrat de la session 2 sur SktimeAdapter (NaiveForecaster et
   YfromX(LinearRegression()) au moins), plus des tests ciblés de chaque défaut corrigé.
4. Vérifie doctests et check_conventions. Ne touche pas au notebook (session 5) mais liste les
   cellules qu'il faudra adapter.
```

**Message de commit suggéré**

```text
fix(adapters): make SktimeAdapter predict the rows of X without mutating the forecaster

- Absolute forecasting horizon built from the dates of X (gap and multi-row tests supported)
- Panel data passed in sktime's multi-index format for both X and y
- Forecaster cloned at fit, BaseEstimator parameter handling, ndarray output in row order
- Contract and regression tests
```

---

## Session 4 — Audit et correction de `DartsAdapter`

**Modèle** : Opus · **Effort** : high · **Plan mode** : oui

**Prompt**

```text
Lis CLAUDE.md, ADAPTERS_ARCHITECTURE.md (§ 1, § 2.2, § 3, § 5.2, § 7) et les règles communes du
§ 0 de ADAPTERS_PROMPTS.md (tu ne commites jamais).

Objectif : vérifier qu'il n'y a ni erreur ni inefficience dans tsforecast/adapters/darts.py, puis
le rendre conforme au contrat commun.

1. Plan = rapport d'audit, défaut par défaut, avec un scénario exécuté qui le démontre. Points à
   instruire : réinstanciation de self.model dans fit (clone, get_params, GridSearchCV,
   avertissement à chaque pli) ; panel par unstack en une série multivariée (covariables de toutes
   les entités vues par chaque entité, coût en colonnes) contre liste de TimeSeries passée à un
   modèle global ; static_covariates ; remplissage du gap par 0 et prévision récursive ; calcul de
   n ; grilles irrégulières ; modèles darts non « régression » (torch, statistiques locaux) : que
   doit faire l'adapter ? Montre si la prédiction dépend du gap. Attends ma validation.
2. Corrige selon le § 5.2 : model_ construit au fit, self.model intact, panel en liste de séries,
   prédiction indépendante du gap quand le modèle est un pur régresseur (prouvée par un test),
   sortie ndarray dans l'ordre de X, set_params conforme à clone.
3. Batterie de contrat (LinearRegressionModel et un modèle arborescent darts disponible sans GPU),
   plus tests ciblés. Doctests et check_conventions. Liste les cellules du notebook à adapter.
```

**Message de commit suggéré**

```text
fix(adapters): fit darts models per entity series without mutating the wrapped model

- Panel data passed as one TimeSeries per entity to a global model (no cross-entity covariates)
- Predictions independent of the train/test gap for pure regression models
- Fitted copy in model_, clone-compatible parameters, ndarray output in row order
- Contract and regression tests
```

---

## Session 5 — Notebook : cadre de prévision et sections sklearn → darts

**Modèle** : Sonnet · **Effort** : medium · **Plan mode** : non

**Prompt**

```text
Lis CLAUDE.md, ADAPTERS_ARCHITECTURE.md (§ 1, § 2.2 « Notebook », § 8) et les règles communes du
§ 0 de ADAPTERS_PROMPTS.md (tu ne commites jamais).

Objectif : remettre d'aplomb notebooks/5 - Adapters.ipynb jusqu'à la section darts incluse.

1. Section 2 : aligne la construction du jeu supervisé sur docs/tutorials/pseudo_real_time_forecast.md
   (lignes indexées par origine, cible décalée de -h entité par entité, covariables connues à
   l'origine, gap = h + d - 1, splitters de tsforecast). Supprime les imports privés sklearn.
2. Sections 3.1 à 3.5 (sklearn, xgboost, tslearn, sktime, darts) : suis le gabarit du § 8
   (série temporelle, panel, Pipeline / XYPipeline, cross_val_score, GridSearchCV, limites) avec
   l'API actuelle des adapters (lis leur code et leurs tests, n'invente pas de paramètre).
3. Ne touche pas aux sections hierarchicalforecast et opera (elles seront réécrites) : si elles
   empêchent l'exécution, isole-les derrière une cellule markdown « section en cours de réécriture »
   et commente leur code, sans le supprimer.
4. Exécute le notebook de bout en bout (nbclient) et sauvegarde-le avec ses sorties ; aucune
   cellule en erreur, temps total raisonnable sur CPU.
```

**Message de commit suggéré**

```text
docs(notebooks): align the adapters notebook with the origin-indexed forecasting setup

- Supervised dataset built per entity, gap = h + d - 1, tsforecast splitters
- sklearn, xgboost, tslearn, sktime and darts sections rewritten on the current adapters API
  (time series, panel, pipelines, cross_val_score, GridSearchCV)
```

---

## Session 6 — `HierarchicalForecastAdapter` : conception et cross-section

**Modèle** : Opus · **Effort** : xhigh · **Plan mode** : oui

**Prompt**

```text
Lis CLAUDE.md, ADAPTERS_ARCHITECTURE.md (§ 1, § 2.2, § 2.3, § 3, § 5.3, § 7, § 9 : Q5, Q6, Q7) et
les règles communes du § 0 de ADAPTERS_PROMPTS.md (tu ne commites jamais). Lis aussi l'état actuel
de tsforecast/adapters/hierarchicalforecast.py, la section 3.6 de
notebooks/5 - Adapters.ipynb et Debug - HierarchicalForescast.ipynb (racine) pour récupérer les
intentions de l'auteur, ainsi que les deux tutoriels :
https://nixtlaverse.nixtla.io/hierarchicalforecast/examples/australiandomestictourismcrosstemporal.html
https://nixtlaverse.nixtla.io/hierarchicalforecast/examples/australiandomestictourism-multimodel.html
et le code source de hierarchicalforecast installé (aggregate, aggregate_temporal,
HierarchicalReconciliation.reconcile, get_cross_temporal_tags, éventuelles méthodes
cross-temporelles natives).

Objectif : finir l'adapter. Cette session couvre la conception d'ensemble (les trois modes) et
l'implémentation du mode cross-section ; le temporel et le cross-temporel viennent en session 7.

1. Plan : design détaillé et définitif du § 5.3 — format des données (y long sur tous les nœuds,
   niveaux d'index portant les nœuds, étiquette des agrégats), deux formes de hierarchy (spec de
   niveaux d'index ; dict parent -> enfants sur un niveau de nœuds), utilitaire de conversion
   large <-> long, séries temporelles vs panel (entités copies indépendantes vs entités = niveaux
   de la hiérarchie), multi-modèle (model_combination), réconciliateurs insample (X_train =
   prévisions hors échantillon), sortie (reconciler singulier pour predict et GridSearchCV,
   reconcile() pour tout comparer), exogènes, paramètres transmis à reconcile (level,
   intervals_method, num_samples, seed, is_balanced, diagnostics). Montre le design des modes
   temporel et cross-temporel pour vérifier qu'il s'emboîte, sans les implémenter. Tranche Q5 à
   Q7 avec moi.
2. Réécris hierarchicalforecast.py (fichier unique ou petit sous-paquet si plus clair) : mode
   cross-section complet, conforme au § 3 ; le mode temporel lève NotImplementedError pour
   l'instant. Réintègre l'adapter dans tsforecast/adapters/__init__.py.
3. Tests : batterie de contrat + cohérence numérique (agrégats = somme des feuilles après
   réconciliation, à la tolérance près) pour : série temporelle avec hiérarchie de nœuds
   (a = b + c, c = d + e), panel avec copies indépendantes, panel dont les entités forment la
   hiérarchie, deux modèles de base (mean et un modèle par niveau), BottomUp / MinTrace(ols) /
   MinTrace(mint_shrink) ; cross_val_score avec PanelOutOfSampleSplit ; GridSearchCV sur
   reconciler.
4. Mets à jour le § 5.3 et le journal des décisions du document d'architecture avec le design
   définitif. Ne touche pas au notebook.
```

**Message de commit suggéré**

```text
feat(adapters): implement cross-sectional reconciliation in HierarchicalForecastAdapter

- Long node layout on the index (series and panel), hierarchy given as a level spec or a
  parent -> children mapping, wide <-> long conversion helper
- Multi-model base forecasts (mean or one model per level), insample reconcilers fed with
  out-of-sample base forecasts
- predict returns one reconciler's values in row order (GridSearchCV over reconciler);
  reconcile() returns every model/reconciler column
- Contract, coherence, cross_val_score and GridSearchCV tests
```

---

## Session 7 — `HierarchicalForecastAdapter` : temporel et cross-temporel

**Modèle** : Opus · **Effort** : high · **Plan mode** : oui

**Prompt**

```text
Lis CLAUDE.md, ADAPTERS_ARCHITECTURE.md (§ 5.3 tel que mis à jour en session 6, § 7, § 10) et les
règles communes du § 0 de ADAPTERS_PROMPTS.md (tu ne commites jamais). Relis le tutoriel
https://nixtlaverse.nixtla.io/hierarchicalforecast/examples/australiandomestictourismcrosstemporal.html
et le code installé de aggregate_temporal, get_cross_temporal_tags et reconcile(temporal=True).

Objectif : implémenter les modes temporel et cross-temporel du HierarchicalForecastAdapter,
compatibles cross_val_score et GridSearchCV.

1. Plan : représentation des niveaux temporels dans l'index, datation des agrégats, contrôle des
   périodes complètes dans X au predict (et conséquence pour les splitters : test couvrant des
   périodes complètes du niveau le plus agrégé), S et tags propres à l'horizon de test calculés
   sans modifier les attributs ajustés, refus des méthodes insample en temporel, interaction avec
   des lignes indexées par origine (ancrage calendaire). Cross-temporel : méthode native si la
   version installée en a une, sinon composition explicite (ordre des passes justifié) ; montre
   que la sortie est cohérente dans les deux dimensions. Attends ma validation.
2. Implémente, pour séries temporelles et panels.
3. Tests : cohérence temporelle (somme des mois = trimestre = année), cohérence cross-temporelle
   dans les deux dimensions, panel déséquilibré, période incomplète refusée, cross_val_score avec
   un splitter dont le test couvre des années complètes, GridSearchCV (reconciler et, si pertinent,
   aggregation_type).
4. Mets à jour § 5.3 et le journal des décisions. Ne touche pas au notebook.
```

**Message de commit suggéré**

```text
feat(adapters): add temporal and cross-temporal reconciliation to HierarchicalForecastAdapter

- Temporal levels carried by the index, aggregates dated at period start, incomplete periods
  rejected at predict, horizon-specific summing matrix kept local to predict
- Cross-temporal reconciliation coherent across both the hierarchy and the temporal levels
- Series and panel tests, cross_val_score with full-period test windows, GridSearchCV
```

---

## Session 8 — Notebook : section hierarchicalforecast

**Modèle** : Sonnet · **Effort** : high · **Plan mode** : non

**Prompt**

```text
Lis CLAUDE.md, ADAPTERS_ARCHITECTURE.md (§ 5.3, § 8) et les règles communes du § 0 de
ADAPTERS_PROMPTS.md (tu ne commites jamais). Lis le code et les tests de
tsforecast/adapters/hierarchicalforecast.py : n'utilise que son API réelle.

Objectif : réécrire la section 3.6 de notebooks/5 - Adapters.ipynb.

Contenu attendu (gabarit du § 8, données synthétiques de la section 1.2 étendues si besoin) :
1. production des prévisions de base hors échantillon avec cross_val_predict et un splitter de
   tsforecast (jamais de prévisions in-sample pour les réconciliateurs insample) ;
2. cross-section sur une série temporelle (a = b + c, c = d + e) puis sur un panel (copies
   indépendantes, puis entités formant la hiérarchie) ;
3. temporel (mois -> trimestre -> année) sur une série puis sur un panel ;
4. multi-modèle, sur le modèle du tutoriel australiandomestictourism-multimodel (deux ou trois
   modèles de base, moyenne et un modèle par niveau) ;
5. cross-temporel, sur le modèle du tutoriel australiandomestictourismcrosstemporal ;
6. cross_val_score et GridSearchCV (comparaison des réconciliateurs) ;
7. pour chaque cas, contrôle numérique de cohérence avant / après réconciliation et erreur
   comparée des prévisions de base et réconciliées ; limites et pièges.

Supprime Debug - HierarchicalForescast.ipynb à la racine une fois que rien d'utile n'y reste
(dis-moi ce que tu en as repris). Exécute tout le notebook (nbclient) et sauvegarde-le avec ses
sorties.
```

**Message de commit suggéré**

```text
docs(notebooks): illustrate hierarchical reconciliation with HierarchicalForecastAdapter

- Cross-sectional (series and panel), temporal (series and panel), multi-model and
  cross-temporal examples with coherence checks
- cross_val_score and GridSearchCV over reconcilers
- Remove the root-level hierarchicalforecast debug notebook
```

---

## Session 9 — Équivalence des adapters au paquet natif

**Modèle** : Opus · **Effort** : high · **Plan mode** : oui

**Prompt**

```text
Lis CLAUDE.md, ADAPTERS_ARCHITECTURE.md (§ 1, § 3, § 5.1 à § 5.3, § 7 : règle 11, § 10 : AD-20) et
les règles communes du § 0 de ADAPTERS_PROMPTS.md (tu ne commites jamais). Lis
tests/support/adapter_contract.py, tests/support/adapter_cases.py et les tests existants de
SktimeAdapter, DartsAdapter et HierarchicalForecastAdapter.

Objectif : prouver que chaque adapter donne les mêmes prévisions que le même modèle utilisé
directement avec l'API de son paquet, sur des données que le paquet sait traiter seul.

1. Plan : pour chaque adapter, la liste des modèles comparés (au moins sktime : NaiveForecaster
   drift, ExponentialSmoothing, ThetaForecaster, SARIMAX avec X sans gap ; darts :
   ExponentialSmoothing, LinearRegressionModel avec lags de cible et de covariables passées /
   futures, un modèle 'row' comparé au régresseur sklearn ; hierarchicalforecast : aggregate +
   HierarchicalReconciliation.reconcile avec BottomUp, MinTrace ols et mint_shrink, en
   cross-section, en temporel et en cross-temporel pour BottomUp / ols), l'appel natif de
   référence (horizon relatif fh = gap + 1, ... ; predict(n) puis extraction des pas), les jeux
   (série et panel équilibré, gap 0 et gap > 0, plusieurs lignes de test), les tolérances, et la
   forme du champ AdapterCase.native_reference et de la fonction check_* de la règle 11. Signale
   tout écart d'API du paquet qui empêcherait la comparaison. Attends ma validation.
2. Implémente la règle 11 dans la batterie de contrat (validée sur les adapters de référence de
   tests/support/estimators.py et sur un mutant qui décale l'horizon d'un pas) et les références
   natives des cas existants ; ajoute les comparaisons qui ne passent pas par la batterie
   (hierarchicalforecast temporel et cross-temporel) dans les fichiers de tests de chaque adapter.
3. Un écart trouvé est un défaut à diagnostiquer : explique-le-moi (adapter ou paquet tiers ?)
   avant de corriger l'adapter ; ne relâche jamais une tolérance pour faire passer un test.
4. Mets à jour le § 7 (champ et cas couverts) et le journal des décisions.
```

**Message de commit suggéré**

```text
test(adapters): check every adapter against its package used natively

- Contract rule comparing adapter predictions with the same model fitted through
  the third-party API (relative horizon, predict(n), aggregate + reconcile)
- Native references for the sktime, darts and hierarchicalforecast cases, series and panels,
  with and without gap
```

---

## Session 10 — Agrégation d'experts en ligne native (BOA, MLpol)

**Modèle** : Opus · **Effort** : high · **Plan mode** : oui

**Prompt**

```text
Lis CLAUDE.md, ADAPTERS_ARCHITECTURE.md (§ 2.3, § 3, § 5.4, § 7, § 9 : Q4 et Q12, § 10 : AD-18) et
les règles communes du § 0 de ADAPTERS_PROMPTS.md (tu ne commites jamais). Lis les articles de
référence des deux algorithmes (Wintenberger 2017 pour BOA ; Gaillard, Stoltz et van Erven 2014
pour MLpol) et le code d'opera-python (opera/mixture.py et ses fonctions de mise à jour, commit
9f8203363ba75206e9beb02002e3420037456200) comme référence d'implémentation.

Objectif : agrégateur d'experts en ligne natif, sans dépendance à opera, pour séries temporelles et
panels, compatible cross_val_score et GridSearchCV, en remplacement de OperaAdapter.

1. Plan : emplacement et nom (proposition du § 5.4 : tsforecast/ensemble/, OnlineAggregator) ;
   noyau pur des mises à jour BOA et MLpol (état, perte et gradient interchangeables : mse, mae,
   pinball) ; mode méta-estimateur (experts en _BaseComposition, prévisions hors échantillon des
   experts par splitter interne, agrégation séquentielle triée par date, réajustement des experts)
   et mode passthrough ; pooling global / per_entity, lignes d'une même date, entité inconnue ;
   poids finaux au predict ; partial_fit ; coût (nombre d'ajustements d'experts) et moyens de le
   borner. Attends ma validation.
2. Supprime tsforecast/adapters/opera.py, son export, l'extra adapters-opera (pyproject.toml,
   adapters-all, uv.lock régénéré), son entrée du conftest.py racine et de
   tests/unit/adapters/test_init.py.
3. Implémente, docstrings Google avec doctests (mode passthrough, données minuscules).
4. Tests : valeurs de référence calculées une fois avec opera dans un environnement jetable du
   scratchpad (jamais dans .venv), recopiées en littéraux (BOA avec et sans gradient, MLpol, mse et
   mae) ; poids sur le simplexe ; convergence vers le meilleur expert sur un jeu où un expert
   domine ; aucune prévision in-sample utilisée pour les poids ; per_entity vs global ;
   batterie de contrat (deux modes ; règle 11 sans référence native, les littéraux ci-dessus en
   tenant lieu) ; GridSearchCV sur aggregation et sur un paramètre imbriqué d'expert
   (experts__ridge__alpha) ; cross_val_score panel.
5. CLAUDE.md : nouveau sous-paquet dans l'arborescence et sa description. Mets à jour § 5.4, § 6
   et le journal des décisions. Ne touche pas au notebook.
```

**Message de commit suggéré**

```text
feat(ensemble): add a native online expert aggregator (BOA, MLpol)

- Pure update kernel with pluggable losses (mse, mae, pinball); experts fitted out of
  sample with a temporal splitter, aggregation run in date order, final weights at predict
- Meta-estimator and passthrough modes, global or per-entity pooling, partial_fit
- Remove OperaAdapter and the adapters-opera extra; reference values computed once with opera
```

---

## Session 11 — Notebook : section agrégation d'experts

**Modèle** : Sonnet · **Effort** : medium · **Plan mode** : non

**Prompt**

```text
Lis CLAUDE.md, ADAPTERS_ARCHITECTURE.md (§ 5.4, § 8) et les règles communes du § 0 de
ADAPTERS_PROMPTS.md (tu ne commites jamais). Lis le code et les tests de l'agrégateur natif
(emplacement fixé en session 10, journal des décisions).

Objectif : réécrire la section 3.7 de notebooks/5 - Adapters.ipynb (ancienne section opera)
selon le gabarit du § 8 : principe de l'agrégation en ligne (BOA, MLpol, différence avec une
moyenne ou un stacking), série temporelle et panel (pooling global et per_entity), mode
méta-estimateur avec des experts hétérogènes (dont, si utile, un adapter d'une section
précédente) et mode passthrough, évolution des poids (graphique), comparaison aux experts seuls
et à leur moyenne, cross_val_score, GridSearchCV (algorithme, perte, paramètre d'expert
imbriqué), partial_fit, limites. Retire toute mention d'opera. Exécute le notebook (nbclient) et
sauvegarde-le avec ses sorties.
```

**Message de commit suggéré**

```text
docs(notebooks): illustrate native online expert aggregation

- Series and panel examples (global and per-entity pooling), meta-estimator and passthrough modes
- Weight trajectories, comparison with single experts, cross_val_score and GridSearchCV
```

---

## Session 12 — Modèles de fondation : adapter, protocole, backends Chronos et `callable`

**Modèle** : Opus · **Effort** : xhigh · **Plan mode** : oui

**Prompt**

```text
Lis CLAUDE.md, ADAPTERS_ARCHITECTURE.md (§ 1, § 2.3, § 3, § 4, § 5.5, § 6, § 7, § 9 : Q8) et les
règles communes du § 0 de ADAPTERS_PROMPTS.md (tu ne commites jamais). Consulte la documentation à
jour de chronos-forecasting (README GitHub amazon-science/chronos-forecasting, code de
Chronos2Pipeline) ainsi que les cartes Hugging Face mistralai/Timestral-209M et
theforecastingcompany/t0-gamma, pour que le protocole couvre aussi ces deux familles.

Objectif : FoundationModelAdapter générique à backends, compatible séries temporelles, panels,
cross_val_score et GridSearchCV.

1. Plan : protocole ForecastBackend / ForecastRequest / ForecastResult et déclaration de
   capacités, vérifié contre les trois API (Chronos-2, Timestral, t0) ; registre et résolution du
   backend depuis model_id ; sémantique fit / predict du § 5.5 (contexte mémorisé par entité,
   nombre de pas déduit des index, extraction des pas demandés, lignes du gap déclarées
   manquantes, covariables passées / futures) ; cache de modèles au niveau du processus et
   interaction avec clone, GridSearchCV et n_jobs ; quantiles (predict_quantiles) ; mise en lots ;
   périphérique ; extras adapters-chronos (et la place des futurs adapters-timestral,
   adapters-t0). Donne-moi aussi ton avis argumenté : limites du paradigme pour ces modèles, coût
   d'une validation croisée, ce qu'il vaut mieux ne pas promettre. Attends ma validation.
2. Implémente tsforecast/adapters/foundation/ (adapter, protocole, registre, backends chronos et
   callable — le second permet de brancher n'importe quel modèle par une fonction).
3. Tests : logique de l'adapter avec un backend factice sans réseau (batterie de contrat
   complète, alignement des pas avec gap > 0, panel déséquilibré, absence de fuite, covariables,
   quantiles, cache) ; test réel Chronos avec le plus petit modèle, marqué slow et network, dont
   la règle 11 (même contexte passé directement à Chronos2Pipeline : mêmes quantiles).
4. Mets à jour § 5.5, § 6 et le journal des décisions. Ne touche pas au notebook.
```

**Message de commit suggéré**

```text
feat(adapters): add FoundationModelAdapter with pluggable forecasting backends

- Backend protocol with declared capabilities, registry resolved from the model id
- Context stored per entity at fit; steps to each test row derived from the index at predict;
  past and future covariates when the backend supports them; quantile forecasts
- Process-level model cache compatible with clone and GridSearchCV
- Chronos and callable backends; offline contract tests with a fake backend, slow network test
```

---

## Session 13 — Modèles de fondation : backends Timestral et t0

**Modèle** : Sonnet · **Effort** : high · **Plan mode** : non

**Prompt**

```text
Lis CLAUDE.md, ADAPTERS_ARCHITECTURE.md (§ 2.3, § 5.5, § 6, § 10) et les règles communes du § 0 de
ADAPTERS_PROMPTS.md (tu ne commites jamais). Lis tsforecast/adapters/foundation/ (protocole,
registre, backend chronos, tests) : tu ajoutes des backends sans modifier le protocole. Si le
protocole ne suffit pas, arrête-toi et explique-moi pourquoi avant de le changer.

Objectif : backends timestral (mistralai/Timestral-*, paquet Git github.com/mistralai/timestral) et
t0 (theforecastingcompany/t0-*, paquet PyPI tfc-t0[torch]).

1. Lis les cartes Hugging Face et le code des deux paquets : format du contexte, covariables
   passées / futures, quantiles natifs, horizon maximal par passe, inférence par lots (batch_series
   et mask / group_ids pour t0), périphérique.
2. Ajoute les extras adapters-timestral (Git figé sur un SHA) et adapters-t0, régénère uv.lock,
   installe-les dans .venv (procédure de la mémoire du projet).
3. Implémente les deux backends, déclare leurs capacités, enregistre leurs préfixes d'identifiants.
4. Tests : tests hors ligne du mapping (paquet simulé) et tests réels avec Timestral-5M et t0-gamma
   sur CPU, marqués slow et network, dont la règle 11 (même contexte passé directement à
   TimestralForecaster / T0Forecaster : mêmes quantiles). Rappelle les licences dans les
   docstrings.
5. Mets à jour § 2.3 / § 5.5 et le journal des décisions.
```

**Message de commit suggéré**

```text
feat(adapters): add Timestral and t0 backends to FoundationModelAdapter

- Context, covariates and quantile mapping for mistralai/Timestral-* and
  theforecastingcompany/t0-* models, batched inference
- adapters-timestral and adapters-t0 extras; offline mapping tests and slow network tests
```

---

## Session 14 — Notebook : section modèles de fondation

**Modèle** : Sonnet · **Effort** : medium · **Plan mode** : non

**Prompt**

```text
Lis CLAUDE.md, ADAPTERS_ARCHITECTURE.md (§ 5.5, § 8) et les règles communes du § 0 de
ADAPTERS_PROMPTS.md (tu ne commites jamais). Lis le code et les tests de tsforecast/adapters/foundation/.

Objectif : ajouter une section 3.8 « Modèles de fondation (Hugging Face) » à
notebooks/5 - Adapters.ipynb selon le gabarit du § 8 : principe (zéro-shot, ce que fit et
predict font dans le cadre tsforecast, ce que GridSearchCV peut régler), série temporelle et panel
avec Chronos, Timestral et t0 (plus petits modèles, CPU), covariables avec / sans,
predict_quantiles et intervalles tracés, backend callable (exemple minimal), cross_val_score,
GridSearchCV sur model_id / context_length, comparaison aux adapters précédents, licences et
limites (coût, n_jobs, téléchargements). Exécute le notebook (nbclient) et sauvegarde-le avec ses
sorties ; signale la durée d'exécution de la section.
```

**Message de commit suggéré**

```text
docs(notebooks): illustrate zero-shot foundation models with FoundationModelAdapter

- Chronos, Timestral and t0 on series and panel data, with and without covariates
- Quantile forecasts, callable backend, cross_val_score and GridSearchCV over inference settings
```

---

## Session 15 — Documentation : page concept et tutoriel des adapters

**Modèle** : Sonnet · **Effort** : high · **Plan mode** : oui

**Prompt**

```text
Lis CLAUDE.md (sections Documentation et Règles de rédaction du code), ADAPTERS_ARCHITECTURE.md en
entier et les règles communes du § 0 de ADAPTERS_PROMPTS.md (tu ne commites jamais). Prends pour
modèles de structure et de ton docs/concepts/sklearn_extensions.md et
docs/tutorials/sklearn_extensions.md, ainsi que docs/tutorials/pseudo_real_time_forecast.md pour la
construction du jeu supervisé (origine, horizon, délai, gap = h + d - 1). Lis le code, les docstrings
et les tests de tsforecast/adapters/ : la documentation décrit l'API réelle, jamais celle du
document d'architecture si les deux divergent (signale alors l'écart).

Objectif : créer docs/concepts/adapters.md et docs/tutorials/adapters.md, en français.

1. Plan : propose le plan détaillé des deux pages (titres, contenu de chaque section, exemples
   prévus, schémas éventuels) et attends ma validation. Points attendus :
   - concept : le problème (modèles tiers qui gèrent eux-mêmes l'horizon, formats propriétaires,
     incompatibilité avec cross_val_score / GridSearchCV / XYPipeline), le principe « l'horizon
     appartient à tsforecast, l'adapter apprend y depuis X ligne à ligne sans décalage », le
     contrat commun (paramètres, objet tiers jamais modifié, sortie dans l'ordre des lignes de X,
     séries temporelles et panels, erreurs explicites, dépendances optionnelles), puis une section
     par adapter (sktime, darts, hierarchicalforecast avec ses trois modes et le multi-modèle,
     modèles de fondation et leurs backends ; une section sur l'agrégateur d'experts natif BOA /
     MLpol, qui combine leurs prévisions) : ce que fit et predict font, ce que
     GridSearchCV peut régler, limites ; un tableau de choix « quel adapter pour quel besoin » ;
     « Pour aller plus loin » (tutoriel, pages API, notebook) ;
   - tutoriel : table des matières, données (série temporelle et panel construits entité par
     entité), puis une section par adapter avec un exemple minimal série, un exemple panel,
     cross_val_score avec un splitter de tsforecast, GridSearchCV, et le tableau d'arguments ;
     installation de chaque extra en tête de section ;
   - schéma draw.io du principe (lignes indexées par origine, gap, ce que voit chaque adapter) si
     tu le juges utile : sources dans docs/assets/drawio, PNG dans docs/assets/images (cf. mémoire
     du projet).
2. Rédige les pages en respectant les conventions de main : tableaux d'arguments sans bloc de
   signature, encadrés par <!-- doc-args: tsforecast.adapters.<Classe> --> et <!-- /doc-args -->,
   noms exactement égaux aux paramètres du constructeur ; exemples de code exécutables dont les
   sorties en commentaire sont celles de l'exécution (exécute chaque bloc et recopie la sortie,
   ne l'invente jamais) ; données minuscules et déterministes ; modèles de fondation sur CPU avec
   le plus petit modèle, en précisant que l'exemple télécharge des poids.
3. Ajoute les deux pages à la navigation de mkdocs.yml (Concepts et Tutoriels) et une ligne au
   tableau de docs/index.md.
4. Vérifie : mkdocs build --strict, scripts/check_conventions.py --rule all (doc-args en
   particulier), et réexécute tous les blocs de code du tutoriel pour confirmer les sorties.
```

**Critères de fin** : deux pages relues par rapport au code ; tous les exemples exécutés et leurs
sorties à jour ; `mkdocs build --strict` et `check_conventions` verts.

**Message de commit suggéré**

```text
docs(adapters): add concept and tutorial pages for the third-party adapters

- Concept page: the forecasting horizon belongs to tsforecast, shared adapter contract,
  per-adapter behaviour and limits, choice table
- Tutorial: series and panel examples, cross_val_score and GridSearchCV for each adapter,
  argument tables checked against the constructors
- Navigation and home page entries
```

---

## Sessions 15b à 15h — Retours de relecture de la documentation et du notebook

Ces sessions traitent les remarques faites à la relecture du notebook et des pages de la session 15
(questions Q14 à Q20 du § 9 de `ADAPTERS_ARCHITECTURE.md`). La table des matières du notebook et la
limite des modèles de fondation sur leurs données d'entraînement ont été ajoutées hors session. Les
sessions 15b à 15g sont des sessions de code (avec tests et mise à jour des pages concept et
tutoriel pour ce qu'elles changent) ; la session 15h illustre l'ensemble dans le notebook.

## Session 15b — `HierarchicalForecastAdapter` : combinaison par un estimateur, `temporal_origin`

**Modèle** : Opus · **Effort** : high · **Plan mode** : oui

**Prompt**

```text
Lis CLAUDE.md, ADAPTERS_ARCHITECTURE.md (§ 1, § 3, § 5.3, § 5.4, § 9 : Q14 et Q15, § 10) et les
règles communes du § 0 de ADAPTERS_PROMPTS.md (tu ne commites jamais). Lis le code et les tests de
tsforecast/adapters/hierarchicalforecast/ et de tsforecast/ensemble/online.py.

Objectif 1 (Q15) : model_combination accepte, en plus de None, 'mean' et {niveau: colonne}, un
régresseur sklearn (par exemple OnlineAggregator('passthrough', pooling='per_entity'), qui apprend
alors des poids par nœud, les entités étant les niveaux d'index autres que la date) et un mapping
{niveau: colonne ou régresseur}. Points à trancher en plan mode, avec ma validation :
- le régresseur est cloné au fit (jamais modifié), ajusté sur les colonnes de prévision de base des
  lignes d'entraînement à cible finie (colonnes d'intervalle exclues), index intact ; attribut ajusté
  à nommer ; GridSearchCV règle model_combination__<paramètre> (get_params profond de sklearn) ;
- un régresseur commun à tous les nœuds, ou un par niveau avec le mapping ;
- réconciliateurs qui lisent les lignes d'entraînement (MinTrace mint_shrink...) : leurs prévisions
  combinées doivent être hors échantillon du combinateur (une prévision ajustée sur sa propre cible
  sous-estime les erreurs). Proposer : prévisions séquentielles honnêtes pour OnlineAggregator
  (poids d'avant chaque date, cf. weights_history_ et oos_predictions_), plis temporels internes
  pour un régresseur quelconque, ou refus explicite dans une première version ;
- intervalles 'normality' (colonnes -lo- / -hi-) avec un combinateur : refus explicite ou règle
  de combinaison ;
- modes temporel et cross-temporel (entités = nœud × niveau temporel) ;
- règle d'équivalence au paquet natif de la batterie de contrat : référence = combinaison calculée
  à la main puis réconciliation directe par hierarchicalforecast.

Objectif 2 (Q14) : ne pas ajouter de paramètre d'horizon (AD-01). Documenter dans
docs/concepts/adapters.md et docs/tutorials/adapters.md la recette des lignes indexées par origine :
temporal_origin = début de la période cible − h pas de la grille fine (exemple exécuté : grille
mensuelle, années civiles des cibles, h = 2, avec period_splits), et mentionner l'indexation par
date cible en amont comme équivalente pour la seule réconciliation (même gap en lignes).

Objectif 3 : dans la page concept, à la limite « En temporel et cross-temporel, les réconciliateurs
et les intervalles qui lisent les erreurs d'entraînement sont refusés », énoncer la raison :
hierarchicalforecast ne les implémente pas en temporel, et l'unité d'observation y est la période
du niveau le plus agrégé (une matrice de covariance de tous les nœuds temporels estimée sur un
vecteur d'erreurs par année d'entraînement). Ce n'est pas une question de fuite.

Tests (batterie de contrat, absence de fuite, GridSearchCV sur model_combination__<paramètre>,
panel, temporel), docstrings Google avec doctests, § 5.3 et journal des décisions mis à jour,
check_conventions, tutoriel (tableau doc-args, sorties exécutées), mkdocs build --strict.
```

**Message de commit suggéré**

```text
feat(adapters): combine base forecasts with a scikit-learn regressor before reconciliation

- model_combination accepts a regressor or a {level: column or regressor} mapping
- Documented recipe for temporal hierarchies of rows indexed by forecast origin
```

---

## Session 15c — `HierarchicalForecastAdapter` : agrégat aux décompositions multiples

**Modèle** : Opus · **Effort** : xhigh · **Plan mode** : oui

**Prompt**

```text
Lis CLAUDE.md, ADAPTERS_ARCHITECTURE.md (§ 5.3, § 7, § 9 : Q16, § 10) et les règles communes du § 0
de ADAPTERS_PROMPTS.md (tu ne commites jamais). Lis le code et les tests de
tsforecast/adapters/hierarchicalforecast/ (_structure.py en particulier).

Contexte : un indicateur agrégé peut se construire de plusieurs manières (le PIB par les revenus et
par la demande). Une structure groupée (liste de niveaux d'index) ne le couvre que si les feuilles
sont croisées (région × produit). Ici, les feuilles des deux décompositions sont des séries
distinctes : a = b + c = d + e + f n'est pas de la forme y = S·b avec des feuilles libres, c'est une
contrainte linéaire entre feuilles (b + c − d − e − f = 0). Références à vérifier : Athanasopoulos
et al. (2020, PIB australien, revenus et dépenses), Bisaglia, Di Fonzo et Girolimetto (2020),
Girolimetto et Di Fonzo (2023, réconciliation sous contraintes linéaires générales ; FoReco,
cons_mat).

Objectif : permettre à HierarchicalForecastAdapter de réconcilier un agrégat aux décompositions
multiples. Points à trancher en plan mode, avec ma validation :
- syntaxe : {parent: [[enfants de la décomposition 1], [enfants de la décomposition 2]]} dans
  l'arbre (une liste de listes), décompositions emboîtables (un enfant peut lui-même se
  décomposer) ; profondeurs et noms de niveaux ;
- calcul : base de séries libres (matrice S à coefficients 0, 1 et −1, passée à hierarchicalforecast
  si son code l'accepte — à vérifier) ou projection sous contraintes calculée par l'adapter
  (ỹ = ŷ − W C'(C W C')⁻¹ C ŷ) ; montrer numériquement que MinTrace ne dépend pas de la base choisie ;
- réconciliateurs acceptés : MinTrace ols, wls_var, mint_shrink, mint_cov (projections) ; refus
  explicite de BottomUp, TopDown, MiddleOut, wls_struct (sommes de lignes nulles) et ERM sauf preuve
  du contraire ;
- écart statistique : documenter l'ajout d'une feuille d'écart à une décomposition quand les
  approches ne s'égalisent pas dans les données ;
- summing_matrix, diagnose (cohérence de chaque décomposition), copies, modes temporel et
  cross-temporel (produit de Kronecker valable ou refus explicite) ;
- équivalence au paquet natif : si hierarchicalforecast ne sait pas traiter la structure, référence
  analytique (projection sous contraintes) à la place, journalisée en décision.

Tests unitaires et de contrat, docstrings et doctests, § 5.3 et journal des décisions, page concept
et tutoriel (exemple exécuté), check_conventions, mkdocs build --strict. Ne touche pas au notebook
(session 15h).
```

**Message de commit suggéré**

```text
feat(adapters): reconcile aggregates built from several decompositions

- Trees accept several lists of children per parent (income and expenditure sides of an aggregate)
- Projection reconcilers only; explicit refusal of bottom-up, top-down and structural scaling
```

---

## Session 15d — `OnlineAggregator` : oracles et regrets

**Modèle** : Opus · **Effort** : high · **Plan mode** : oui

**Prompt**

```text
Lis CLAUDE.md, ADAPTERS_ARCHITECTURE.md (§ 5.4, § 9 : Q17, § 10) et les règles communes du § 0 de
ADAPTERS_PROMPTS.md (tu ne commites jamais). Lis tsforecast/ensemble/ et ses tests.

Objectif 1 (Q17) : exposer, pour étudier l'ajustement, les oracles auxquels l'agrégation se compare
et le regret de l'agrégation. Points à trancher en plan mode, avec ma validation :
- oracles : meilleur expert fixe, meilleure combinaison convexe fixe (simplexe), meilleure
  combinaison linéaire fixe (comme oracle() d'opera R) ; calcul pour chaque perte ('mse' : programme
  quadratique sur le simplexe, 'mae' / 'pinball' : programme linéaire, Loss fournie : optimisation
  générique) ; scipy est installé avec scikit-learn : décider s'il faut le déclarer ;
- API : fonction publique pure de tsforecast.ensemble (prévisions d'experts, cible, perte) et
  méthode de l'agrégateur ajusté sur sa séquence d'entraînement (oos_predictions_ en méta-estimateur ;
  X et y à repasser en passthrough, ou historique des pertes stocké au fit / partial_fit) ;
- sorties : poids de chaque oracle, pertes cumulées par date de l'agrégation et des oracles, regrets
  cumulés (perte de l'agrégation − perte de l'oracle), par entité en pooling='per_entity' ;
- rappeler dans la docstring que loss_gradient=True vise la meilleure combinaison convexe et False
  le meilleur expert, et qu'un oracle est calculé a posteriori (il voit toute la séquence : ce n'est
  pas une prévision réalisable).

Objectif 2 (Q3 de la relecture) : clarifier dans docs/concepts/adapters.md la différence entre
pooling='per_entity' et un splitter PerEntity : PanelOutOfSampleSplitPerEntity n'entraîne chaque pli
que sur l'entité testée (experts et poids locaux), et le refit de GridSearchCV se fait ensuite sur
tout le panel ; pooling='per_entity' garde des experts mutualisés et apprend des poids par entité
(poids globaux pour une entité inconnue) ; pooling='global' mutualise tout. Tableau des trois
combinaisons.

Tests (valeurs d'or sur données minuscules, invariances, per_entity, partial_fit), doctests,
§ 5.4 et journal des décisions, tutoriel (doc-args, sorties exécutées), check_conventions,
mkdocs build --strict.
```

**Message de commit suggéré**

```text
feat(ensemble): expose oracle combinations and regrets of OnlineAggregator

- Best expert, best convex and best linear combinations for every loss
- Cumulative losses and regrets per date, per entity with pooling='per_entity'
```

---

## Session 15e — Crossvals : tests en périodes calendaires, place de `period_splits`

**Modèle** : Opus · **Effort** : high · **Plan mode** : oui

**Prompt**

```text
Lis CLAUDE.md, ADAPTERS_ARCHITECTURE.md (§ 5.3 temporel, § 9 : Q18, § 10) et les règles communes du
§ 0 de ADAPTERS_PROMPTS.md (tu ne commites jamais). Lis tsforecast/crossvals/, leurs tests et
docs/concepts/cross_validation.md, puis tsforecast/adapters/hierarchicalforecast/splits.py et
_temporal.py.

Constat : un splitter générique ne connaît que la date de chaque ligne. Il peut tester des périodes
calendaires complètes, mais pas exclure de l'entraînement un agrégat temporel daté du début de sa
période qui chevauche le gap ou le test : period_splits le fait parce qu'il connaît la période
couverte par chaque ligne.

Objectif (Q18), à trancher en plan mode avec ma validation :
1. Splitters hors échantillon existants (séries, panels, par entité) : test_size accepte un alias de
   période ('YE', '2QE', 'YE-JUN' pour des exercices décalés) en plus d'un nombre de lignes : chaque
   pli teste une période calendaire complète, les n_splits dernières ; gap reste compté en pas de la
   grille. Cas limites : période incomplète en fin de données, grille de début ou de fin de période,
   panel déséquilibré, test_indices, max_train_size. Variante dans l'échantillon si pertinente.
2. period_splits : le remplacer par un splitter de tsforecast.crossvals (split / get_n_splits,
   clonable, utilisable dans GridSearchCV) qui garde la règle des agrégats chevauchants ; déplacer
   le calendrier des périodes (pur pandas) dans tsforecast.utils pour que crossvals ne dépende pas
   des adapters ; mettre à jour toutes les références (adapter, tests, notebook, documentation).
3. Entraînement en périodes complètes : inutile tant que la réconciliation temporelle ne lit aucune
   ligne d'entraînement ; le noter dans la documentation (un transformateur XY qui retirerait au fit
   les périodes incomplètes ne servirait qu'avec des réconciliateurs temporels insample).

Tests (unitaires et intégration, résolution des dates, désordre), doctests, pages concept et
tutoriel des crossvals et des adapters, CLAUDE.md (arborescence de crossvals), check_conventions,
mkdocs build --strict. Exécute le notebook des adapters si une de ses cellules change.
```

**Message de commit suggéré**

```text
feat(crossvals): test complete calendar periods and split temporal hierarchies

- test_size accepts a period alias in the out-of-sample splitters
- Temporal hierarchy splitter moved to tsforecast.crossvals, calendar helpers to tsforecast.utils
```

---

## Session 15f — Grille régulière : audit d'`IndexRegularizer` et préparation des données

**Modèle** : Opus · **Effort** : high · **Plan mode** : oui

**Prompt**

```text
Lis CLAUDE.md, ADAPTERS_ARCHITECTURE.md (§ 3.2, § 9 : Q19, § 10) et les règles communes du § 0 de
ADAPTERS_PROMPTS.md (tu ne commites jamais). Lis tsforecast/utils/frequency/ (regularizer.py,
aligner.py, detector.py), tsforecast/utils/time/ (get_labelled_period), la détection de grille des
adapters (TemporalLayout, steps_between dans tsforecast/adapters/_base.py) et leurs messages
d'erreur.

Constats de la relecture, à confirmer :
- les adapters acceptent déjà des trous sur une grille régulière ; regularize ne fait que les
  remplacer par des lignes NaN (sans effet pour darts 'global' / 'local', qui refusent les deux) ;
- une date hors grille est retirée avec un avertissement si une fréquence est détectable, sinon
  ValueError : aucune date n'est recalée sur la grille ;
- positions mélangées entre entités (MS et ME) : refus ;
- per_entity=False réécrit une entité trimestrielle sur la grille mensuelle avec des NaN, ce qui
  n'est pas une agrégation (FrequencyAligner, RollingAggregator ou HighFrequencyImputer le font).

Objectif (Q19), à trancher en plan mode avec ma validation :
1. Audit d'IndexRegularizer sur les cas réalistes (séries et panels mensuels, trimestriels,
   journaliers ouvrés, jours fériés, positions mélangées, dates hors grille, fréquences
   différentes entre entités) : ce qui convient, ce qui manque.
2. Fonctions auxiliaires si elles manquent, sans dupliquer l'existant : recalage des dates sur
   l'étiquette de leur période d'une grille donnée (doublons refusés), harmonisation des positions,
   diagnostic de grille rendant la fréquence, les trous et les dates hors grille par entité.
3. Pas d'étape de Pipeline ni d'XYPipeline : régulariser change le nombre de lignes, alors que
   predict doit rendre une prévision par ligne reçue ; la préparation se fait en amont du jeu
   supervisé. Le justifier dans la documentation.
4. Messages d'erreur des adapters sur une grille indétectable : renvoyer vers la fonction de
   préparation adaptée.
5. Documentation : partout où docs/concepts/adapters.md et docs/tutorials/adapters.md évoquent la
   grille régulière, un paragraphe « Préparer une grille régulière » (exemple exécuté) ; page
   concept des utilitaires de fréquence si elle existe. Ne touche pas au notebook (session 15h).

Tests (cas ci-dessus, résolution des dates, panels), doctests, check_conventions,
mkdocs build --strict.
```

**Message de commit suggéré**

```text
feat(utils): prepare regular time grids for the adapters

- <fonctions ajoutées ou corrigées>
- Adapter errors point to the preparation helpers; documentation of the regular grid requirement
```

---

## Session 15g — Covariables connues sur le `gap`

**Modèle** : Opus · **Effort** : xhigh · **Plan mode** : oui

**Prompt**

```text
Lis CLAUDE.md, ADAPTERS_ARCHITECTURE.md (§ 1, § 3, § 5.1, § 5.2, § 5.5, § 9 : Q20, § 10), les règles
communes du § 0 de ADAPTERS_PROMPTS.md (tu ne commites jamais) et
docs/tutorials/pseudo_real_time_forecast.md. Lis tsforecast/xy/ (DropNaNTarget, XYPipeline),
tsforecast/crossvals/ et les adapters sktime, darts et de fondation.

Constat : à l'origine T, les lignes T − h − d + 1 à T − 1 ont leurs covariables X connues mais pas
leur cible y(t + h). Le splitter (gap = h + d − 1) les retire de l'entraînement comme du test : un
forecaster qui lit X à chaque date jusqu'à la prévision (SARIMAX, darts 'global' / 'local' avec
covariables, covariables connues des modèles de fondation) refuse alors la ligne. Le même problème
existe en production : DropNaNTarget retire ces lignes à cible non publiée.

Un splitter ne rend que des indices et ne peut pas masquer y. Proposition à valider en plan mode :
1. Une étape XY (tsforecast.xy) qui, au fit seulement, masque (NaN) la cible des lignes dont la
   cible n'était pas publiée à la fin de l'entraînement : les h + d − 1 dernières dates de la grille,
   par entité ou par rapport à la dernière date commune (à trancher) ; transform rend X inchangé.
   Avec un splitter à gap=0, le modèle voit X jusqu'à T − 1 et y jusqu'à T − h − d, exactement
   l'information de la production. En production, l'étape ne change rien (ces cibles sont déjà NaN).
2. Adapters sktime, darts ('global', 'local') et de fondation : les lignes d'entraînement finales à
   cible manquante (après la dernière cible finie de l'entité) sont lues comme covariables connues,
   jamais comme trous d'entraînement ; le nombre de pas reste compté depuis la dernière ligne
   d'entraînement ; un trou interne garde les règles actuelles. Mode 'row' et régressions :
   DropNaNTarget après l'étape, résultat identique au splitter avec gap.
3. Garde-fous : test d'absence de fuite (mêmes prévisions qu'avec gap = h + d − 1 pour un modèle
   qui ne lit pas X sur le gap ; aucune cible postérieure lue), ordre des étapes (le masque avant
   tout transformateur qui lit y), erreur explicite si une cible finie suit une cible masquée.
4. Alternatives à écarter ou retenir, avec leurs raisons : paramètre de splitter, paramètre
   d'adapter, lignes du gap dans le test avec un scorer qui les ignore.

Tests de contrat (règle d'équivalence au paquet natif comprise), docstrings et doctests, § 3 / § 5 et
journal des décisions, pages concept et tutoriel (dont le tutoriel pseudo temps réel), CLAUDE.md
(tsforecast/xy), check_conventions, mkdocs build --strict. Ne touche pas au notebook (session 15h).
```

**Message de commit suggéré**

```text
feat(adapters): read the covariates of the gap without their unpublished targets

- XY step hiding, at fit, the targets not yet published at the end of training
- sktime, darts and foundation adapters read trailing rows without target as known covariates
```

---

## Session 15h — Notebook et documentation : illustration des sessions 15b à 15g

**Modèle** : Sonnet · **Effort** : high · **Plan mode** : non

**Prompt**

```text
Lis CLAUDE.md, ADAPTERS_ARCHITECTURE.md (§ 8, § 10 : décisions des sessions 15b à 15g) et les règles
communes du § 0 de ADAPTERS_PROMPTS.md (tu ne commites jamais). Lis le code et les tests ajoutés
par les sessions 15b à 15g (git log), puis notebooks/5 - Adapters.ipynb.

Objectif : mettre le notebook à jour, au gabarit du § 8 et au ton des sections existantes.
1. Section hierarchicalforecast : un agrégat construit de deux manières, sans parler de PIB : la
   variable « a » des données hiérarchiques reçoit une seconde décomposition en nouvelles feuilles
   (générées dans la section 1.2, déterministes, avec ou sans écart statistique), réconciliée par
   MinTrace ; diagnose montre la cohérence des deux décompositions. Combinaison des prévisions de
   base par un OnlineAggregator (model_combination), comparée à 'mean'. Recette temporal_origin
   des lignes indexées par origine si elle n'y est pas.
2. Section agrégation d'experts : oracles et regrets (graphique des regrets cumulés), et la
   différence pooling='per_entity' / splitter PerEntity.
3. Partout où une grille régulière est exigée (sktime, darts, modèles de fondation) : renvoi vers
   les fonctions de préparation de grille, avec un court exemple à l'endroit le plus naturel.
4. Covariables connues sur le gap : SARIMAX (sktime) et un modèle de fondation avec covariables
   connues, avant / après l'étape XY de masquage, comparés au splitter avec gap.
5. Splitters en périodes calendaires là où period_splits était utilisé.
6. Table des matières (cellule d'introduction, ancres <a id>) mise à jour, numérotation continue.
Exécute le notebook de bout en bout (nbclient), sauvegarde-le avec ses sorties, signale la durée
des sections modifiées ; vérifie que docs/concepts/adapters.md et docs/tutorials/adapters.md
restent cohérents avec le notebook ; check_conventions et mkdocs build --strict.
```

**Message de commit suggéré**

```text
docs(notebooks): illustrate the review follow-ups of the adapters

- Aggregate built from two decompositions, combination by OnlineAggregator, oracles and regrets
- Regular grid preparation, covariates of the gap, calendar-period splitters
```

---

## Session 16 — Documentation : pages API, navigation, CLAUDE.md, README

**Modèle** : Sonnet · **Effort** : medium · **Plan mode** : non

**Prompt**

```text
Lis CLAUDE.md (section Documentation), ADAPTERS_ARCHITECTURE.md et les règles communes du § 0 de
ADAPTERS_PROMPTS.md (tu ne commites jamais).

Objectif : compléter la documentation de référence des adapters au standard de main.

0. Sur une hiérarchie temporelle au format long, un splitter générique avec test_size='YE' lève une ValueError. La page docs/concepts/cross_validation.md dit encore qu'il « peut tester des années complètes ».
1. Pages API docs/api/adapters/*.md et de l'agrégateur d'experts natif (mkdocstrings), une par
   classe publique et une pour le
   protocole et le registre des backends de modèles de fondation, sur le modèle des pages API
   existantes ; y compris les symboles publics ajoutés par les sessions 15b à 15g (oracles de
   l'agrégation, étape XY de masquage de la cible, splitters et utilitaires de grille) ; section « adapters » de la navigation de mkdocs.yml ; liens depuis
   docs/concepts/adapters.md et docs/tutorials/adapters.md.
2. CLAUDE.md : sous-paquet tsforecast/adapters dans l'arborescence et sa description (au même
   niveau de détail que les autres sous-paquets) ; mise à jour des sections « Implémenté » et
   « À implémenter ».
3. README.md : extras d'installation des adapters ; Timestral s'installe à part, depuis Git (AD-27).
4. Renommage du notebook selon Q2 du § 9 de ADAPTERS_ARCHITECTURE.md : pose-moi la question, et si
   je confirme, renomme-le et mets à jour toutes ses références.
5. Vérifie : mkdocs build --strict, scripts/check_conventions.py --rule all, doctests.
```

**Message de commit suggéré**

```text
docs(adapters): add API reference pages and document the adapters subpackage

- mkdocstrings pages for the adapters, the foundation-model backend protocol and registry
- CLAUDE.md and README updated with the adapters subpackage and installation extras
```

---

## Session 17 — Revue finale de la branche

**Modèle** : Opus · **Effort** : high · **Plan mode** : non

**Prompt**

```text
Lis CLAUDE.md, ADAPTERS_ARCHITECTURE.md et les règles communes du § 0 de ADAPTERS_PROMPTS.md (tu
ne commites jamais).

Objectif : revue de qb-adapters par rapport à main avant la pull request.

1. Lance /code-review high sur la branche (diff contre main) et lis le rapport.
2. Vérifie toi-même le contrat commun sur chaque adapter (§ 3) et la batterie de tests (§ 7,
   règle 11 d'équivalence au paquet natif comprise) :
   ce qui n'est pas couvert, ce qui est couvert mais faux.
3. Lance la suite complète (slow inclus, en arrière-plan : elle dépasse 10 min), les tests
   network si le réseau est disponible, les doctests, check_conventions, mkdocs build --strict, et
   l'exécution complète du notebook.
4. Corrige les défauts confirmés de gravité importante ; liste les autres.
5. Propose ce qu'il faut faire des fichiers ADAPTERS_*.md (Q9) et un texte de description de PR.
```

**Message de commit suggéré**

```text
fix(adapters): address final review findings

- <un point par correction>
```

---

## Sessions reportées — AutoGluon (hors séquence)

Ces deux sessions ne commencent **que lorsqu'une version publiée d'AutoGluon accepte `pandas>=3`**
(AutoGluon 1.6.3 déclare `pandas<2.4` ; ticket #5730, jalon « 2.0 Release »). Elles peuvent se
placer après n'importe quelle session ; si la branche a déjà été fusionnée, elles se font sur une
nouvelle branche issue de `main`.

## Session A1 — `AutoGluonAdapter`

**Modèle** : Opus · **Effort** : high · **Plan mode** : oui

**Prompt**

```text
Lis CLAUDE.md, ADAPTERS_ARCHITECTURE.md (§ 1, § 2.3, § 3, § 4, § 5.6, § 6, § 7, § 9 : Q13) et les
règles communes du § 0 de ADAPTERS_PROMPTS.md (tu ne commites jamais). Vérifie d'abord sur PyPI et
dans le pyproject / setup de la dernière version d'AutoGluon qu'elle accepte pandas 3, Python 3.13
et scikit-learn 1.9 ; sinon arrête-toi et dis-le-moi. Consulte la documentation à jour de
autogluon.timeseries (TimeSeriesPredictor, TimeSeriesDataFrame, known_covariates) et de
autogluon.tabular (TabularPredictor).

Objectif : AutoGluonAdapter pour séries temporelles et panels, compatible cross_val_score et
GridSearchCV, sans décalage ni paramètre d'horizon utilisateur.

1. Plan : tranche Q13 avec moi (horizon fixé au constructeur d'AutoGluon contre nombre de pas déduit
   des index ; mode TimeSeriesPredictor et / ou mode 'row' sur TabularPredictor) ; mapping des
   données (TimeSeriesDataFrame, item_id, timestamp, covariables connues et passées, lignes du gap
   jamais inventées) ; répertoires de modèles (path) et clone / GridSearchCV / n_jobs ; coût
   (presets, time_limit) et déterminisme ; extra adapters-autogluon et job CI. Attends ma
   validation.
2. Ajoute l'extra, régénère uv.lock, installe-le dans .venv (procédure de la mémoire du projet).
3. Implémente, docstrings Google avec doctests (données minuscules, preset le plus rapide).
4. Tests : batterie de contrat (règle 11 comprise : même prédicteur ajusté directement par
   l'API d'AutoGluon), alignement des pas avec gap > 0, panel déséquilibré, covariables, absence de
   fuite ; tests lents marqués slow.
5. Mets à jour § 2.3, § 5.6, § 6, § 9 et le journal des décisions. Ne touche pas au notebook.
```

**Message de commit suggéré**

```text
feat(adapters): add AutoGluonAdapter

- <mode(s) retenu(s) et traitement de l'horizon>
- adapters-autogluon extra; contract tests including the native-equivalence rule
```

---

## Session A2 — Notebook : section AutoGluon

**Modèle** : Sonnet · **Effort** : medium · **Plan mode** : non

**Prompt**

```text
Lis CLAUDE.md, ADAPTERS_ARCHITECTURE.md (§ 5.6, § 8) et les règles communes du § 0 de
ADAPTERS_PROMPTS.md (tu ne commites jamais). Lis le code et les tests de
tsforecast/adapters/autogluon.py.

Objectif : ajouter une section AutoGluon à notebooks/5 - Adapters.ipynb (ou au notebook
renommé) selon le gabarit du § 8 : principe et mapping, série temporelle et panel, covariables,
cross_val_score, GridSearchCV sur un paramètre peu coûteux, comparaison aux adapters précédents,
coût et limites. Mets à jour les pages docs/concepts/adapters.md et docs/tutorials/adapters.md si
elles existent déjà (tableau d'arguments doc-args, sorties exécutées). Exécute le notebook
(nbclient) et sauvegarde-le avec ses sorties ; signale la durée d'exécution de la section.
```

**Message de commit suggéré**

```text
docs(adapters): illustrate AutoGluonAdapter in the notebook and the documentation
```
