# Prompts des sessions — branche `qb-models`

Ce fichier liste, dans l'ordre, les sessions Claude Code qui intègrent le module `models` dans
`tsforecast`, sous le nom `tsforecast.explain`. Chaque session s'appuie sur `MODELS_ARCHITECTURE.md` (état des lieux, cible,
questions ouvertes, journal des décisions).

**Mode d'emploi**

1. Avant la première session, committer ces deux fichiers sur `qb-models` pour que les diffs des
   sessions suivantes ne contiennent que le travail de la session
   (`docs: add models architecture and session prompts`).
2. Pour chaque session, ouvrir une **nouvelle** session Claude Code, régler le modèle (`/model`) et
   l'effort, activer le plan mode si indiqué (Shift+Tab), puis coller le bloc « Prompt ».
3. En fin de session, relire le diff, ajuster le message de commit proposé et committer soi-même.
   Une session ne commence que sur un arbre de travail propre.

**Choix des modèles.** Opus pour les sessions de conception et de refonte (contrat sklearn,
calculateurs et explainers, revue finale). Sonnet pour les sessions qui appliquent un contrat déjà
fixé (rédaction, notebook, documentation). Haiku n'est recommandé pour aucune
session. La reprise des commentaires demande un jugement sur le français, et les autres sessions
un jugement sur des API tierces.

**Plan mode.** Activé quand la session doit d'abord produire un diagnostic ou un design à valider.
Désactivé quand le contrat est fixé.

| # | Session | Modèle | Effort | Plan mode |
|---|---|---|---|---|
| 1 | Décisions, déplacement dans `tsforecast`, dépendances et imports | Opus | high | Oui |
| 2 | Méta-estimateur conforme à sklearn | Opus | xhigh | Oui |
| 3 | Calculateurs, explainers et filiation des variables | Opus | xhigh | Oui |
| 4 | Conventions de rédaction, doctests et couverture | Sonnet | high | Non |
| 5 | Notebook `6 - Explainable models.ipynb` | Sonnet | high | Non |
| 6 | Page concept, tutoriel et schémas | Sonnet | high | Oui |
| 7 | Pages API, navigation, `CLAUDE.md`, `README.md` | Sonnet | medium | Non |
| 8 | Revue finale de la branche | Opus | high | Non |

Les sessions 1, 2 et 3 se suivent. La session 3 réécrit les calculateurs que la session 2 appelle,
et la session 2 fixe l'interface que la session 3 sert. La session 4 passe sur tout le code une fois
celui-ci stabilisé. Les sessions 5 et 6 sont indépendantes l'une de l'autre et viennent après la
session 4. La session 7 suit la session 6, la session 8 clôt la branche.

Le paquet n'intègre aucune visualisation (§ 4.6 et § 10 du document d'architecture). Les
graphiques n'apparaissent que dans le notebook et le tutoriel.

---

## 0. Règles communes (rappelées par chaque prompt)

- Lire `CLAUDE.md` puis `MODELS_ARCHITECTURE.md` avant toute action.
- **Ne jamais committer** : ni `git commit`, ni `git push`, ni `git stash`, ni `git rebase`.
- Aucun commentaire, docstring ou test ne cite `MODELS_ARCHITECTURE.md`, `MODELS_PROMPTS.md`,
  leurs sections ou leurs identifiants (`D12`, `Q3`). C'est la règle d'autoportance de `CLAUDE.md`.
- Une décision qui tranche une question ouverte ou s'écarte du document d'architecture s'inscrit
  dans son § 10, et le § 9 est mis à jour.
- Tests avec `.venv/Scripts/python.exe -m pytest ... -q -p no:cacheprovider`. Conventions avec
  `.venv/Scripts/python.exe scripts/check_conventions.py --rule all`. Notebooks exécutés en mémoire
  avec `nbformat` et `nbclient`, `PYTHONPATH` à la racine du dépôt (cf. mémoire du projet).
- Style des textes rédigés (docstrings exceptées, qui sont en anglais) : phrases claires et
  courtes, avec un verbe. Pas de « : » ni de « ; » superflus qui allongent les phrases.
- Rester dans le périmètre de la session et signaler, sans le corriger, ce qui en sort.
- Fin de session : lancer les tests pertinents, afficher `git status` et `git diff --stat`, résumer
  ce qui a été fait, ce qui reste et les points à relire, puis proposer un message de commit au
  format conventionnel (`type(scope): résumé`, corps en puces).

---

## Session 1 — Décisions, déplacement dans `tsforecast`, dépendances et imports

**Modèle** : Opus · **Effort** : high · **Plan mode** : oui

**Prompt**

```text
Lis CLAUDE.md, MODELS_ARCHITECTURE.md (§ 2, § 3, § 7, § 9) et les règles communes du § 0 de
MODELS_PROMPTS.md, que tu appliques strictement (en particulier : tu ne commites jamais).

Objectif : faire de models/ un sous-paquet importable tsforecast.models, avec ses dépendances
optionnelles, sans encore refondre son comportement.

1. Plan (plan mode) : présente-moi les questions Q1 à Q12 du § 9 avec ta recommandation et pose-
   les-moi avec AskUserQuestion (au plus 4 par appel, les plus structurantes d'abord : Q1, Q2, Q3,
   Q4). Q5 est déjà tranchée. Inscris mes réponses dans le § 10 et mets le § 9 à jour.
2. Déplace models/ vers tsforecast/models/ avec git mv (historique conservé). Supprime graphs.py
   (git rm) et retire ses quatre classes des exports de tsforecast/models/__init__.py.
3. Remonte import_optional de tsforecast/adapters/_base.py vers un module privé de
   tsforecast/utils/ (par exemple utils/_optional.py). tsforecast.adapters l'importe depuis là, sans
   changement de comportement, et ses tests restent verts.
4. Remplace le logger par instance (_init_logger, inexistant) par logging.getLogger(__name__) au
   niveau du module, sans handler, comme tsforecast.delays. Ne supprime pas encore les paramètres
   verbose / log_filename si Q6 est acceptée : la session 2 refait le constructeur.
5. Rends shap et lime optionnels : aucun import au chargement de tsforecast.models,
   import_optional à l'usage, avec l'extra à installer dans le message. Les méthodes 'native' et
   'permutation' fonctionnent sans aucun extra. Aucun module du paquet n'importe matplotlib.
6. pyproject.toml : extras models-shap, models-lime, models-all (§ 7, ou selon mes
   réponses), commentaire au-dessus de chacun au style du fichier. Ajoute ts-forecast[models-all] au
   groupe notebooks. Régénère uv.lock (uv lock) et installe les extras dans .venv (procédure de la
   mémoire du projet : pas de pip, attribut ReadOnly, uv sync --no-install-project --inexact).
   Vérifie que lime s'importe avec la version de numpy installée.
7. Crée tests/unit/models/ (miroir, __init__ si les autres dossiers en ont) avec un test minimal
   d'import sans extra (shap et lime absents simulés) et d'import avec extras. Configure la
   collecte des doctests de tsforecast.models selon la présence des extras, comme pour les adapters.
8. Vérifie : python -c "import tsforecast.models", suite rapide (pytest -m "not slow") inchangée,
   tests des adapters verts.

N'améliore pas encore base.py ni les calculateurs au-delà de ce qu'exigent les imports.
```

Ce prompt est conservé tel qu'il a été donné. La session a nommé le paquet `tsforecast.explain` et les
extras `explain-shap`, `explain-lime` et `explain-all` (décision Q7, § 10 du document d'architecture).

**Critères de fin** : `import tsforecast.explain` réussit sans extra. Extras déclarés et installés.
§ 9 et § 10 à jour. Suite rapide verte.

**Message de commit suggéré**

```text
feat(explain): move the models module into tsforecast.explain and declare its optional dependencies

- Move models/ to tsforecast/explain/ (history kept)
- Share import_optional from tsforecast.utils; adapters import it from there
- Remove the visualization module; plotting is left to pandas, matplotlib and shap.plots
- Defer shap and lime imports; native and permutation need no extra
- Declare explain-shap, explain-lime and explain-all extras; add them to the notebooks group;
  regenerate uv.lock
- Use a module-level logger without handler
- Record the design decisions in MODELS_ARCHITECTURE.md
```

---

## Session 2 — Méta-estimateur conforme à sklearn

**Modèle** : Opus · **Effort** : xhigh · **Plan mode** : oui

**Prompt**

```text
Lis CLAUDE.md, MODELS_ARCHITECTURE.md (§ 2.2 D3 à D7, § 3, § 6, § 9, § 10) et les règles
communes du § 0 de MODELS_PROMPTS.md, que tu appliques strictement.

Objectif : FeatureImportanceRegressor et FeatureImportanceClassifier passent le contrat sklearn et
s'insèrent sans traitement particulier dans Pipeline, XYPipeline, GridSearchCV et cross_validate.

1. Plan (plan mode) : écris d'abord les tests qui échouent aujourd'hui (parametrize_with_checks sur
   les deux classes, clone, GridSearchCV sur estimator__<param>, cross_validate avec
   TSOutOfSampleSplit et PanelOutOfSampleSplit, numpy en entrée, étape finale d'un Pipeline après
   un transformateur qui rend du numpy, étape finale d'un XYPipeline avec DropNaNTarget,
   FrozenEstimator, classes_ textuelles, predict_proba absent quand l'estimateur interne n'en a
   pas, NotFittedError avant le fit, sample_weight routé). Exécute-les, montre-moi les échecs et
   le design du constructeur et du fit avant de modifier base.py. Signale toute contre-indication
   à la cible du § 3.
2. Constructeur (§ 3.2) : stockage seul, aucun override de get_params / set_params, paramètres
   selon les décisions du § 10.
3. fit (§ 3.3) : validation des méthodes, estimator_ = clone(estimator), n_features_in_,
   feature_names_in_, classes_, background_ (échantillon de n_background lignes tiré avec
   random_state). Aucun découpage de pipeline ni création de calculateur au fit. Le cache privé des
   explainers se vide à chaque fit.
4. Prédiction (§ 3.4) : check_is_fitted(self), available_if pour predict_proba,
   predict_log_proba et decision_function, __sklearn_tags__ délégué, get_metadata_routing.
5. Découpage d'un pipeline (§ 5.1) : par indexation de estimator_ (vérifie qu'un XYPipeline
   tranché reste un XYPipeline et transforme correctement X seul), noms de variables par
   get_feature_names_out. Les méthodes get_global_importance / get_local_importance continuent
   d'appeler les calculateurs existants : leur refonte est la session 3. Adapte seulement ce que
   le nouveau fit impose.
6. Compatibilité (§ 6.2) : test d'intégration avec un adapter (SktimeAdapter ou DartsAdapter
   en mode 'row', selon ce qui est installé) qui montre que permutation fonctionne. Les cas SHAP
   et LIME sur adapter seront traités en session 3 : marque-les xfail(strict=True) avec la
   raison.
7. Supprime le code mort de base.py qui ne sert plus (mapping « forward » si Q3 est acceptée).
   La remontée exacte vers les colonnes d'origine est la session 3 : ne la réécris pas ici.

Écris les nouveaux commentaires et docstrings selon les conventions de CLAUDE.md. La reprise
complète de la rédaction est la session 4.
```

**Critères de fin** : `parametrize_with_checks` vert sur les deux classes (exceptions justifiées en
commentaire). Tests d'intégration sklearn et `tsforecast` verts. Matrice du § 6.2 confirmée ou
corrigée dans le document d'architecture.

**Message de commit suggéré**

```text
fix(explain): make the feature importance predictors sklearn-compliant estimators

- Store constructor parameters unchanged; drop the get_params / set_params overrides
- Fit a clone of the wrapped estimator; record feature names, classes_ and a background sample
- Delegate prediction methods with available_if, tags and metadata routing
- Slice pipelines by indexing so XYPipeline steps keep their behaviour
- Support pre-fitted models through sklearn's FrozenEstimator
- Add sklearn contract, pipeline, cross-validation and adapter integration tests
```

---

## Session 3 — Calculateurs, explainers et filiation des variables

**Modèle** : Opus · **Effort** : xhigh · **Plan mode** : oui

**Prompt**

```text
Lis CLAUDE.md, MODELS_ARCHITECTURE.md (§ 2.2 D8 à D16, § 4, § 5, § 6, § 10) et les règles
communes du § 0 de MODELS_PROMPTS.md, que tu appliques strictement.

Objectif : des calculateurs d'importance exacts, réutilisant leurs explainers, aux sorties pandas
stables, et une remontée exacte des importances vers les colonnes d'origine.

1. Plan (plan mode) : propose l'interface finale (protocoles avec explainer=, fonctions sur un
   modèle entraîné du § 4.4, méthodes publiques du méta-estimateur, dont celle qui rend une
   shap.Explanation, et formats de sortie du § 4.3 pour le global, le local, la multiclasse et
   LIME). Montre-moi des exemples d'appel et de sortie sur un panel avant d'implémenter.
2. Calculateurs : fonction de prédiction appelable passée à SHAP (predict / predict_proba),
   classe expliquée par sa position dans classes_, graine du fond, explainer injecté ou mis en
   cache par étape, Explanation réutilisée pour le global SHAP (explanation=), indices de
   as_map() pour LIME et erreurs propagées, signe et écart type de la permutation, une seule
   transformation de X par appel, valeurs brutes sans option normalize. Permutation intra-entité
   pour les panels : chaque variable est permutée à l'intérieur de chaque entité, en option du
   calculateur par permutation.
3. Refus explicites : SHAP et LIME sur un modèle dont la prédiction exige un DataFrame indexé
   (adapters), SHAP au niveau brut avec des colonnes non numériques. Message qui dit quoi faire à
   la place. Retire les xfail de la session 2 au profit de tests de ces refus.
4. Filiation (§ 5.2) : module privé de filiation exacte (ColumnTransformer.output_indices_,
   OneHotEncoder.categories_, transformateurs colonne à colonne), remontée SHAP par somme,
   permutation calculée directement au niveau 'original', ValueError pour l'ACP et
   PolynomialFeatures sauf filiation fournie. Remplace compute_feature_importances_at_step et
   ses méthodes auxiliaires.
5. Tests unitaires à valeurs d'or : SHAP exact d'un modèle linéaire (valeurs = coef * (x - moyenne
   du fond)), additivité, multiclasse à étiquettes textuelles, noms qui se recouvrent pour LIME
   (x et x_lag), remontée d'un OneHotEncoder, refus de l'ACP, index (entité, date) conservé,
   résolution des dates sans effet (with_datetime_resolution). Couverture ≥ 90 % des modules
   touchés.
6. Le paquet ne trace rien. Vérifie par un test (backend Agg) que l'Explanation rendue se trace
   avec shap.plots (beeswarm, waterfall avec la bonne valeur de base, bar), y compris sur une
   tranche d'entité d'un panel. N'ajoute aucune fonction de tracé au paquet.
7. Mets à jour la docstring du module base.py : la note sur StackingRegressor reste vraie et
   autoportante, ou part dans la page concept (signale-le pour la session 6).
```

**Critères de fin** : tests verts. Aucun calcul SHAP répété entre global et local quand
l'explication est fournie (vérifié par un test qui compte les appels). § 4 et § 5 du document
alignés sur l'implémentation.

**Message de commit suggéré**

```text
feat(explain): reuse explainers and return pandas importances with exact feature lineage

- Pass a callable prediction function to SHAP; explain the predicted class by its position
- Cache one SHAP explainer per step; derive global SHAP importance from a shared Explanation
- Return stable pandas outputs aligned on the input index; keep permutation sign and std
- Map LIME conditions through feature indices; propagate LIME errors
- Aggregate importances back to original columns through exact lineage only
- Refuse SHAP and LIME on index-dependent models with an actionable message
- Add a within-entity permutation importance for panels
```

---

## Session 4 — Conventions de rédaction, doctests et couverture

**Modèle** : Sonnet · **Effort** : high · **Plan mode** : non

**Prompt**

```text
Lis CLAUDE.md (en entier : commentaires, règles de rédaction, docstrings, conventions pandas,
constantes, tests) et les règles communes du § 0 de MODELS_PROMPTS.md.

Objectif : tout tsforecast/explain et tests/**/explain respectent les conventions du paquet.

1. Commentaires internes en français, formulations nominales, densité de CLAUDE.md (classe,
   fonction, étape, variable intermédiaire, boucle, branche), modèle de référence :
   tsforecast/adapters/hierarchicalforecast/. Aucun commentaire en anglais, aucun historique.
2. Docstrings en anglais au format Google (Args, Returns, Raises, Examples), sans renvoi
   extérieur au fichier. Chaque Examples est un doctest qui passe, données minuscules et
   déterministes, sans +SKIP. Les doctests qui exigent shap ou lime ne sont collectés qu'avec
   l'extra (configuration de la session 1).
3. En-tête de module en anglais (1 à 4 phrases) pour chaque fichier, tests compris.
4. Constantes : réutilise tsforecast/utils/_constants.py au lieu de littéraux.
5. Fichiers de tests de plus de 1 200 lignes découpés en paquets.
6. Vérifie : scripts/check_conventions.py --rule all (règles bloquantes vertes, règle history
   relue), pytest --doctest-modules tsforecast/explain, couverture ≥ 90 % par module de
   tsforecast/explain. Lance check_conventions.py --verify-code-unchanged HEAD si tu n'as touché
   qu'aux docstrings et commentaires d'un fichier.
7. Seul ajout de tests de la session, dans tests/unit/explain/ et tests/integration/explain/
   (miroir des tests existants) : teste SHAP et LIME après des étapes XY, ce que le § 6.2 de
   MODELS_ARCHITECTURE.md annonce sans le vérifier. Utilise un XYPipeline avec DropNaNTarget, puis
   avec RollingAggregator, sur une série et sur un panel. Vérifie l'additivité de SHAP, l'index
   (entité, date) conservé, une tranche qui transforme X seul sans retirer de ligne, et
   le refus des colonnes non numériques au niveau brut. Si un test échoue, ne corrige pas le code
   sans me le signaler : corrige la ligne « XYPipeline » de la matrice du § 6.2, inscris l'écart dans
   le § 10 et liste la cause.
```

**Critères de fin** : `check_conventions` sans violation bloquante. Doctests verts avec et sans
extras. Couverture ≥ 90 % par module. SHAP et LIME après des étapes XY testés, ou matrice du § 6.2
corrigée et décision inscrite au § 10.

**Message de commit suggéré**

```text
docs(explain): align comments, docstrings and doctests with the package conventions

- French nominal comments at every class, step, intermediate variable, loop and branch
- Google-style English docstrings with runnable doctests
- English module headers for every source and test file
- Coverage of at least 90 % for every tsforecast.explain module
- Test SHAP and LIME after XY pipeline steps
```

---

## Session 5 — Notebook `6 - Explainable models.ipynb`

**Modèle** : Sonnet · **Effort** : high · **Plan mode** : non

**Prompt**

```text
Lis CLAUDE.md, MODELS_ARCHITECTURE.md (§ 4, § 5, § 6, § 8.2, § 10), les règles communes du § 0
de MODELS_PROMPTS.md, puis parcours notebooks/5 - Adapters.ipynb, 4 - Mixed frequencies.ipynb,
3 - Crossvals.ipynb, 2 - Delays.ipynb et 0 - Utils.ipynb pour en reprendre la structure, le ton et
la mise en forme (titre, présentation, table des matières à ancres, imports, sections
numérotées).

Objectif : créer notebooks/6 - Explainable models.ipynb qui illustre le régresseur et le
classifieur sur des séries temporelles et des données de panel, selon le plan du § 8.2.

Exigences :
- Concis : chaque section montre une idée, sans répéter ce qu'une section précédente a montré.
  Le plan du § 8.2 est un plafond, pas un minimum.
- Données synthétiques déterministes à moteurs connus. Le texte compare les importances obtenues
  à la vérité et explique les écarts (variables corrélées, bruit).
- Explications claires, style neutre et descriptif, phrases courtes avec un verbe, sans « : » ni
  « ; » superflus.
- Les subtilités du paquet sont montrées : clone de l'estimateur au fit, FrozenEstimator,
  importance_step et remontée exacte, refus de l'ACP, classe expliquée en classification,
  réutilisation de l'Explanation, importances par pli d'une validation croisée temporelle,
  limites des adapters.
- Graphiques utiles seulement (comparaison de méthodes, beeswarm, waterfall, contributions dans
  le temps d'une entité), lisibles et titrés. Le paquet ne fournit aucune fonction de tracé. Les
  graphiques se construisent dans le notebook avec pandas, matplotlib et shap.plots appliqué à
  l'Explanation rendue, en quelques lignes chacun.
- Tous les exemples s'exécutent : exécute le notebook de bout en bout (nbclient, kernel du .venv)
  et enregistre les sorties. Aucune sortie d'avertissement parasite.
- Ajoute une cellule de présentation qui indique uv sync --group notebooks.
```

**Critères de fin** : notebook exécuté sans erreur, sorties enregistrées. Longueur comparable à
`3 - Crossvals.ipynb`. Chaque fonctionnalité publique du module y apparaît au moins une fois.

**Message de commit suggéré**

```text
docs(notebooks): add the explainable models notebook

- Regressor and classifier on synthetic time series and panel data with known drivers
- Global and local importances, preprocessing steps and exact aggregation to original columns
- Temporal cross-validation, pre-fitted models and limits with forecasting adapters
```

---

## Session 6 — Page concept, tutoriel et schémas

**Modèle** : Sonnet · **Effort** : high · **Plan mode** : oui

**Prompt**

```text
Lis CLAUDE.md (section Documentation), MODELS_ARCHITECTURE.md (§ 3 à § 6, § 8.3, § 10), les
règles communes du § 0 de MODELS_PROMPTS.md, puis docs/concepts/adapters.md,
docs/concepts/cross_validation.md, docs/tutorials/adapters.md et
docs/tutorials/sklearn_extensions.md comme modèles.

Objectif : docs/concepts/explainable_models.md, docs/tutorials/explainable_models.md et leurs
schémas draw.io.

1. Plan (plan mode) : propose le plan des deux pages et l'esquisse de chaque schéma (boîtes,
   flèches, textes) avant de les produire.
2. Concept : à quoi servent les deux classes, ce que fait le fit, les méthodes globales et locales
   et ce que chacune mesure, le coût de chacune, les étapes de preprocessing et la remontée exacte,
   la réutilisation de l'explication, les limites (adapters, variables corrélées, colonnes
   textuelles au niveau brut, permutation sur un panel). Reprends ici la note sur les méta-
   estimateurs d'empilement si la session 3 l'a sortie du code.
3. Tutoriel : exemples exécutables dont les sorties en commentaire sont celles de l'exécution,
   paramétrage par tableaux d'arguments groupés par rôle, chacun encadré par
   <!-- doc-args: tsforecast.explain.<Nom> --> et <!-- /doc-args -->, suivis d'un lien vers la page
   API. Aucun bloc de signature.
4. Schémas (§ 8.3) : models_principle, models_pipeline_steps, models_compatibility. Classes,
   rôle et limites lisibles sur le schéma. Format : pages draw.io de 760 px de large, texte de 14
   à 15 px (12 à 13 px au plus petit), XML généré en Python (cf. mémoire du projet). Export :
   "/c/Program Files/draw.io/draw.io.exe" --export --format png --scale 2
   --output docs/assets/images/<nom>.png docs/assets/drawio/<nom>.drawio. Regarde chaque PNG
   exporté et corrige chevauchements et textes coupés.
5. Style : phrases claires et courtes, avec un verbe, sans « : » ni « ; » superflus. Les exemples
   sont exacts : exécute chaque bloc de code et recopie ses sorties.
6. Ajoute les deux pages à la navigation de mkdocs.yml (Concepts et Tutoriels) et vérifie
   uv run mkdocs build --strict (ou l'équivalent depuis .venv).
```

**Critères de fin** : `mkdocs build --strict` sans avertissement. Règle `doc-args` verte. Trois
schémas exportés et relus. Exemples du tutoriel exécutés.

**Message de commit suggéré**

```text
docs(explain): add the explainable models concept page, tutorial and diagrams

- Concept page: wrapper principle, global and local methods, preprocessing steps, limits
- Tutorial with argument tables and runnable examples
- Diagrams: principle, pipeline steps and exact lineage, method compatibility
```

---

## Session 7 — Pages API, navigation, `CLAUDE.md`, `README.md`

**Modèle** : Sonnet · **Effort** : medium · **Plan mode** : non

**Prompt**

```text
Lis CLAUDE.md, MODELS_ARCHITECTURE.md (§ 8.3, § 10) et les règles communes du § 0 de
MODELS_PROMPTS.md, puis docs/api/adapters/ et docs/api/ensemble/ comme modèles.

Objectif : intégrer tsforecast.explain à la référence API et aux documents de pilotage.

1. docs/api/explain/ : une page par classe publique (FeatureImportanceRegressor,
   FeatureImportanceClassifier), une page pour les calculateurs et le registre, une
   pour les fonctions sur un modèle entraîné. Entrées dans la section API Reference de mkdocs.yml.
2. CLAUDE.md : arborescence, section tsforecast/explain/ au format des autres, extras dans la
   section des dépendances si elle les décrit, objectif « Méthodes d'interprétabilité » déplacé dans
   Implémenté (avec ce qui reste à faire), arborescence
   des tests.
3. README.md : fonctionnalité, extras, badge du paquet explain si les autres paquets en ont un
   (component Codecov dans codecov.yml), et ajout de explain à la liste des paquets à 90 % de
   tests/run_tests.py --mode coverage si ce n'est pas déjà fait.
4. .github/workflows/tests.yml : un job explain sur le modèle du job adapters, avec
   uv sync --group dev --extra explain-all. Il lance les tests unitaires et d'intégration d'explain
   (marqueurs "not slow and not network"), les doctests de tsforecast/explain et le test d'import
   sans extra (tests/unit/explain/test_init.py). Le job de couverture du push sur main installe
   aussi explain-all, sans quoi les modules SHAP et LIME paraissent non couverts. Complète le
   commentaire d'en-tête du fichier. Aucun déclenchement nouveau.
5. Vérifie : mkdocs build --strict, scripts/check_conventions.py --rule all, suite rapide. Vérifie
   aussi le YAML du workflow (chargement par yaml.safe_load) et, localement, les commandes du job
   explain depuis .venv.
```

**Critères de fin** : site construit sans avertissement. `CLAUDE.md` décrit le module au même
niveau que les autres paquets. Un job CI installe les extras `explain` et la couverture du paquet
est mesurée avec eux.

**Message de commit suggéré**

```text
docs(explain): add API reference pages and document the explain subpackage

- API pages for the predictors, calculators and helper functions
- CLAUDE.md, README.md and Codecov component for tsforecast.explain
- CI job installing the explain extras; coverage job measured with them
```

---

## Session 8 — Revue finale de la branche

**Modèle** : Opus · **Effort** : high · **Plan mode** : non

**Prompt**

```text
Lis CLAUDE.md, MODELS_ARCHITECTURE.md et les règles communes du § 0 de MODELS_PROMPTS.md.

Objectif : revue complète de la branche qb-models par rapport à main avant la pull request.

1. Lance /code-review high sur la branche, puis vérifie toi-même : contrat sklearn
   (parametrize_with_checks), absence de recalcul SHAP, sorties alignées sur l'index de X, refus
   clairs sur les adapters, extras absents (import sans shap ni lime), aucune fonction de tracé
   ni import de matplotlib dans tsforecast/explain.
2. Lance la suite complète, la couverture (--mode coverage), les doctests avec extras, les
   conventions, mkdocs build --strict et l'exécution du notebook 6.
3. Relis la page concept, le tutoriel et le notebook pour le style demandé (phrases courtes avec un
   verbe, sans « : » ni « ; » superflus) et l'exactitude des sorties.
4. Corrige ce qui est sûr et local, liste le reste avec sa gravité.
5. Propose la suppression de MODELS_ARCHITECTURE.md et MODELS_PROMPTS.md dans un commit séparé
   (comme pour les adapters), après report dans CLAUDE.md de ce qui doit durer.
```

**Critères de fin** : tous les contrôles verts ou écarts listés. Résumé prêt pour la description de
la pull request.

**Message de commit suggéré**

```text
fix(explain): address final review findings

- <corrections de la revue, une par puce>
```
