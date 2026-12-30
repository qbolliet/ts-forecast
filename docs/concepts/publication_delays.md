# Délais de publication

## Le problème

Une observation datée du 1ᵉʳ janvier n'est pas forcément *connue* le 1ᵉʳ janvier.
Le PIB d'un trimestre est publié 45 jours après sa fin, et un indice mensuel l'est souvent deux
semaines après. Un modèle entraîné et évalué sur des données « telles qu'elles existent
aujourd'hui » a accès à une information qu'il n'aurait pas eue en temps réel.

`tsforecast.delays` sert à **reconstruire l'état de l'information à une date de
prévision donnée**. Il distingue les valeurs déjà publiées de celles qui ne l'étaient pas
encore.

## Vocabulaire

- Le **délai de publication** est le temps entre la période couverte par une observation et sa mise à
  disposition.
- Le **point de référence** (`reference_point`) indique si le délai se compte depuis le **début**
  (`'start'`) ou la **fin** (`'end'`) de la période.
- La **date de prévision** (`prediction_date`) est la date à laquelle on se place pour décider ce qui est
  connu.

![Impact du délai de publication](../assets/images/release_delay_impact.png)

## Trois briques

### 1. Inférer les délais — `compare_and_detect_delays()`

La fonction part de deux extractions datées d'un même jeu de données et déduit le délai observé par
variable et par observation. Avec une seule extraction, elle retient la dernière observation de chaque
variable. Il y a deux modes, `new_only` (nouvelles valeurs) et `all_changes` (révisions comprises). Le
délai se compte toujours depuis le même point de la période (`reference_point`), quel que soit le mode. Le
délai entre la première publication et une révision s'obtient donc par différence entre les deux
résultats.

### 2. Calculer le délai applicable — `calculate_applicable_delay()`

`calculate_applicable_delay()` convertit un délai d'une fréquence ou d'un point de référence à un autre.
Par exemple, « 45 jours depuis la fin du trimestre » devient « 76 jours depuis le début de son dernier
mois ». La conversion suit une règle unique. Une période est publiée avec sa dernière sous-période, et
chaque sous-période a le même retard après sa fin. Le délai depuis la fin est donc le même à toute
fréquence. Le délai depuis le début lui ajoute la durée de la période cible. Le transformeur relit la
fréquence du tableau (`delay_frequency`) avec la même règle.

![Conversion du point de référence](../assets/images/reference_point_conversion.png)

### 3. Appliquer / inverser — `PublicationDelayTransformer`

Le transformeur sklearn (réversible) `PublicationDelayTransformer` ré-exprime le jeu de données comme il était connu à cette date à partir des délais et de la `prediction_date`. Il existe deux stratégies :

| Stratégie | Effet | Quand |
|-----------|-------|-------|
| `mask` | met à `NaN`, dans chaque période cible (`target_frequency`), les valeurs non encore publiées ou pas encore observées au même point de la période que `prediction_date` ; laisse les dates en place | conserver l'acquis, gérer les valeurs manquantes en aval |
| `shift` | décale chaque série de son délai (la valeur de *t* apparaît à *t + délai*) | aligner toutes les séries sur ce qui est réellement disponible à chaque ligne |

![Comparaison des deux stratégies](../assets/images/approach_comparison.png)

Les stratégies sont configurables par variable (`strategy={'gdp': 'shift',
'cpi': 'mask'}`). Une variable retardée absente du dictionnaire est laissée
telle quelle, avec un avertissement.

- **Délais**. Ils sont donnés par un dictionnaire `{colonne: délai}` ou par un tableau avec une ligne par
  variable (colonne `delay`, et en option `unit`, `reference_point`, `frequency`). La variable est
  dans une colonne `column` ou dans l'index. La sortie de `calculate_applicable_delay` s'utilise donc
  telle quelle. La colonne `frequency` est la fréquence à laquelle les délais sont exprimés
  (`delay_frequency`) et, par défaut, la fréquence cible du masque. Un délai `NaN` est un délai inconnu.
- **Résolution des paramètres**. Chaque paramètre se cherche par variable, d'abord dans l'argument
  explicite (valeur unique ou dictionnaire par variable), puis dans le tableau, puis dans
  `default_values` (clés `delay`, `unit`, `reference_point`, et `target_frequency` pour le masque). Une
  colonne retardée sans unité ou point de référence lève une `ValueError`.
- **Colonnes sans délai**. Elles sont laissées telles quelles. `handle_missing_delays` choisit de les
  signaler (`'warn'`, défaut), de les refuser (`'error'`) ou de se taire (`'ignore'`).
- **Index**. Le décalage déplace les dates sans perdre de valeur. L'index de sortie est l'union des dates
  décalées des colonnes. `inverse_transform` inverse le dernier `transform` et supprime les lignes
  qu'il a ajoutées, si bien qu'un aller-retour restitue l'entrée à l'identique.
- **Panel**. Un panel peut être passé directement, mais les **mêmes délais** s'appliquent alors à toutes
  les entités, ce qu'un avertissement rappelle. Pour appliquer des délais différents à chaque entité, le
  transformeur s'enveloppe dans un
  [`PanelwiseTransformer`](sklearn_extensions.md#transformations-par-entite-panelwisetransformer). Il est
  alors préférable d'utiliser `calculate_applicable_delay(..., aggregate_by_panel=True)`, puis
  `create_delay_transformer_factory` (ou `prepare_entity_kwargs_from_delays`) avec ce
  `PanelwiseTransformer`.

### Briques bas niveau

Les deux briques travaillent sur la **grille de la fréquence d'index détectée au
`fit`**. `transform` et `inverse_transform` exigent un `fit` préalable, mais
acceptent ensuite une seule observation.

- **`ShiftTransformer(n_periods, frequency)`** déplace chaque date de `n_periods` périodes de
  `frequency`, converties en périodes d'index. Un trimestre vaut exactement 3 mois. Un mois vaut 30 jours
  sur un index journalier et 21 jours ouvrés sur un index `B`. Un `n_periods` **positif avance les valeurs
  vers des dates antérieures**, un négatif vers des dates postérieures. `PublicationDelayTransformer`
  passe un nombre négatif pour que la valeur de *t* apparaisse à *t + délai*. Le décalage est une
  arithmétique calendaire date par date. Il reste donc exact sur un index lacunaire ou irrégulier, et
  `inverse_transform` restitue l'entrée à l'identique.
- **`MaskTransformer(n_obs, mask_frequency, how, last_position)`** met à `NaN` les observations situées
  sur les `n_obs` dernières (`how='last'`) ou premières (`how='first'`) **positions calendaires** de
  chaque période de `mask_frequency`, comptées sur la grille régulière de l'index.
    - `last_position` coupe chaque période à une position comptée depuis son début. Les positions
      suivantes sont masquées, et `how='last'` compte ses `n_obs` positions à rebours depuis elle.
      `PublicationDelayTransformer` s'en sert pour une prédiction en cours de période. Chaque période de
      l'historique est vue au même point de son cours que la date de prédiction dans la sienne. Au
      15 février, chaque trimestre est ainsi vu à son deuxième mois. Une valeur non encore publiée n'est
      jamais montrée.
    - Une position absente des données (bord de série, lacune, index irrégulier) ne masque rien. Aucune
      observation n'est masquée parce qu'une voisine manque.
    - Les cellules masquées par chaque `transform` depuis le `fit` sont conservées. `inverse_transform`
      remet la valeur d'origine de celles qui sont présentes dans son entrée, même si une prédiction y a
      été écrite, et rend aux colonnes entières leur type.

Les deux briques refusent un `MultiIndex`. Sur un panel, elles s'appliquent
entité par entité via `PanelwiseTransformer`.

## Observabilité : rapports de détection et d'ajustement

Pour une utilisation en production, deux rapports rassemblent ce qu'on
voudrait logger (dans des logs ou dans MLflow) :

- `compare_and_detect_delays(..., return_report=True)` renvoie `(délais, rapport)`
  avec un `DelayDetectionReport`. Celui-ci donne les colonnes comparées ou ignorées, les observations
  nouvelles, révisées et **disparues**, les fréquences détectées (et non détectées) et les
  statistiques des délais. Une observation disparue était non nulle avant et vaut `NaN` maintenant. La
  fonction ne la reporte jamais.
- `PublicationDelayTransformer.fit_report_` (`DelayFitReport`) donne le paramétrage
  de chaque colonne et l'**origine** de chaque paramètre (explicite, inféré,
  par défaut), les colonnes non affectées ou ignorées, les valeurs par défaut imputées et les
  replis du masquage vers le décalage.

Chaque rapport se rend en une ligne (`summary()`), en dictionnaire compatible avec JSON
(`to_dict()`) et en `DataFrame` (`to_frame()`). Les métriques plates sont produites
par `detection_metrics()` et `delay_metrics()`. Les deux composants écrivent aussi
`report.summary()` au niveau `INFO` du logger standard
(`tsforecast.delays.data_manager`, `tsforecast.delays.transformers`). Le paquet ne configure
aucun handler. Le [guide de tracking](../guides/mlflow_tracking.md) détaille ces métriques.

## Pour aller plus loin

- Tutoriel : [Délais de publication](../tutorials/publication_delays.md)
- API : [PublicationDelayTransformer](../api/delays/PublicationDelayTransformer.md),
  [compare_and_detect_delays](../api/delays/compare_and_detect_delays.md),
  [calculate_applicable_delay](../api/delays/calculate_applicable_delay.md),
  [rapports](../api/delays/report.md)
- Métriques de tracking : [`delay_metrics`, `detection_metrics`](../guides/mlflow_tracking.md)
