"""Pure builders of the reference datasets of the tests.

Gathers the builders (code replicas, without reading the notebook, of
notebook 2 (mixed frequencies) and of the
unified ``PANEL-X`` dataset), made public to be
imported directly by tests and notebooks
(``from tests.support.datasets import build_panel_reference``).
``build_staggered_panel`` adds a hand-sized panel whose entities cover
different date ranges, for the cross-validation tests.
``build_adapter_series`` and ``build_adapter_panel`` give the origin-indexed
``(X, y)`` datasets of the adapter contract tests; ``build_hierarchy_nodes``,
``build_hierarchy_levels`` and ``build_hierarchy_decompositions`` (an aggregate
built in two ways) give hierarchical data in long layout (coherent realised
values, two incoherent base forecasts); ``build_temporal_hierarchy`` and
``build_cross_temporal_hierarchy`` give their temporal and cross-temporal
counterparts (one row per node, temporal level and period).
"""
# Modules de base
import zlib
from typing import Optional

import numpy as np
import pandas as pd


def build_mixed_frequency_timeseries(
    start_date: str = '2018-01-01',
    end_date: str = '2024-07-01',
    annual_start_date: Optional[str] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Build the mixed-frequency time series dataset of notebook 2.

    Code replica (without reading the notebook) of ``df_timeseries`` in
    the mixed-frequencies notebook, used as empirical
    reference. Generalized to also
    cover the more realistic dataset of ``create_timeseries_dataset`` in
    a heterogeneous-panel notebook: an
    ``annual_start_date`` earlier than ``start_date`` (default parameters
    of that notebook) makes the global index irregular - a few isolated
    annual anchors before the start of the monthly grid. This parameter
    defaults to ``start_date``, which preserves the historical regular
    dataset.

    Args:
        start_date: Start of the monthly grid (monthly and quarterly
            variables).
        end_date: End of the dataset (monthly grid and annual series).
        annual_start_date: Start of the annual trade balance series.
            ``None`` (default) bounds it to ``start_date``: the series stays
            within the monthly grid and the resulting index is regular. A
            date earlier than ``start_date`` adds annual anchors outside the
            grid and makes the index irregular.
        seed: Seed of the NumPy pseudo-random generator.

    Returns:
        ``DataFrame`` with a ``DatetimeIndex`` named ``date``, anchored at
        month start (``MS``) on the monthly grid, with columns:
        ``production_industrielle`` (monthly, dense from 2019-01, NaN
        before), ``inflation_ipc`` (monthly, dense, last value NaN),
        ``taux_chomage`` (monthly, dense, last value NaN),
        ``pib_trimestriel`` (quarterly, NaN outside quarter ends, last
        available quarter NaN), ``balance_commerciale_annuelle`` (annual,
        anchored at year start (``YS``) from ``annual_start_date``, last
        available year NaN).

    Examples:
        >>> df = build_mixed_frequency_timeseries()
        >>> list(df.columns)
        ['production_industrielle', 'inflation_ipc', 'taux_chomage', 'pib_trimestriel', 'balance_commerciale_annuelle']
        >>> len(df)
        79

        With a trade balance history earlier than the monthly grid
        (notebook 3 parameters), the global index becomes irregular:

        >>> from tsforecast.utils.frequency import is_regular
        >>> df_irregular = build_mixed_frequency_timeseries(annual_start_date='2015-01-01')
        >>> is_regular(df_irregular)
        False
    """
    np.random.seed(seed)
    annual_start_date = annual_start_date or start_date

    dates = pd.date_range(start=start_date, end=end_date, freq='MS')
    n_periods = len(dates)

    df = pd.DataFrame(index=dates)
    df.index.name = 'date'

    # ----- Variable mensuelle dense : production industrielle (~100-115) -----
    trend = np.linspace(100, 115, n_periods)
    seasonal = 3 * np.sin(2 * np.pi * np.arange(n_periods) / 12)
    noise = np.random.normal(0, 1.5, n_periods)
    df['production_industrielle'] = trend + seasonal + noise

    # ----- Variable mensuelle dense : inflation (IPC, ~0.5-5) -----
    inflation_trend = np.linspace(1.2, 2.8, n_periods)
    inflation_noise = np.random.normal(0, 0.3, n_periods)
    df['inflation_ipc'] = np.clip(inflation_trend + inflation_noise, 0.5, 5.0)

    # ----- Variable mensuelle dense : taux de chômage (~4-15) -----
    chomage_trend = np.concatenate([
        np.linspace(8.5, 7.0, n_periods // 3),
        np.linspace(7.0, 9.5, n_periods // 3),
        np.linspace(9.5, 7.5, n_periods - 2 * (n_periods // 3))
    ])
    chomage_noise = np.random.normal(0, 0.2, n_periods)
    df['taux_chomage'] = np.clip(chomage_trend + chomage_noise, 4.0, 15.0)

    # ----- Variable trimestrielle : PIB (~2500-2600), NaN hors fin de trimestre -----
    pib_base = 2500
    pib_growth_quarterly = 0.5
    df['pib_trimestriel'] = np.nan
    quarter_start_months = [1, 4, 7, 10]
    quarter_idx = 0
    for date in dates:
        if date.month in quarter_start_months:
            growth = pib_growth_quarterly + np.random.normal(0, 0.3)
            df.loc[date, 'pib_trimestriel'] = pib_base * (1 + growth / 100) ** quarter_idx
            quarter_idx += 1

    # ----- Variable annuelle : balance commerciale (~-26 à -9), ancrée en YS -----
    # Historique disponible dès `annual_start_date` : quand celui-ci précède
    # `start_date`, l'union avec la grille mensuelle introduit des ancres
    # annuelles isolées avant son début, et l'index global devient irrégulier.
    annual_dates = pd.date_range(start=annual_start_date, end=end_date, freq='YS')
    df = df.reindex(df.index.union(annual_dates))
    df.index.name = 'date'

    df['balance_commerciale_annuelle'] = np.nan
    for date in annual_dates:
        year_factor = date.year - 2018
        base_balance = -25 + year_factor * 3 + np.random.normal(0, 5)
        df.loc[date, 'balance_commerciale_annuelle'] = base_balance

    # ----- Simulation de délais de publication (dernières valeurs retirées) -----
    df.loc[df.index[-1], 'inflation_ipc'] = np.nan
    df.loc[df.index[-1], 'taux_chomage'] = np.nan

    pib_available = df[df['pib_trimestriel'].notna()].index
    if len(pib_available) > 0:
        df.loc[pib_available[-1], 'pib_trimestriel'] = np.nan

    bc_available = df[df['balance_commerciale_annuelle'].notna()].index
    if len(bc_available) > 0:
        df.loc[bc_available[-1], 'balance_commerciale_annuelle'] = np.nan

    # ----- Historique limité : la production industrielle démarre en 2019 -----
    mask_before_2019 = df.index < '2019-01-01'
    df.loc[mask_before_2019, 'production_industrielle'] = np.nan

    return df


# Dictionnaire par défaut de build_mixed_frequency_panel : 3 entités, grille mensuelle commune,
# sans depenses_publiques_pib ni climat_affaires (jeu régulier historique).
_DEFAULT_PANEL_COUNTRIES = {
    'France': {
        'pib_base': 2800,
        'inflation_base': 1.5,
        'chomage_base': 8.0,
        'prod_ind_start': '2018-06-01',
    },
    'Allemagne': {
        'pib_base': 3500,
        'inflation_base': 1.2,
        'chomage_base': 5.5,
        'prod_ind_start': '2019-01-01',
    },
    'Italie': {
        'pib_base': 2200,
        'inflation_base': 1.8,
        'chomage_base': 10.5,
        'prod_ind_start': '2019-06-01',
    },
}


def build_mixed_frequency_panel(
    seed: int = 42,
    countries: Optional[dict] = None,
) -> pd.DataFrame:
    """Build the mixed-frequency panel dataset of notebook 2.

    Code replica of ``df_panel`` in
    the mixed-frequencies notebook. Generalized to also
    cover the more realistic and heterogeneous dataset of
    ``create_panel_dataset`` in a heterogeneous-panel notebook: passing
    ``countries=HETEROGENEOUS_PANEL_COUNTRIES`` (defined below in this
    module) reproduces that dataset's structure - coverage specific to each
    entity, ``depenses_publiques_pib`` with a heterogeneous publication
    frequency, ``climat_affaires`` structurally absent for one entity. The
    default dictionary sets none of these keys: the historical regular
    dataset (3 entities on the same monthly grid, without
    ``depenses_publiques_pib`` nor ``climat_affaires``) is unchanged.

    Args:
        seed: Base seed of the NumPy pseudo-random generator; each entity
            draws after ``np.random.seed(seed + zlib.crc32(country) %
            1000)`` - ``crc32`` (not ``hash``) keeps the seed reproducible
            from one run to the next.
        countries: Dictionary ``{entity_name: parameters}``. ``None``
            (default) uses 3 entities (``France``, ``Allemagne``,
            ``Italie``) on a common monthly grid. Keys recognized per
            entity: ``pib_base``, ``inflation_base``, ``chomage_base``,
            ``prod_ind_start`` (always required); ``start_date`` /
            ``end_date`` (default ``'2018-01-01'`` / ``'2024-07-01'``,
            specific to each entity when given - heterogeneous coverage);
            ``annual_start_date`` (default ``start_date``; an earlier date
            makes the entity's index irregular, as in
            :func:`build_mixed_frequency_timeseries`); ``depenses_base`` /
            ``depenses_frequency`` (``'annuelle'`` or ``'trimestrielle'`` -
            absent: column ``depenses_publiques_pib`` omitted);
            ``climat_affaires_observe`` (``bool`` - absent: column
            ``climat_affaires`` omitted).

    Returns:
        Sorted panel ``DataFrame`` with a ``MultiIndex`` (``country``,
        ``date``). With the default dictionary: 3 entities (``France``,
        ``Allemagne``, ``Italie``), each on the same 79 monthly dates
        (``MS``) from 2018-01-01 to 2024-07-01 (237 rows). Same columns
        and orders of magnitude as :func:`build_mixed_frequency_timeseries`,
        with start dates and base levels specific to each entity.

    Examples:
        >>> df = build_mixed_frequency_panel()
        >>> df.index.names
        FrozenList(['country', 'date'])
        >>> sorted(df.index.get_level_values('country').unique())
        ['Allemagne', 'France', 'Italie']

        Heterogeneous coverage, per-entity publication frequency and
        irregular index (notebook 3 parameters):

        >>> df_heterogeneous = build_mixed_frequency_panel(countries=HETEROGENEOUS_PANEL_COUNTRIES)
        >>> int(df_heterogeneous.loc['Italie', 'climat_affaires'].notna().sum())
        0
    """
    if countries is None:
        countries = _DEFAULT_PANEL_COUNTRIES

    all_data = []
    for country, params in countries.items():
        # Graine déterministe par entité : ``hash`` d'une ``str`` est salé par
        # processus (non reproductible d'une exécution à l'autre), ``crc32`` non.
        np.random.seed(seed + zlib.crc32(country.encode()) % 1000)

        start_date = params.get('start_date', '2018-01-01')
        end_date = params.get('end_date', '2024-07-01')
        dates = pd.date_range(start=start_date, end=end_date, freq='MS')
        n_periods = len(dates)

        df_country = pd.DataFrame(index=dates)
        df_country['country'] = country

        trend = np.linspace(100, 112 + np.random.uniform(-3, 3), n_periods)
        seasonal = 2.5 * np.sin(2 * np.pi * np.arange(n_periods) / 12)
        noise = np.random.normal(0, 1.2, n_periods)
        df_country['production_industrielle'] = trend + seasonal + noise

        prod_start = pd.Timestamp(params['prod_ind_start'])
        df_country.loc[df_country.index < prod_start, 'production_industrielle'] = np.nan

        infl_trend = np.linspace(
            params['inflation_base'],
            params['inflation_base'] + np.random.uniform(0.5, 2.0),
            n_periods
        )
        infl_noise = np.random.normal(0, 0.25, n_periods)
        df_country['inflation_ipc'] = np.clip(infl_trend + infl_noise, 0.3, 6.0)

        chomage_base = params['chomage_base']
        chomage_evolution = np.concatenate([
            np.linspace(chomage_base, chomage_base - 1, n_periods // 3),
            np.linspace(chomage_base - 1, chomage_base + 2, n_periods // 3),
            np.linspace(chomage_base + 2, chomage_base + 0.5, n_periods - 2 * (n_periods // 3))
        ])
        chomage_noise = np.random.normal(0, 0.15, n_periods)
        df_country['taux_chomage'] = np.clip(chomage_evolution + chomage_noise, 2.5, 15.0)

        df_country['pib_trimestriel'] = np.nan
        quarter_end_months = [1, 4, 7, 10]
        quarter_idx = 0
        for date in dates:
            if date.month in quarter_end_months:
                growth = 0.4 + np.random.normal(0, 0.35)
                df_country.loc[date, 'pib_trimestriel'] = (
                    params['pib_base'] * (1 + growth / 100) ** quarter_idx
                )
                quarter_idx += 1

        # ----- depenses_publiques_pib : fréquence de publication propre à l'entité -----
        # Absente du dictionnaire par défaut (colonne omise) ; annuelle ou
        # trimestrielle selon l'entité dans ``HETEROGENEOUS_PANEL_COUNTRIES``.
        if 'depenses_frequency' in params:
            df_country['depenses_publiques_pib'] = np.nan
            publication_months = (
                [1] if params['depenses_frequency'] == 'annuelle' else [1, 4, 7, 10]
            )
            depenses_idx = 0
            for date in dates:
                if date.month in publication_months:
                    value = (
                        params['depenses_base']
                        + 0.1 * depenses_idx
                        + np.random.normal(0, 1.0)
                    )
                    df_country.loc[date, 'depenses_publiques_pib'] = value
                    depenses_idx += 1

        # ----- balance_commerciale_annuelle : ancrée en YS, historique propre à l'entité -----
        # Historique disponible dès `annual_start_date` (défaut : `start_date`,
        # index régulier). Une date antérieure à `start_date` introduit des
        # ancres annuelles isolées avant le début de la grille mensuelle de
        # l'entité, et rend son index irrégulier (cf. build_mixed_frequency_timeseries).
        annual_start_date = params.get('annual_start_date', start_date)
        annual_dates = pd.date_range(start=annual_start_date, end=end_date, freq='YS')
        df_country = df_country.reindex(df_country.index.union(annual_dates))
        df_country['country'] = country

        df_country['balance_commerciale_annuelle'] = np.nan
        for date in annual_dates:
            year_factor = date.year - 2018
            base = -20 + np.random.uniform(-10, 10) + year_factor * 2
            df_country.loc[date, 'balance_commerciale_annuelle'] = base

        # ----- climat_affaires : structurellement absente pour certaines entités -----
        # Absente du dictionnaire par défaut (colonne omise) ; la colonne
        # existe pour toutes les entités de ``HETEROGENEOUS_PANEL_COUNTRIES``
        # mais reste entièrement NaN pour celles dont
        # ``climat_affaires_observe`` vaut ``False`` (support de
        # ``covariate_eligibility``).
        if 'climat_affaires_observe' in params:
            df_country['climat_affaires'] = np.nan
            if params['climat_affaires_observe']:
                climat_noise = np.random.normal(0, 2.0, n_periods)
                df_country.loc[dates, 'climat_affaires'] = 100.0 + climat_noise

        df_country.loc[df_country.index[-1], 'inflation_ipc'] = np.nan
        df_country.loc[df_country.index[-1], 'taux_chomage'] = np.nan

        pib_available = df_country[df_country['pib_trimestriel'].notna()].index
        if len(pib_available) > 0:
            df_country.loc[pib_available[-1], 'pib_trimestriel'] = np.nan

        bc_available = df_country[df_country['balance_commerciale_annuelle'].notna()].index
        if len(bc_available) > 0:
            df_country.loc[bc_available[-1], 'balance_commerciale_annuelle'] = np.nan

        if 'depenses_publiques_pib' in df_country.columns:
            depenses_available = df_country[df_country['depenses_publiques_pib'].notna()].index
            if len(depenses_available) > 0:
                df_country.loc[depenses_available[-1], 'depenses_publiques_pib'] = np.nan

        all_data.append(df_country)

    df_panel = pd.concat(all_data, ignore_index=False)
    df_panel = df_panel.reset_index().rename(columns={'index': 'date'})
    df_panel = df_panel.set_index(['country', 'date'])
    df_panel = df_panel.sort_index()

    return df_panel


# Réplique fidèle du dictionnaire ``countries`` de ``create_panel_dataset``
# (notebook de panel hétérogène) :
# couverture propre à chaque entité, dépenses publiques à fréquence de
# publication hétérogène (annuelle FR/IT, trimestrielle DE), climat_affaires
# jamais observée pour l'Italie, historique de balance commerciale antérieur
# au début de la grille mensuelle (index irrégulier). Le notebook amorce ses
# graines par ``seed + hash(country) % 1000`` — salé par processus, donc non
# reproductible d'une exécution à l'autre ; build_mixed_frequency_panel utilise toujours
# ``zlib.crc32``, seule la structure du notebook est reproduite ici.
HETEROGENEOUS_PANEL_COUNTRIES = {
    'France': {
        'climat_affaires_observe': True,
        'pib_base': 2800,
        'inflation_base': 1.5,
        'chomage_base': 8.0,
        'depenses_base': 55.0,
        'start_date': '2018-01-01',
        'end_date': '2024-07-01',
        'prod_ind_start': '2018-06-01',
        'depenses_frequency': 'annuelle',
        'annual_start_date': '2015-01-01',
    },
    'Allemagne': {
        'climat_affaires_observe': True,
        'pib_base': 3500,
        'inflation_base': 1.2,
        'chomage_base': 5.5,
        'depenses_base': 45.0,
        'start_date': '2018-07-01',
        'end_date': '2024-04-01',
        'prod_ind_start': '2019-01-01',
        'depenses_frequency': 'trimestrielle',
        'annual_start_date': '2016-01-01',
    },
    'Italie': {
        'climat_affaires_observe': False,
        'pib_base': 2200,
        'inflation_base': 1.8,
        'chomage_base': 10.5,
        'depenses_base': 50.0,
        'start_date': '2019-01-01',
        'end_date': '2024-07-01',
        'prod_ind_start': '2019-06-01',
        'depenses_frequency': 'annuelle',
        'annual_start_date': '2016-01-01',
    },
}


def build_panel_two_level(seed: int = 7) -> pd.DataFrame:
    """Build a two-level entity panel (country x sector), 2x2 entities.

    Args:
        seed: Base seed of the NumPy pseudo-random generator; each
            (country, sector) pair draws after
            ``np.random.seed(seed + zlib.crc32(f"{country}|{sector}") % 1000)``.

    Returns:
        Panel ``DataFrame`` with a ``MultiIndex`` (``country``, ``sector``,
        ``date``): 2 countries (``France``, ``Allemagne``) x 2 sectors
        (``Industrie``, ``Services``), each on the same 48 monthly dates
        (``MS``) from 2019-01-01 to 2022-12-01 (192 rows). Columns:
        ``indicateur_mensuel`` (monthly, dense, no NaN),
        ``indicateur_trimestriel`` (quarterly, NaN outside quarter ends,
        variable to impute).

    Examples:
        >>> df = build_panel_two_level()
        >>> df.index.names
        FrozenList(['country', 'sector', 'date'])
        >>> len(df)
        192
    """
    countries = ['France', 'Allemagne']
    sectors = ['Industrie', 'Services']
    dates = pd.date_range(start='2019-01-01', end='2022-12-01', freq='MS')
    n_periods = len(dates)

    all_data = []
    for country in countries:
        for sector in sectors:
            # Graine déterministe par entité (cf. build_mixed_frequency_panel) : ``crc32`` sur
            # la clé ``country|sector``, ``hash`` d'un tuple étant salé par processus.
            np.random.seed(
                seed + zlib.crc32(f"{country}|{sector}".encode()) % 1000
            )

            df = pd.DataFrame(index=dates)
            df['country'] = country
            df['sector'] = sector

            # ----- Variable mensuelle dense (~100-110), aucune valeur manquante -----
            trend = np.linspace(100, 110, n_periods)
            noise = np.random.normal(0, 1.0, n_periods)
            df['indicateur_mensuel'] = trend + noise

            # ----- Variable trimestrielle à imputer, NaN hors fin de trimestre -----
            df['indicateur_trimestriel'] = np.nan
            quarter_start_months = [1, 4, 7, 10]
            quarter_idx = 0
            for date in dates:
                if date.month in quarter_start_months:
                    df.loc[date, 'indicateur_trimestriel'] = (
                        500 + quarter_idx * 5 + np.random.normal(0, 3)
                    )
                    quarter_idx += 1

            all_data.append(df)

    df_panel = pd.concat(all_data, ignore_index=False)
    df_panel = df_panel.reset_index().rename(columns={'index': 'date'})
    df_panel = df_panel.set_index(['country', 'sector', 'date'])
    df_panel = df_panel.sort_index()

    return df_panel


def build_panel_reference(seed: int = 42) -> pd.DataFrame:
    """Build the unified ``PANEL-X`` reference dataset.

    Single source of truth behind the three frozen reference datasets:
    ``TS``, ``PANEL`` and ``PANEL-F`` are strict projections
    of it (fixtures ``reference_timeseries``,
    ``mixed_freq_panel_heterogeneous``, ``mixed_freq_panel_multifrequency``).
    Three entities ``FR`` / ``DE`` / ``IT`` share a month-end index
    (``ME``) from 2021-01-31 to 2023-12-31 (36 dates per entity, 108
    rows). Each column is additive (an annual value is the sum of its
    sub-periods). Columns, in the union order of the three datasets:

    - ``m1`` (monthly, dense, never NaN): ``100 + rank``, identical across
      entities.
    - ``q1`` (quarterly: non-NaN only at quarter-end months 3/6/9/12):
      ``10 * k``, identical across entities.
    - ``a1`` (annual: non-NaN only at the three year-end anchors) - golden
      values 120 / 132 / 150, identical across entities.
    - ``a2`` (annual, same anchors) - golden values 60 / 66 / 72.
    - ``climat_affaires`` (monthly survey): observed for ``FR`` and ``DE``
      (level ~100 with reproducible noise), entirely NaN for ``IT`` (the
      column exists for each entity, only ``IT`` never observes it) -
      support of ``covariate_eligibility``.
    - ``v`` (frequency heterogeneous across entities): annual for ``FR``
      (3 anchors), quarterly for ``DE`` (12 anchors), monthly for ``IT``
      (36 values), chosen so that the three entities carry the same
      annual total (120 / 132 / 150) - support of cross-entity pooling
      and of the pooled training set.

    Args:
        seed: Base seed for the ``climat_affaires`` noise; each entity
            draws after ``np.random.seed(seed + zlib.crc32(entity) %
            1000)``. ``crc32`` (not ``hash``) keeps the seed reproducible
            from one process to the next - no golden value depends on
            ``climat_affaires``, whose values are informative only.

    Returns:
        Sorted panel ``DataFrame`` with a ``MultiIndex`` (``country``,
        ``date``), entities ``FR`` / ``DE`` / ``IT``, columns ``m1``,
        ``q1``, ``a1``, ``a2``, ``climat_affaires``, ``v``.

    Examples:
        >>> df = build_panel_reference()
        >>> list(df.columns)
        ['m1', 'q1', 'a1', 'a2', 'climat_affaires', 'v']
        >>> df.loc['FR', ['a1', 'a2']].dropna().values.tolist()
        [[120.0, 60.0], [132.0, 66.0], [150.0, 72.0]]
        >>> df.loc['DE', 'v'].dropna().tolist()
        [28.0, 30.0, 31.0, 31.0, 31.0, 33.0, 34.0, 34.0, 36.0, 37.0, 38.0, 39.0]
        >>> int(df.loc['IT', 'climat_affaires'].notna().sum())
        0
    """
    entities = ('FR', 'DE', 'IT')
    dates = pd.date_range(start='2021-01-31', end='2023-12-31', freq='ME')
    quarter_end_mask = dates.month.isin([3, 6, 9, 12])
    quarter_end_dates = dates[quarter_end_mask]
    annual_anchors = pd.to_datetime(['2021-12-31', '2022-12-31', '2023-12-31'])

    # ----- Valeurs d'or de v, par entité : même total annuel pour les trois -----
    v_by_entity = {
        'FR': pd.Series([120.0, 132.0, 150.0], index=annual_anchors),
        'DE': pd.Series(
            [28.0, 30.0, 31.0, 31.0, 31.0, 33.0, 34.0, 34.0, 36.0, 37.0, 38.0, 39.0],
            index=quarter_end_dates,
        ),
        'IT': pd.Series([10.0] * 12 + [11.0] * 12 + [12.5] * 12, index=dates),
    }

    all_data = []
    for entity in entities:
        # Graine déterministe par entité (cf. build_mixed_frequency_panel) : seule climat_affaires
        # consomme le générateur, et seulement pour FR et DE.
        np.random.seed(seed + zlib.crc32(entity.encode()) % 1000)

        df_entity = pd.DataFrame(index=dates)
        df_entity.index.name = 'date'
        df_entity['country'] = entity

        # ----- m1 : mensuelle, dense, jamais NaN -----
        df_entity['m1'] = 100.0 + np.arange(len(dates), dtype=float)

        # ----- q1 : trimestrielle, valeur uniquement aux fins de trimestre -----
        df_entity['q1'] = np.nan
        df_entity.loc[quarter_end_mask, 'q1'] = 10.0 * np.arange(1, quarter_end_mask.sum() + 1)

        # ----- a1 / a2 : annuelles, valeurs d'or -----
        df_entity['a1'] = np.nan
        df_entity['a2'] = np.nan
        df_entity.loc[annual_anchors, 'a1'] = [120.0, 132.0, 150.0]
        df_entity.loc[annual_anchors, 'a2'] = [60.0, 66.0, 72.0]

        # ----- climat_affaires : mensuelle pour FR et DE, jamais observée pour IT -----
        # La colonne existe pour les trois entités ; seule l'Italie ne l'observe
        # jamais (cas d'usage de covariate_eligibility).
        df_entity['climat_affaires'] = np.nan
        if entity != 'IT':
            climat_noise = np.random.normal(0, 2.0, len(dates))
            df_entity['climat_affaires'] = 100.0 + climat_noise

        # ----- v : fréquence hétérogène par entité (annuelle / trimestrielle / mensuelle) -----
        df_entity['v'] = np.nan
        entity_v = v_by_entity[entity]
        df_entity.loc[entity_v.index, 'v'] = entity_v.to_numpy()

        all_data.append(df_entity)

    df_panel = pd.concat(all_data, ignore_index=False)
    df_panel = df_panel.reset_index().rename(columns={'index': 'date'})
    df_panel = df_panel.set_index(['country', 'date'])
    df_panel = df_panel.sort_index()

    return df_panel


# Couverture de chaque entité du panel décalé : (premier mois, nombre de mois) sur
# le calendrier des fins de mois de 2024 ; A couvre l'année, B commence plus tard et
# finit plus tôt, C ne couvre que le second semestre
_STAGGERED_SPANS = {'A': (1, 12), 'B': (3, 8), 'C': (7, 6)}


def build_staggered_panel() -> pd.DataFrame:
    """Build a small panel whose entities start and end on different dates.

    Three entities on the month-ends of 2024, sorted by entity then date:

    - ``A``: January to December (12 dates, positions 0-11);
    - ``B``: March to October (8 dates, positions 12-19);
    - ``C``: July to December (6 dates, positions 20-25).

    The union of the dates is the 12 month-ends of 2024, but no date after
    October is held by ``B`` and no date before July by ``C``: folds cut on
    common dates and folds cut on each entity's own dates differ. The single
    column ``v`` equals the row position, so expected folds are written by
    hand as positions.

    Returns:
        ``DataFrame`` of 26 rows with a ``MultiIndex`` (``entity``, ``date``)
        and a float column ``v``.

    Examples:
        >>> panel = build_staggered_panel()
        >>> panel.groupby(level='entity').size().to_dict()
        {'A': 12, 'B': 8, 'C': 6}
        >>> panel.loc['B'].index[[0, -1]].strftime('%Y-%m-%d').tolist()
        ['2024-03-31', '2024-10-31']
        >>> panel['v'].tolist()[:3], panel.loc['C', 'v'].tolist()[0]
        ([0.0, 1.0, 2.0], 20.0)
    """
    # Calendrier commun : les douze fins de mois de 2024
    calendar = pd.date_range('2024-01-31', periods=12, freq='ME')
    # Couples (entité, date) dans l'ordre entité puis date
    rows = [
        (entity, calendar[first_month - 1 + k])
        for entity, (first_month, n_months) in _STAGGERED_SPANS.items()
        for k in range(n_months)
    ]
    index = pd.MultiIndex.from_tuples(rows, names=['entity', 'date'])
    # Valeur égale à la position de la ligne : plis lisibles directement
    return pd.DataFrame({'v': np.arange(len(rows), dtype=float)}, index=index)


# Coefficients de la relation linéaire des jeux des adapters : y = 2·x1 − x2 + bruit
_ADAPTER_COEFFICIENTS = np.array([2.0, -1.0])
_ADAPTER_NOISE = 0.05
# Panel des adapters déséquilibré : premier pas de chaque entité ; fin commune, pour que
# chaque pli de validation croisée teste toutes les entités
_ADAPTER_UNBALANCED_STARTS = {'A': 0, 'B': 6, 'C': 3}


def _adapter_target(X: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    """Linear target of the adapter datasets, on the index of ``X``."""
    values = X.to_numpy() @ _ADAPTER_COEFFICIENTS + _ADAPTER_NOISE * rng.standard_normal(len(X))
    return pd.Series(values, index=X.index, name='target')


def build_adapter_series(n_dates: int = 36, seed: int = 0) -> tuple:
    """Build the time series of the adapter contract tests.

    Rows are indexed by forecast origin on a month-start grid from January
    2020; ``y = 2 * x1 - x2`` plus a small noise, so that a row-wise
    regressor fits it almost exactly.

    Args:
        n_dates: Number of monthly dates.
        seed: Seed of the generator of the covariates and the noise.

    Returns:
        ``(X, y)``: ``DataFrame`` with columns ``x1``, ``x2`` and a
        ``DatetimeIndex`` named ``date``, and ``Series`` ``target`` on the same
        index.

    Examples:
        >>> X, y = build_adapter_series(n_dates=4)
        >>> X.shape, X.index.freqstr, y.name
        ((4, 2), 'MS', 'target')
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range('2020-01-01', periods=n_dates, freq='MS', name='date')
    X = pd.DataFrame(rng.standard_normal((n_dates, 2)), index=dates, columns=['x1', 'x2'])
    return X, _adapter_target(X, rng)


def build_adapter_panel(balanced: bool = True, n_dates: int = 36, seed: int = 0) -> tuple:
    """Build the panel of the adapter contract tests.

    Entities ``A``, ``B`` and ``C`` on a month-start grid from January 2020,
    sorted by entity then date, with the relation of
    :func:`build_adapter_series`. Unbalanced, ``B`` starts six months and
    ``C`` three months later than ``A``; all entities end on the same date.

    Args:
        balanced: Whether every entity covers the ``n_dates`` dates.
        n_dates: Number of monthly dates of the full calendar.
        seed: Seed of the generator of the covariates and the noise.

    Returns:
        ``(X, y)``: ``DataFrame`` with columns ``x1``, ``x2`` and a
        ``MultiIndex`` (``entity``, ``date``), and ``Series`` ``target`` on the
        same index.

    Examples:
        >>> X, y = build_adapter_panel(balanced=False, n_dates=12)
        >>> X.groupby(level='entity').size().to_dict()
        {'A': 12, 'B': 6, 'C': 9}
    """
    rng = np.random.default_rng(seed)
    calendar = pd.date_range('2020-01-01', periods=n_dates, freq='MS')
    starts = {entity: 0 for entity in _ADAPTER_UNBALANCED_STARTS} if balanced else _ADAPTER_UNBALANCED_STARTS
    # Couples (entité, date) dans l'ordre entité puis date
    rows = [(entity, date) for entity, first in starts.items() for date in calendar[first:]]
    index = pd.MultiIndex.from_tuples(rows, names=['entity', 'date'])
    X = pd.DataFrame(rng.standard_normal((len(rows), 2)), index=index, columns=['x1', 'x2'])
    return X, _adapter_target(X, rng)


# Hiérarchie de nœuds des jeux hiérarchiques : a = b + c, c = d + e
HIERARCHY_TREE = {'a': ['b', 'c'], 'c': ['d', 'e']}
# Feuilles sous chaque nœud de l'arbre, écrites à la main (indépendantes de l'adapter)
_TREE_LEAVES = {'a': ('b', 'd', 'e'), 'b': ('b',), 'c': ('d', 'e'), 'd': ('d',), 'e': ('e',)}
# Hiérarchie portée par des niveaux d'index : pays, puis régions ; agrégats étiquetés 'Total'
HIERARCHY_LEVELS = [['country'], ['country', 'region']]
HIERARCHY_AGGREGATE_LABEL = 'Total'
_LEVEL_REGIONS = {'FR': ('north', 'south'), 'DE': ('center', 'east', 'west')}
_LEVEL_LEAVES = {
    **{
        (country, HIERARCHY_AGGREGATE_LABEL): tuple((country, region) for region in regions)
        for country, regions in _LEVEL_REGIONS.items()
    },
    **{(country, region): ((country, region),) for country, regions in _LEVEL_REGIONS.items() for region in regions},
}
# Hiérarchie à deux décompositions : a = b + c = d + e, c = f + g
HIERARCHY_DECOMPOSITIONS = {'a': [['b', 'c'], ['d', 'e']], 'c': ['f', 'g']}
# Valeur de chaque nœud écrite à la main sur les feuilles libres b, d, f et g : e = a − d
_DECOMPOSITION_LEAVES = {
    'a': ('b', 'f', 'g'),
    'b': ('b',),
    'c': ('f', 'g'),
    'd': ('d',),
    'e': {'b': 1.0, 'f': 1.0, 'g': 1.0, 'd': -1.0},
    'f': ('f',),
    'g': ('g',),
}
# Écarts-types des erreurs des deux modèles de base : prévisions incohérentes entre nœuds
_HIERARCHY_MODEL_NOISE = {'m1': 1.0, 'm2': 2.0}


def _leaf_weights(node_leaves: dict) -> tuple:
    """Coefficient of each leaf in the value of each node, and the leaves.

    Args:
        node_leaves: Leaves below each node: a tuple of leaves (each counted
            once) or a mapping leaf -> coefficient.

    Returns:
        ``(weights, leaves)``: dictionary node -> {leaf: coefficient}, and the
        leaves (the nodes equal to themselves) in the order of the nodes.
    """
    weights = {
        node: dict(below) if isinstance(below, dict) else dict.fromkeys(below, 1.0)
        for node, below in node_leaves.items()
    }
    return weights, [node for node, below in weights.items() if below == {node: 1.0}]


def _build_hierarchical(
    node_leaves: dict, node_names: list, kind: str, n_dates: int, seed: int, copy_name: str
) -> tuple:
    """Build a coherent hierarchical dataset and two incoherent base forecasts.

    Args:
        node_leaves: Leaves below each node (the node itself for a leaf), in
            the row order of the nodes; keys are labels or tuples of labels.
            A value is a tuple of leaves (each counted once) or a mapping
            leaf -> coefficient; the leaves are the nodes equal to themselves.
        node_names: Names of the index levels carrying the node key.
        kind: ``'series'`` (a single hierarchy), ``'panel'`` or
            ``'unbalanced_panel'`` (copies ``A``, ``B``, ``C`` on the copy
            level ``copy_name``; unbalanced, ``B`` and ``C`` start later).
        n_dates: Number of month starts of the full calendar.
        seed: Seed of the generator.
        copy_name: Name of the copy level of the panels.

    Returns:
        ``(X, y)``: base forecasts ``m1`` and ``m2`` and realised values
        ``target``, indexed by ``(copy, node..., date)``, sorted by copy, node
        then date.
    """
    if kind not in ('series', 'panel', 'unbalanced_panel'):
        raise ValueError(f'Unknown data kind {kind!r}')
    rng = np.random.default_rng(seed)
    calendar = pd.date_range('2020-01-01', periods=n_dates, freq='MS')
    # Coefficient de chaque feuille dans la valeur de chaque nœud
    weights, leaves = _leaf_weights(node_leaves)
    if kind == 'series':
        copies = {None: 0}
    elif kind == 'panel':
        copies = dict.fromkeys(_ADAPTER_UNBALANCED_STARTS, 0)
    else:
        copies = _ADAPTER_UNBALANCED_STARTS

    labels, dates, values = [], [], []
    for copy, first in copies.items():
        steps = np.arange(first, n_dates)
        # Feuilles : niveau, tendance, saisonnalité annuelle et bruit propres
        leaf_values = {
            leaf: rng.uniform(10, 30)
            + rng.uniform(-0.1, 0.2) * steps
            + rng.uniform(1, 4) * np.sin(2 * np.pi * steps / 12)
            + rng.normal(0, 0.5, len(steps))
            for leaf in leaves
        }
        for node, below in weights.items():
            key = node if isinstance(node, tuple) else (node,)
            labels.extend([([] if copy is None else [copy]) + list(key)] * len(steps))
            dates.append(calendar[first:])
            values.append(np.sum([weight * leaf_values[leaf] for leaf, weight in below.items()], axis=0))

    names = ([] if kind == 'series' else [copy_name]) + list(node_names)
    levels = [pd.Index([row[level] for row in labels], dtype='str') for level in range(len(names))]
    index = pd.MultiIndex.from_arrays(levels + [pd.DatetimeIndex(np.concatenate(dates))], names=names + ['date'])
    y = pd.Series(np.concatenate(values), index=index, name='target')
    X = pd.DataFrame(
        {model: y.to_numpy() + rng.normal(0, noise, len(y)) for model, noise in _HIERARCHY_MODEL_NOISE.items()},
        index=index,
    )
    return X, y


def build_hierarchy_nodes(kind: str = 'series', n_dates: int = 36, seed: int = 0) -> tuple:
    """Build hierarchical data whose nodes are the labels of one index level.

    The hierarchy is :data:`HIERARCHY_TREE` (``a = b + c``, ``c = d + e``);
    ``y`` is coherent on every date and the base forecasts ``m1`` and ``m2``
    add independent noises (standard deviations 1 and 2) to it.

    Args:
        kind: ``'series'`` (index ``(node, date)``), ``'panel'`` or
            ``'unbalanced_panel'`` (index ``(entity, node, date)``, copies
            ``A``, ``B``, ``C``; unbalanced, ``B`` and ``C`` start later).
        n_dates: Number of month starts from January 2020.
        seed: Seed of the generator.

    Returns:
        ``(X, y)``: ``DataFrame`` with columns ``m1``, ``m2`` and ``Series``
        ``target`` on the same index.

    Examples:
        >>> X, y = build_hierarchy_nodes(n_dates=2)
        >>> list(X.index.names), len(X)
        (['node', 'date'], 10)
        >>> bool(abs(y.loc['a'] - y.loc['b'] - y.loc['c']).max() < 1e-9)
        True
    """
    node_leaves = {node: _TREE_LEAVES[node] for node in ['a', 'b', 'c', 'd', 'e']}
    return _build_hierarchical(node_leaves, ['node'], kind, n_dates, seed, 'entity')


def build_hierarchy_levels(kind: str = 'series', n_dates: int = 36, seed: int = 0) -> tuple:
    """Build hierarchical data whose index levels carry the hierarchy.

    The hierarchy is :data:`HIERARCHY_LEVELS`: countries ``FR`` (regions
    ``north``, ``south``) and ``DE`` (``center``, ``east``, ``west``); a
    country row holds ``'Total'`` on the region level. ``y`` and the base
    forecasts follow :func:`build_hierarchy_nodes`.

    Args:
        kind: ``'series'`` (index ``(country, region, date)``), ``'panel'`` or
            ``'unbalanced_panel'`` (index ``(market, country, region, date)``,
            copies ``A``, ``B``, ``C``).
        n_dates: Number of month starts from January 2020.
        seed: Seed of the generator.

    Returns:
        ``(X, y)``: ``DataFrame`` with columns ``m1``, ``m2`` and ``Series``
        ``target`` on the same index.

    Examples:
        >>> X, y = build_hierarchy_levels(kind='panel', n_dates=2)
        >>> list(X.index.names), len(X)
        (['market', 'country', 'region', 'date'], 42)
    """
    return _build_hierarchical(_LEVEL_LEAVES, ['country', 'region'], kind, n_dates, seed, 'market')


def build_hierarchy_decompositions(kind: str = 'series', n_dates: int = 36, seed: int = 0) -> tuple:
    """Build hierarchical data with an aggregate built in two ways.

    The hierarchy is :data:`HIERARCHY_DECOMPOSITIONS` (``a = b + c = d + e``,
    ``c = f + g``): ``b``, ``d``, ``f`` and ``g`` vary freely and ``e`` closes the
    second decomposition. ``y`` satisfies every decomposition on every date and
    the base forecasts follow :func:`build_hierarchy_nodes`.

    Args:
        kind: ``'series'`` (index ``(node, date)``), ``'panel'`` or
            ``'unbalanced_panel'`` (index ``(entity, node, date)``, copies
            ``A``, ``B``, ``C``).
        n_dates: Number of month starts from January 2020.
        seed: Seed of the generator.

    Returns:
        ``(X, y)``: ``DataFrame`` with columns ``m1``, ``m2`` and ``Series``
        ``target`` on the same index.

    Examples:
        >>> X, y = build_hierarchy_decompositions(n_dates=2)
        >>> len(X), bool(abs(y.loc['b'] + y.loc['c'] - y.loc['d'] - y.loc['e']).max() < 1e-9)
        (14, True)
    """
    return _build_hierarchical(_DECOMPOSITION_LEAVES, ['node'], kind, n_dates, seed, 'entity')


# Hiérarchie temporelle des jeux temporels : années, trimestres et mois
TEMPORAL_HIERARCHY = {'year': 12, 'quarter': 3, 'month': 1}
# Première année de chaque copie des panels temporels déséquilibrés (années après 2020)
_TEMPORAL_UNBALANCED_STARTS = {'A': 0, 'B': 1, 'C': 2}
# Débuts des grilles fines selon leur étiquetage : début (MS, QS) ou fin de période (ME, QE, W-...)
_END_LABELLED_PREFIXES = ('ME', 'QE', 'W')


def _build_temporal(
    node_leaves: Optional[dict],
    node_names: list,
    kind: str,
    n_years: int,
    freq: str,
    temporal_hierarchy: dict,
    seed: int,
    copy_name: str,
) -> tuple:
    """Build a coherent temporal (or cross-temporal) dataset and two incoherent base forecasts.

    Args:
        node_leaves: Leaves below each cross-sectional node (see
            ``_build_hierarchical``), or None for a temporal hierarchy alone.
        node_names: Names of the index levels carrying the node key.
        kind: ``'series'``, ``'panel'`` (copies ``A``, ``B``, ``C``) or
            ``'unbalanced_panel'`` (``B`` and ``C`` start one and two years
            later).
        n_years: Number of calendar years from January 2020.
        freq: Fine grid, starting in January 2020 (``'MS'``, ``'ME'``,
            ``'QS'``...).
        temporal_hierarchy: ``{level: number of fine steps}``; the largest
            count is one year of the fine grid.
        seed: Seed of the generator.
        copy_name: Name of the copy level of the panels.

    Returns:
        ``(X, y)``: base forecasts ``m1`` and ``m2`` and realised values
        ``target``, indexed by ``(copy, node..., level, date)``; an aggregate
        is dated by its first fine step on a start-labelled grid, by its last
        one on an end-labelled grid.
    """
    if kind not in ('series', 'panel', 'unbalanced_panel'):
        raise ValueError(f'Unknown data kind {kind!r}')
    rng = np.random.default_rng(seed)
    year = max(temporal_hierarchy.values())
    calendar = pd.date_range('2020-01-01', periods=n_years * year, freq=freq)
    end_labelled = freq.startswith(_END_LABELLED_PREFIXES)
    node_leaves = {(): ((),)} if node_leaves is None else node_leaves
    weights, leaves = _leaf_weights(node_leaves)
    if kind == 'series':
        copies = {None: 0}
    elif kind == 'panel':
        copies = dict.fromkeys(_TEMPORAL_UNBALANCED_STARTS, 0)
    else:
        copies = _TEMPORAL_UNBALANCED_STARTS

    labels, dates, values = [], [], []
    for copy, first_year in copies.items():
        first = first_year * year
        steps = np.arange(first, len(calendar))
        # Feuilles : niveau, tendance, saisonnalité annuelle et bruit propres
        leaf_values = {
            leaf: rng.uniform(10, 30)
            + rng.uniform(-0.1, 0.2) * steps
            + rng.uniform(1, 4) * np.sin(2 * np.pi * steps / year)
            + rng.normal(0, 0.5, len(steps))
            for leaf in leaves
        }
        for node, below in weights.items():
            key = node if isinstance(node, tuple) else (node,)
            fine = np.sum([weight * leaf_values[leaf] for leaf, weight in below.items()], axis=0)
            # Agrégation temporelle par blocs de pas fins consécutifs, datés par leur premier ou dernier pas
            for level, size in temporal_hierarchy.items():
                block_dates = calendar[first:][size - 1::size] if end_labelled else calendar[first:][::size]
                labels.extend([([] if copy is None else [copy]) + list(key) + [level]] * len(block_dates))
                dates.append(block_dates)
                values.append(fine.reshape(-1, size).sum(axis=1))

    names = ([] if kind == 'series' else [copy_name]) + list(node_names) + ['level']
    levels = [pd.Index([row[level] for row in labels], dtype='str') for level in range(len(names))]
    index = pd.MultiIndex.from_arrays(levels + [pd.DatetimeIndex(np.concatenate(dates))], names=names + ['date'])
    y = pd.Series(np.concatenate(values), index=index, name='target')
    X = pd.DataFrame(
        {model: y.to_numpy() + rng.normal(0, noise, len(y)) for model, noise in _HIERARCHY_MODEL_NOISE.items()},
        index=index,
    )
    return X, y


def build_temporal_hierarchy(
    kind: str = 'series',
    n_years: int = 4,
    freq: str = 'MS',
    temporal_hierarchy: Optional[dict] = None,
    seed: int = 0,
) -> tuple:
    """Build data of a temporal hierarchy alone, in long layout.

    The default hierarchy is :data:`TEMPORAL_HIERARCHY` on month starts:
    each year holds twelve monthly rows, four quarterly rows and one yearly
    row; ``y`` sums exactly across the temporal levels and the base forecasts
    ``m1`` and ``m2`` add independent noises (standard deviations 1 and 2).

    Args:
        kind: ``'series'`` (index ``(level, date)``), ``'panel'`` or
            ``'unbalanced_panel'`` (index ``(entity, level, date)``, copies
            ``A``, ``B``, ``C``; unbalanced, ``B`` and ``C`` start later).
        n_years: Number of calendar years from January 2020.
        freq: Fine grid (one year = the largest count of the hierarchy).
        temporal_hierarchy: ``{level: number of fine steps}``; None for
            :data:`TEMPORAL_HIERARCHY`.
        seed: Seed of the generator.

    Returns:
        ``(X, y)``: ``DataFrame`` with columns ``m1``, ``m2`` and ``Series``
        ``target`` on the same index.

    Examples:
        >>> X, y = build_temporal_hierarchy(n_years=1)
        >>> list(X.index.names), X.groupby(level='level').size().to_dict()
        (['level', 'date'], {'month': 12, 'quarter': 4, 'year': 1})
        >>> bool(abs(y.loc['year'].sum() - y.loc['month'].sum()) < 1e-9)
        True
    """
    hierarchy = TEMPORAL_HIERARCHY if temporal_hierarchy is None else temporal_hierarchy
    return _build_temporal(None, [], kind, n_years, freq, hierarchy, seed, 'entity')


def build_cross_temporal_hierarchy(
    kind: str = 'series',
    n_years: int = 3,
    freq: str = 'MS',
    levels: bool = False,
    seed: int = 0,
    decompositions: bool = False,
) -> tuple:
    """Build data of a cross-sectional hierarchy crossed with :data:`TEMPORAL_HIERARCHY`.

    The cross-sectional hierarchy is the node tree :data:`HIERARCHY_TREE`
    (index level ``node``), with ``decompositions=True`` the aggregate built in
    two ways :data:`HIERARCHY_DECOMPOSITIONS`, or, with ``levels=True``, the
    country / region hierarchy :data:`HIERARCHY_LEVELS`; every node holds every
    temporal level. ``y`` is coherent in both dimensions.

    Args:
        kind: ``'series'``, ``'panel'`` or ``'unbalanced_panel'`` (copy
            level ``entity`` before the node levels).
        n_years: Number of calendar years from January 2020.
        freq: Fine grid of twelve steps a year.
        levels: Whether the hierarchy is carried by the index levels
            ``country`` and ``region`` instead of a node tree.
        seed: Seed of the generator.
        decompositions: Whether the node tree is
            :data:`HIERARCHY_DECOMPOSITIONS`.

    Returns:
        ``(X, y)``: ``DataFrame`` with columns ``m1``, ``m2`` and ``Series``
        ``target``, indexed by ``(entity, node..., level, date)``.

    Examples:
        >>> X, y = build_cross_temporal_hierarchy(n_years=1)
        >>> list(X.index.names), len(X)
        (['node', 'level', 'date'], 85)
    """
    if levels:
        return _build_temporal(
            _LEVEL_LEAVES, ['country', 'region'], kind, n_years, freq, TEMPORAL_HIERARCHY, seed, 'entity'
        )
    node_leaves = (
        _DECOMPOSITION_LEAVES if decompositions else {node: _TREE_LEAVES[node] for node in ['a', 'b', 'c', 'd', 'e']}
    )
    return _build_temporal(node_leaves, ['node'], kind, n_years, freq, TEMPORAL_HIERARCHY, seed, 'entity')
