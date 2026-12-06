"""Unit tests of ``tsforecast.explain._pipeline_steps``: levels of a fitted pipeline and feature lineage.

``_PipelineLevels``: positions of ``'final'``, ``'original'`` and named steps (invalid, reserved and
final-estimator names refused), the model explained at each level, the names of each level, the
transformation of ``X`` once through chained slices (index kept, rows reordered or changed);
``_transformer_parents``: exact lineage of encoders, column transformers, selectors, imputers,
column-wise and block transformers, refusal of mixing or unknown transformers; lineages given by
step; the aggregation of global, local and SHAP values over the children of each column; and the
slices of an ``XYPipeline`` (rolling window, ``DropNaNTarget``, imputation) on a series and a panel.
"""
from typing import Tuple

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.frozen import FrozenEstimator
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    KBinsDiscretizer,
    OneHotEncoder,
    PolynomialFeatures,
    SplineTransformer,
    StandardScaler,
    TargetEncoder,
)

from tests.support.datasets import build_adapter_panel, build_adapter_series
from tests.support.estimators import SpyTransformer
from tsforecast.explain._pipeline_steps import (
    _aggregate_explanation,
    _aggregate_global,
    _aggregate_local,
    _check_unique,
    _membership,
    _PipelineLevels,
    _transformer_parents,
)
from tsforecast.xy import DropNaNTarget, RollingAggregator, XYPipeline

pytestmark = pytest.mark.internal

# Noms des variables du jeu de régression
FEATURES = ['a', 'b', 'c']


# Fonction de construction d'un jeu de régression déterministe
def make_regression(n_rows: int = 40, seed: int = 0) -> Tuple[pd.DataFrame, pd.Series]:
    """``(X, y)``: columns ``a``, ``b``, ``c``, ``y = 3·a + 0.5·b``."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n_rows, 3)), columns=FEATURES)
    return X, pd.Series(3.0 * X['a'] + 0.5 * X['b'], name='y')


# Fonction de construction d'un jeu à colonne catégorielle
def make_mixed(n_rows: int = 30, seed: int = 0) -> Tuple[pd.DataFrame, pd.Series]:
    """``(X, y)``: numeric ``a``, ``b`` and textual ``cat`` (``u``, ``v``, ``w``)."""
    # Générateur du jeu
    rng = np.random.default_rng(seed)
    # Variables numériques a et b, variable textuelle cat
    X = pd.DataFrame({
        'a': rng.normal(size=n_rows),
        'cat': pd.array(np.resize(['u', 'v', 'w'], n_rows), dtype='str'),
        'b': rng.normal(size=n_rows),
    })
    # Cible : effet de a et indicatrice de la catégorie u
    return X, pd.Series(3.0 * X['a'] + 2.0 * (X['cat'] == 'u'), name='y')


# Pipeline d'encodage : échelle sur a et b, one-hot sur cat, puis ridge
def encoded_ridge() -> Pipeline:
    """Unfitted ``Pipeline``: ``ColumnTransformer`` (scaled ``a``, ``b``; one-hot ``cat``) then a ridge."""
    encode = ColumnTransformer([('num', StandardScaler(), ['a', 'b']), ('cat', OneHotEncoder(), ['cat'])])
    return Pipeline([('encode', encode), ('model', Ridge())])


# Transformateur sans filiation connue, pour les refus
class Shuffler(TransformerMixin, BaseEstimator):
    """Transformer reversing the order of the columns, unknown to the lineage rules."""

    # Apprentissage du nombre de colonnes
    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    # Colonnes dans l'ordre inverse
    def transform(self, X):
        return np.asarray(X)[:, ::-1]


# Transformateur rendant un DataFrame dont les lignes sont dans l'ordre inverse
class Reverser(TransformerMixin, BaseEstimator):
    """Transformer returning ``X`` with its rows in reverse order (labels kept)."""

    # Apprentissage du nombre de colonnes
    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    # Lignes dans l'ordre inverse, étiquettes gardées
    def transform(self, X):
        return X.iloc[::-1]

    # Noms de sortie égaux aux noms d'entrée
    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else FEATURES, dtype=object)


# =============================================================================
# Positions des niveaux et modèle expliqué
# =============================================================================
class TestPositions:
    """``position`` resolves ``'final'``, ``'original'`` and step names."""

    # Pipeline entraîné : échelle, sélection de deux colonnes, ridge
    @staticmethod
    def fitted_pipeline() -> Pipeline:
        X, y = make_regression()
        return Pipeline([('scale', StandardScaler()), ('select', SelectKBest(f_regression, k=2)), ('model', Ridge())]).fit(X, y)

    # Niveaux réservés et noms d'étapes résolus en positions
    def test_reserved_levels_and_steps(self):
        levels = _PipelineLevels(self.fitted_pipeline(), FEATURES)
        assert levels.position('original') == -1
        assert levels.position('final') == 1
        assert levels.position('scale') == 0
        assert levels.label(-1) == 'original' and levels.label(1) == 'select'

    # Modèle sans étapes : seuls 'final' et 'original' existent, tous deux sur les colonnes de X
    def test_model_without_steps(self):
        X, y = make_regression()
        levels = _PipelineLevels(Ridge().fit(X, y), FEATURES)
        assert levels.position('final') == levels.position('original') == -1
        with pytest.raises(ValueError, match='has no steps'):
            levels.position('scale')

    # Pipeline d'une seule étape : 'final' vise les colonnes de X
    def test_single_step_pipeline(self):
        X, y = make_regression()
        pipeline = Pipeline([('model', Ridge())]).fit(X, y)
        levels = _PipelineLevels(pipeline, FEATURES)
        assert levels.position('final') == -1
        assert levels.explained(-1) is pipeline['model']

    # Refus d'une étape inconnue et de l'estimateur final nommé
    @pytest.mark.parametrize('level, message', [
        ('nope', "Unknown step 'nope'"),
        ('model', 'final estimator'),
    ])
    def test_invalid_steps(self, level, message):
        with pytest.raises(ValueError, match=message):
            _PipelineLevels(self.fitted_pipeline(), FEATURES).position(level)

    # Refus d'un niveau qui n'est pas une chaîne
    def test_level_must_be_a_string(self):
        with pytest.raises(TypeError, match='must be'):
            _PipelineLevels(self.fitted_pipeline(), FEATURES).position(0)

    # Refus d'une étape nommée comme un niveau réservé, quand ce nom est demandé
    @pytest.mark.parametrize('reserved', ['final', 'original'])
    def test_step_named_like_a_level_is_refused_when_requested(self, reserved):
        X, y = make_regression()
        pipeline = Pipeline([(reserved, StandardScaler()), ('model', Ridge())]).fit(X, y)
        levels = _PipelineLevels(pipeline, FEATURES)
        with pytest.raises(ValueError, match='rename the step'):
            levels.position(reserved)

    # Modèle expliqué à chaque niveau : modèle entier, tranche des étapes suivantes ou estimateur final
    def test_explained_models(self):
        X, _ = make_regression()
        pipeline = self.fitted_pipeline()
        levels = _PipelineLevels(pipeline, FEATURES)
        # Estimateur final seul, tranche des étapes suivantes, modèle entier
        assert levels.explained(1) is pipeline['model']
        assert [name for name, _ in levels.explained(0).steps] == ['select', 'model']
        assert levels.explained(-1) is pipeline
        np.testing.assert_allclose(levels.explained(0).predict(levels.segment(-1, 0).transform(X)), pipeline.predict(X))

    # Pipeline enveloppé dans FrozenEstimator, désenveloppé
    def test_frozen_pipeline_is_unwrapped(self):
        pipeline = self.fitted_pipeline()
        levels = _PipelineLevels(FrozenEstimator(pipeline), FEATURES)
        assert levels.step_names == ['scale', 'select', 'model']
        assert levels.segment(-1, 0).steps[0][1] is pipeline['scale']


# =============================================================================
# Noms des niveaux et transformation de X
# =============================================================================
class TestNamesAndTransform:
    """Names of each level and frames of ``X`` transformed once."""

    # Noms des colonnes donnés par la tranche
    def test_names_given_by_the_slice(self):
        X, y = make_mixed()
        levels = _PipelineLevels(encoded_ridge().fit(X, y), ['a', 'cat', 'b'])
        assert levels.names(0) == ['num__a', 'num__b', 'cat__cat_u', 'cat__cat_v', 'cat__cat_w']
        assert levels.names(-1) == ['a', 'cat', 'b']

    # Noms des colonnes appris par l'étape suivante, à défaut de la tranche
    def test_names_learnt_by_the_next_step(self):
        X, y = make_regression()
        pipeline = Pipeline([('spy', SpyTransformer()), ('model', Ridge())]).fit(X, y)
        assert _PipelineLevels(pipeline, FEATURES).names(0) == FEATURES

    # Noms positionnels, à défaut de toute autre source
    def test_positional_names(self):
        X, y = make_regression()
        pipeline = Pipeline([('spy', SpyTransformer()), ('model', Ridge())]).fit(X.to_numpy(), y)
        assert _PipelineLevels(pipeline, ['x0', 'x1', 'x2']).names(0) == ['x0', 'x1', 'x2']

    # X transformé une seule fois à travers les tranches enchaînées
    def test_X_is_transformed_once_through_chained_slices(self):
        X, y = make_regression()
        pipeline = Pipeline([('first', SpyTransformer()), ('second', SpyTransformer()), ('model', Ridge())]).fit(X, y)
        frames = _PipelineLevels(pipeline, FEATURES).transform(X, [-1, 0, 1])
        # Chaque étape transforme X une seule fois après le fit
        for step in ('first', 'second'):
            assert [call.method for call in pipeline[step].calls_].count('transform') == 2
        assert set(frames) == {-1, 0, 1}
        assert all(frame.index.equals(X.index) for frame in frames.values())

    # Index de panel gardé, sortie creuse densifiée
    def test_panel_index_is_kept_and_sparse_output_densified(self):
        # Panel dont une colonne textuelle est encodée en sortie creuse
        X, y = build_adapter_panel(n_dates=6)
        X = X.assign(region=pd.array(np.where(X.index.get_level_values('entity') == 'A', 'n', 's'), dtype='str'))
        encode = ColumnTransformer([('cat', OneHotEncoder(sparse_output=True), ['region'])], remainder='passthrough')
        pipeline = Pipeline([('encode', encode), ('model', Ridge())]).fit(X, y)
        # Sortie du niveau : DataFrame dense aux noms de l'encodage
        frame = _PipelineLevels(pipeline, list(X.columns)).transform(X, [0])[0]
        assert frame.index.equals(X.index)
        assert frame.columns.tolist() == ['cat__region_n', 'cat__region_s', 'remainder__x1', 'remainder__x2']

    # Entrée en tableau : index par défaut
    def test_array_input_gets_a_range_index(self):
        X, y = make_regression()
        pipeline = make_pipeline(StandardScaler(), Ridge()).fit(X.to_numpy(), y)
        frame = _PipelineLevels(pipeline, ['x0', 'x1', 'x2']).transform(X.to_numpy(), [-1, 0])[0]
        assert frame.index.equals(pd.RangeIndex(len(X)))

    # Lignes réordonnées par une étape, remises dans l'ordre de X
    def test_reordered_rows_are_put_back_in_the_order_of_X(self):
        X, y = make_regression()
        pipeline = Pipeline([('reverse', Reverser()), ('model', Ridge())]).fit(X, y)
        frame = _PipelineLevels(pipeline, FEATURES).transform(X, [0])[0]
        assert frame.index.equals(X.index)
        np.testing.assert_array_equal(frame.to_numpy(), X.to_numpy())

    # Refus d'une tranche qui change les lignes de X
    def test_changed_rows_are_refused(self):
        X, y = make_regression()
        pipeline = Pipeline([('head', FunctionTransformer(lambda data: data.iloc[:5])), ('model', Ridge())])
        pipeline.fit(X.iloc[:5], y.iloc[:5])
        with pytest.raises(ValueError, match='changes the rows of X'):
            _PipelineLevels(pipeline, FEATURES).transform(X, [0])

    # Tranche d'un XYPipeline restée XYPipeline : X seul transformé, aucune ligne retirée
    def test_sliced_xy_pipeline_transforms_X_alone(self):
        X, y = build_adapter_series()
        kept = np.arange(len(y)) % 5 != 1
        pipeline = XYPipeline([('drop', DropNaNTarget()), ('scale', StandardScaler()), ('model', Ridge())])
        pipeline.fit(X, y.where(kept))
        levels = _PipelineLevels(pipeline, list(X.columns))
        # Tranche restée XYPipeline : sans cible, aucune ligne retirée
        assert type(levels.segment(-1, 1)) is XYPipeline
        frame = levels.transform(X, [1])[1]
        assert len(frame) == len(X)
        np.testing.assert_allclose(frame.to_numpy(), StandardScaler().fit(X[kept]).transform(X))


# =============================================================================
# Filiation des transformateurs
# =============================================================================
class TestTransformerParents:
    """Exact lineage read from fitted attributes, checked against ``get_feature_names_out``."""

    # Filiation d'un encodage one-hot, catégorie écartée et catégories rares regroupées
    def test_one_hot_encoder_with_dropped_and_rare_categories(self):
        X = pd.DataFrame({'c': list('uuuvvw'), 'd': list('ppqqqq')})
        encoder = OneHotEncoder(drop='first', min_frequency=2).fit(X)
        parents = _transformer_parents(encoder, 2)
        assert len(parents) == len(encoder.get_feature_names_out())
        assert parents.tolist() == [0, 0, 1]

    # Filiation d'un ColumnTransformer, colonnes écartées et reste transmis
    def test_column_transformer_with_drop_and_passthrough_remainder(self):
        # Quatre colonnes : numérique, indicatrice, colonne écartée et reste transmis
        X = pd.DataFrame({'a': [1.0, 2.0, 3.0], 'b': [0.0, 1.0, 0.0], 'c': list('uvu'), 'd': [5.0, 6.0, 7.0]})
        encode = ColumnTransformer(
            [('num', StandardScaler(), ['a']), ('cat', OneHotEncoder(), ['c']), ('gone', 'drop', ['b'])],
            remainder='passthrough',
        ).fit(X)
        # Noms de sortie, puis filiation vers les colonnes d'entrée
        assert encode.get_feature_names_out().tolist() == ['num__a', 'cat__c_u', 'cat__c_v', 'remainder__d']
        assert _transformer_parents(encode, 4).tolist() == [0, 2, 2, 3]

    # Filiation d'un pipeline imbriqué dans un ColumnTransformer
    def test_nested_pipeline_inside_a_column_transformer(self):
        X = pd.DataFrame({'a': [1.0, np.nan, 3.0], 'c': list('uvu')})
        nested = make_pipeline(SimpleImputer(strategy='most_frequent'), OneHotEncoder())
        encode = ColumnTransformer([('cat', nested, ['c']), ('num', SimpleImputer(), ['a'])]).fit(X)
        assert _transformer_parents(encode, 2).tolist() == [1, 1, 0]

    # Filiation d'une imputation simple, colonnes vides retirées et indicatrices ajoutées
    def test_simple_imputer_drops_empty_columns_and_adds_indicators(self):
        imputer = SimpleImputer(add_indicator=True).fit(np.array([[np.nan, 1.0], [np.nan, np.nan]]))
        assert len(imputer.get_feature_names_out()) == 3
        assert _transformer_parents(imputer, 2).tolist() == [1, 0, 1]
        constant = SimpleImputer(strategy='constant', fill_value=0.0).fit(np.array([[np.nan, 1.0]]))
        assert _transformer_parents(constant, 2).tolist() == [0, 1]

    # Filiation des sélecteurs et des indicatrices de valeurs manquantes
    def test_selectors_and_missing_indicators(self):
        X, y = make_regression()
        selector = SelectKBest(f_regression, k=1).fit(X, y)
        assert _transformer_parents(selector, 3).tolist() == [0]
        indicator = MissingIndicator().fit(np.array([[np.nan, 1.0, np.nan], [1.0, 1.0, 1.0]]))
        assert _transformer_parents(indicator, 3).tolist() == [0, 2]

    # Filiation des transformateurs à un bloc de sorties par entrée
    def test_block_transformers(self):
        # Discrétisation en classes : un bloc par colonne en one-hot, identité en ordinal
        X, y = make_regression(n_rows=60)
        assert _transformer_parents(KBinsDiscretizer(n_bins=3, encode='onehot').fit(X), 3).tolist() == [0] * 3 + [1] * 3 + [2] * 3
        assert _transformer_parents(KBinsDiscretizer(n_bins=3, encode='ordinal').fit(X), 3).tolist() == [0, 1, 2]
        # Splines : un bloc de sorties par colonne
        splines = SplineTransformer(n_knots=3, degree=2).fit(X)
        parents = _transformer_parents(splines, 3)
        assert len(parents) == len(splines.get_feature_names_out()) and parents[0] == 0 and parents[-1] == 2
        # Encodage cible multiclasse : un bloc par colonne
        labels = np.resize(['down', 'flat', 'up'], len(X))
        encoder = TargetEncoder(target_type='multiclass', random_state=0).fit(X[['a']], labels)
        assert _transformer_parents(encoder, 1).tolist() == [0, 0, 0]

    # Filiation d'une fonction un à un, refus d'une fonction qui peut mélanger
    def test_function_transformers(self):
        X, _ = make_regression()
        assert _transformer_parents(FunctionTransformer(np.log1p, feature_names_out='one-to-one').fit(X), 3).tolist() == [0, 1, 2]
        assert _transformer_parents(FunctionTransformer().fit(X), 3).tolist() == [0, 1, 2]
        with pytest.raises(Exception, match='FunctionTransformer'):
            _transformer_parents(FunctionTransformer(np.log1p).fit(X), 3)

    # Filiation d'un RollingAggregator dont les agrégats sont suffixés
    def test_rolling_aggregator_with_suffixed_aggregates(self):
        X, y = build_adapter_series(n_dates=12)
        rolling = RollingAggregator(window='Q', suffix='_q').fit(X, y)
        parents = _transformer_parents(rolling, 2)
        assert len(parents) == len(rolling.get_feature_names_out())
        assert parents.tolist() == [0, 1, 0, 1]

    # Filiation d'étapes gelées et transparentes
    def test_frozen_and_passthrough_steps(self):
        X, _ = make_regression()
        assert _transformer_parents(FrozenEstimator(StandardScaler().fit(X)), 3).tolist() == [0, 1, 2]
        assert _transformer_parents(None, 2).tolist() == [0, 1]


# =============================================================================
# Filiation d'un niveau à un autre et filiation fournie
# =============================================================================
class TestParents:
    """``parents`` composes the steps, refuses mixing steps and reads the given lineages."""

    # Composition des filiations jusqu'aux colonnes de X
    def test_composition_down_to_the_original_columns(self):
        X, y = make_mixed()
        levels = _PipelineLevels(encoded_ridge().fit(X, y), ['a', 'cat', 'b'])
        assert levels.parents(0, -1).tolist() == [0, 2, 1, 1, 1]
        assert levels.parents(0, 0).tolist() == [0, 1, 2, 3, 4]

    # Refus d'un niveau d'arrivée postérieur au niveau de départ
    def test_later_level_is_refused(self):
        X, y = make_mixed()
        levels = _PipelineLevels(encoded_ridge().fit(X, y), ['a', 'cat', 'b'])
        with pytest.raises(ValueError, match='earlier level only'):
            levels.parents(-1, 0)

    # Refus des étapes sans filiation exacte, avec le conseil de fournir une filiation
    @pytest.mark.parametrize('transformer, reason', [
        (PCA(n_components=2), 'mixes its input columns'),
        (PolynomialFeatures(degree=2), 'mixes its input columns'),
        (Shuffler(), 'has no known exact lineage'),
    ])
    def test_steps_without_exact_lineage_are_refused(self, transformer, reason):
        X, y = make_regression()
        pipeline = Pipeline([('mix', transformer), ('model', Ridge())]).fit(X, y)
        with pytest.raises(ValueError, match=f"Step 'mix' .*{reason}.*lineage=") as error:
            _PipelineLevels(pipeline, FEATURES).parents(0, -1)
        assert error.value.__cause__ is None

    # Filiation fournie pour une ACP
    def test_given_lineage_of_a_pca(self):
        X, y = make_regression()
        pipeline = Pipeline([('scale', StandardScaler()), ('pca', PCA(n_components=2)), ('model', Ridge())]).fit(X, y)
        levels = _PipelineLevels(pipeline, FEATURES)
        parents = levels.parents(1, -1, {'pca': {'pca0': 'a', 'pca1': 'c'}})
        assert parents.tolist() == [0, 2]

    # Refus des filiations fournies incomplètes ou inconnues
    @pytest.mark.parametrize('lineage, message', [
        ({'pca': {'pca0': 'a'}}, 'outputs without input'),
        ({'pca': {'pca0': 'a', 'pca1': 'a', 'pca9': 'b'}}, 'unknown outputs'),
        ({'pca': {'pca0': 'a', 'pca1': 'z'}}, 'unknown inputs'),
        ({'nope': {}}, 'unknown steps'),
    ])
    def test_invalid_given_lineages(self, lineage, message):
        X, y = make_regression()
        pipeline = Pipeline([('pca', PCA(n_components=2)), ('model', Ridge())]).fit(X, y)
        with pytest.raises(ValueError, match=message):
            _PipelineLevels(pipeline, FEATURES).parents(0, -1, lineage)


# =============================================================================
# Remontée des importances
# =============================================================================
class TestAggregation:
    """Sums over the children of each parent, as global, local and SHAP values."""

    # Somme globale : parent sans enfant à 0.0
    def test_global_sum_with_a_parent_without_child(self):
        frame = pd.DataFrame({'native': [0.5, 0.2, 0.3]}, index=pd.Index(['a', 'c_u', 'c_v'], name='feature'))
        result = _aggregate_global(frame, _membership(np.array([0, 2, 2]), 3), ['a', 'dropped', 'c'])
        assert result['native'].tolist() == [0.5, 0.0, 0.5]
        assert result.index.dtype == 'str' and result.index.name == 'feature'

    # Somme locale, bloc par bloc de classes
    def test_local_sum_by_class_block(self):
        columns = pd.MultiIndex.from_product([['down', 'up'], ['a', 'c_u', 'c_v']], names=['class', 'feature'])
        frame = pd.DataFrame([[1.0, 2.0, 3.0, -1.0, -2.0, -3.0]], columns=columns)
        result = _aggregate_local(frame, _membership(np.array([0, 1, 1]), 2), ['a', 'c'])
        assert result.columns.tolist() == [('down', 'a'), ('down', 'c'), ('up', 'a'), ('up', 'c')]
        assert result.to_numpy().tolist() == [[1.0, 5.0, -1.0, -5.0]]

    # Somme d'une explication SHAP, valeurs de base inchangées
    def test_explanation_sum_keeps_the_base_values(self):
        # Explication à trois variables et deux classes, la seconde et la troisième variables ayant la même mère
        shap = pytest.importorskip('shap')
        explanation = shap.Explanation(
            values=np.arange(12.0).reshape(2, 3, 2), base_values=np.ones((2, 2)), feature_names=['a', 'c_u', 'c_v'],
            output_names=['down', 'up'],
        )
        # Lignes au niveau des mères, dont une colonne textuelle
        parent_frame = pd.DataFrame({'a': [1.0, 2.0], 'c': ['u', 'v']})
        # Valeurs sommées par mère, valeurs de base inchangées
        result = _aggregate_explanation(explanation, _membership(np.array([0, 1, 1]), 2), ['a', 'c'], parent_frame)
        np.testing.assert_array_equal(result.values[:, 1, :], explanation.values[:, 1, :] + explanation.values[:, 2, :])
        np.testing.assert_array_equal(result.base_values, explanation.base_values)
        # Colonne textuelle : NaN dans les données, valeurs brutes à l'affichage
        assert np.isnan(result.data[:, 1]).all() and result.display_data[1, 1] == 'v'
        assert result.output_names == ['down', 'up']

    # Refus de noms de colonnes en double
    def test_duplicated_names_are_refused(self):
        with pytest.raises(ValueError, match='not unique'):
            _check_unique(['a', 'b', 'a'], 'original')


# =============================================================================
# Tranches d'un XYPipeline : étapes XY avant l'estimateur final
# =============================================================================
# Jeux testés : une série et un panel indexé par (entité, date)
XY_KINDS = ['series', 'panel']


# Fonction de construction d'un XYPipeline entraîné sur une série ou un panel
def fitted_xy_pipeline(kind: str) -> Tuple[XYPipeline, pd.DataFrame, pd.Series]:
    """Fitted ``XYPipeline`` (rolling quarter, ``DropNaNTarget``, imputation, scaling, ridge) and its ``(X, y)``."""
    # Jeu à index de dates (série) ou à index (entité, date) (panel)
    X, y = build_adapter_series() if kind == 'series' else build_adapter_panel()
    # Étapes : trimestre glissant, retrait des lignes sans cible, imputation des bords, échelle, ridge
    pipeline = XYPipeline([
        ('roll', RollingAggregator(window='Q')),
        ('drop', DropNaNTarget()),
        ('fill', SimpleImputer()),
        ('scale', StandardScaler()),
        ('model', Ridge()),
    ])
    # Pipeline entraîné, avec son jeu
    return pipeline.fit(X, y), X, y


# Classe de tests des tranches d'un XYPipeline
class TestXYSlices:
    """A slice of an ``XYPipeline`` transforms ``X`` alone and gives one output row per row of ``X``."""

    # Tranche aux lignes et à l'index de X, fenêtres incomplètes en NaN, sans NaN après l'imputation
    @pytest.mark.parametrize('kind', XY_KINDS)
    def test_slice_keeps_every_row_and_the_index(self, kind):
        pipeline, X, _ = fitted_xy_pipeline(kind)
        levels = _PipelineLevels(pipeline, list(X.columns))
        # Entrée de l'estimateur final : quatrième étape, tranche restée un XYPipeline
        assert levels.position('final') == 3
        assert type(levels.segment(-1, 3)) is XYPipeline
        # Niveaux : sortie du trimestre glissant, du retrait des lignes sans cible, de l'échelle
        frames = levels.transform(X, [0, 1, 3])
        # Parcours des niveaux : lignes et index de X (entité, date pour un panel), colonnes nommées comme X
        for frame in frames.values():
            assert frame.index.equals(X.index)
            assert frame.columns.tolist() == ['x1', 'x2']
        # Sortie du trimestre glissant : celle de l'étape seule, fenêtres incomplètes en NaN et lignes gardées
        rolled = pipeline['roll'].transform(X)
        np.testing.assert_array_equal(frames[0].to_numpy(), rolled.to_numpy())
        n_entities = X.index.droplevel(-1).nunique() if kind == 'panel' else 1
        assert frames[0].isna().any(axis=1).sum() == 2 * n_entities
        # Retrait des lignes sans cible : sans effet sur X seul, aucune ligne retirée
        np.testing.assert_array_equal(frames[1].to_numpy(), frames[0].to_numpy())
        # Entrée de l'estimateur final : sans NaN après l'imputation, égale à la tranche appliquée à X
        assert not frames[3].isna().to_numpy().any()
        np.testing.assert_allclose(frames[3].to_numpy(), pipeline[:-1].transform(X))

    # Filiation identité à travers les étapes XY
    @pytest.mark.parametrize('kind', XY_KINDS)
    def test_columns_are_traced_back_through_the_xy_steps(self, kind):
        pipeline, X, _ = fitted_xy_pipeline(kind)
        levels = _PipelineLevels(pipeline, list(X.columns))
        # Chaque colonne de l'entrée de l'estimateur final vient de la colonne de même position de X
        assert levels.names(3) == ['x1', 'x2']
        assert levels.parents(3, -1).tolist() == [0, 1]
