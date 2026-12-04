"""Unit tests of ``tsforecast.explain.base``: the feature importance predictors as sklearn estimators.

The checks of ``sklearn.utils.estimator_checks`` on regressors and classifiers (alone and in
pipelines) and the unit rules of the adapter contract on a wrapped ridge; then targeted scenarios:
constructor storing its parameters unchanged, ``fit`` (validation of the methods and parameters,
clone of the wrapped estimator, numpy and pandas inputs, background sample, explainer cache),
pre-fitted models through ``FrozenEstimator``, classifier labels and conditional methods,
``NotFittedError``, ``sample_weight`` with and without metadata routing, delegated tags, pipeline
slicing and feature names at a step, and the importance methods reading the fitted estimator.
"""
from typing import Tuple

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn import config_context
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import NotFittedError, UnsetMetadataPassedError
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import get_tags
from sklearn.utils.estimator_checks import parametrize_with_checks

from tests.support.adapter_cases import explain_ridge_case
from tests.support.adapter_contract import AdapterContractTests
from tests.support.datasets import build_adapter_panel, build_adapter_series
from tsforecast.explain import FeatureImportanceClassifier, FeatureImportanceRegressor
from tsforecast.explain.importance import PermutationImportanceCalculator
from tsforecast.xy import DropNaNTarget, XYPipeline

# Noms des variables des jeux de test
FEATURES = ['a', 'b', 'c']


# Fonction de construction d'un jeu de régression déterministe dominé par la variable 'a'
def make_regression(n_rows: int = 60, seed: int = 0) -> Tuple[pd.DataFrame, pd.Series]:
    """``(X, y)``: columns ``a``, ``b``, ``c``, ``y = 3·a + 0.5·b`` plus a small noise."""
    # Générateur à graine fixe : jeu identique d'une exécution à l'autre
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n_rows, 3)), columns=FEATURES)
    noise = 0.1 * rng.normal(size=n_rows)
    return X, pd.Series(3.0 * X['a'] + 0.5 * X['b'] + noise, name='y')


# Fonction de construction d'un jeu de classification à étiquettes textuelles
def make_classification(n_rows: int = 60, seed: int = 0) -> Tuple[pd.DataFrame, pd.Series]:
    """``(X, labels)``: features of :func:`make_regression`, ``'up'`` when ``a + 0.3·b > 0``, else ``'down'``."""
    X, _ = make_regression(n_rows, seed)
    labels = pd.Series(np.where(X['a'] + 0.3 * X['b'] > 0, 'up', 'down'), name='direction', dtype='str')
    return X, labels


# Fonction de construction d'un jeu à colonne catégorielle
def make_mixed(n_rows: int = 90, seed: int = 0) -> Tuple[pd.DataFrame, pd.Series]:
    """``(X, y)``: numeric ``a``, ``b`` and categorical ``cat`` (``u``, ``v``, ``w``), ``y = 3·a + 2·[cat = u]``."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        'a': rng.normal(size=n_rows),
        'b': rng.normal(size=n_rows),
        'cat': pd.array(np.resize(['u', 'v', 'w'], n_rows), dtype='str'),
    })
    return X, pd.Series(3.0 * X['a'] + 2.0 * (X['cat'] == 'u'), name='y')


# Calculateur par permutation des tests : un seul processus, graine fixe
def permutation(n_repeats: int = 5) -> PermutationImportanceCalculator:
    """Permutation importance calculator run in the current process."""
    return PermutationImportanceCalculator(n_repeats=n_repeats, random_state=0, n_jobs=1)


# Pipeline à trois étapes : imputation, standardisation puis ridge
def three_step_pipeline() -> Pipeline:
    """Unfitted ``Pipeline`` of a ``SimpleImputer``, a ``StandardScaler`` and a ``Ridge``."""
    return Pipeline([('impute', SimpleImputer()), ('scale', StandardScaler()), ('model', Ridge())])


# Pipeline d'encodage d'une colonne catégorielle suivi d'une forêt aléatoire
def encoded_forest() -> Pipeline:
    """Unfitted ``Pipeline``: ``ColumnTransformer`` (scaled ``a``, ``b``; one-hot ``cat``) then a forest."""
    encode = ColumnTransformer([('num', StandardScaler(), ['a', 'b']), ('cat', OneHotEncoder(), ['cat'])])
    return Pipeline([('encode', encode), ('model', RandomForestRegressor(n_estimators=20, random_state=0))])


# =============================================================================
# Contrôles de sklearn et contrat des adapters
# =============================================================================

# Estimateurs soumis aux contrôles de sklearn : régresseurs et classifieurs, seuls et en pipeline
CHECKED_ESTIMATORS = [
    FeatureImportanceRegressor(LinearRegression()),
    FeatureImportanceRegressor(make_pipeline(StandardScaler(), Ridge())),
    FeatureImportanceClassifier(LogisticRegression()),
    FeatureImportanceClassifier(make_pipeline(StandardScaler(), LogisticRegression())),
]


@parametrize_with_checks(CHECKED_ESTIMATORS)
def test_sklearn_estimator_checks(estimator, check):
    """Every check of ``sklearn.utils.estimator_checks`` passes, none expected to fail."""
    check(estimator)


class TestExplainedRidgeContract(AdapterContractTests):
    """Unit rules of the adapter contract, the predictor wrapping a ridge regression."""

    case = explain_ridge_case()


# =============================================================================
# Constructeur
# =============================================================================
class TestConstructor:
    """The constructor stores its parameters, without conversion nor validation."""

    def test_parameters_are_stored_unchanged(self):
        ridge = Ridge()
        local_methods = [permutation()]
        explained = FeatureImportanceRegressor(
            ridge,
            global_importance_methods='permutation',
            local_importance_methods=local_methods,
            importance_step='scale',
            n_background=5,
            random_state=3,
        )
        params = explained.get_params(deep=False)
        assert set(params) == {
            'estimator',
            'global_importance_methods',
            'local_importance_methods',
            'importance_step',
            'n_background',
            'random_state',
        }
        # Identité des objets reçus : une chaîne reste une chaîne, une liste la même liste
        assert params['estimator'] is ridge
        assert params['global_importance_methods'] == 'permutation'
        assert params['local_importance_methods'] is local_methods
        assert (params['importance_step'], params['n_background'], params['random_state']) == ('scale', 5, 3)

    def test_invalid_values_are_accepted_until_fit(self):
        explained = FeatureImportanceRegressor(Ridge(), global_importance_methods='unknown', n_background=0)
        assert explained.get_params()['global_importance_methods'] == 'unknown'

    def test_nested_parameters_before_fit(self):
        explained = FeatureImportanceRegressor(Ridge(alpha=2.0))
        assert explained.get_params()['estimator__alpha'] == 2.0
        explained.set_params(estimator__alpha=5.0)
        assert explained.estimator.alpha == 5.0

    @pytest.mark.parametrize('removed', ['verbose', 'log_filename'])
    def test_removed_parameters_are_rejected(self, removed):
        with pytest.raises(TypeError):
            FeatureImportanceRegressor(Ridge(), **{removed: True})

    def test_parameters_after_the_estimator_are_keyword_only(self):
        with pytest.raises(TypeError):
            FeatureImportanceRegressor(Ridge(), 'permutation')


# =============================================================================
# Entraînement
# =============================================================================
class TestFit:
    """``fit`` validates the methods, fits a clone and records the feature attributes."""

    def test_wrapped_estimator_is_cloned(self):
        X, y = make_regression()
        ridge = Ridge()
        explained = FeatureImportanceRegressor(ridge).fit(X, y)
        # Objet passé en paramètre jamais entraîné, copie entraînée à sa place
        assert not hasattr(ridge, 'coef_')
        assert explained.estimator_ is not ridge
        np.testing.assert_allclose(explained.predict(X), Ridge().fit(X, y).predict(X))

    def test_dataframe_input_records_the_column_names(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge()).fit(X, y)
        assert explained.n_features_in_ == 3
        assert explained.feature_names_in_.dtype == object
        assert explained.feature_names_in_.tolist() == FEATURES

    def test_numpy_input(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge()).fit(X.to_numpy(), y.to_numpy())
        assert explained.n_features_in_ == 3
        assert not hasattr(explained, 'feature_names_in_')
        assert explained.predict(X.to_numpy()).shape == (len(X),)

    def test_integer_column_names_are_not_feature_names(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge()).fit(X.set_axis([0, 1, 2], axis=1), y)
        assert explained.n_features_in_ == 3
        assert not hasattr(explained, 'feature_names_in_')

    def test_mixed_column_names_are_refused(self):
        X, y = make_regression()
        with pytest.raises(TypeError, match='Feature names'):
            FeatureImportanceRegressor(Ridge()).fit(X.set_axis(['a', 1, 'c'], axis=1), y)

    @pytest.mark.parametrize(
        'params',
        [
            {'global_importance_methods': ['native', permutation()]},
            {'global_importance_methods': permutation()},
            {'global_importance_methods': None, 'local_importance_methods': 'shap'},
            {'local_importance_methods': ['shap', 'lime']},
        ],
    )
    def test_valid_methods_are_accepted(self, params):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge(), **params)
        before = explained.get_params(deep=False)
        explained.fit(X, y)
        # Paramètres laissés intacts par la validation
        after = explained.get_params(deep=False)
        assert all(after[key] is before[key] for key in before)

    @pytest.mark.parametrize(
        'params, message',
        [
            ({'global_importance_methods': 'unknown'}, "global importance method 'unknown'"),
            ({'global_importance_methods': ['permutation', 'lime']}, "global importance method 'lime'"),
            ({'local_importance_methods': 'native'}, "local importance method 'native'"),
            ({'global_importance_methods': ['permutation', permutation()]}, "'permutation' is requested twice"),
            ({'n_background': 0}, 'n_background'),
            ({'n_background': 2.5}, 'n_background'),
            ({'n_background': True}, 'n_background'),
            ({'random_state': 'seed'}, 'seed'),
        ],
    )
    def test_invalid_parameters_are_refused_at_fit(self, params, message):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge(), **params)
        with pytest.raises(ValueError, match=message):
            explained.fit(X, y)
        # Aucun état ajusté laissé par un fit refusé
        with pytest.raises(NotFittedError):
            explained.predict(X)

    @pytest.mark.parametrize('methods', [3, [object()], ['permutation', 1.5]])
    def test_methods_of_an_invalid_type_are_refused(self, methods):
        X, y = make_regression()
        with pytest.raises(TypeError, match='calculator'):
            FeatureImportanceRegressor(Ridge(), global_importance_methods=methods).fit(X, y)

    def test_explainer_cache_is_emptied_at_each_fit(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge()).fit(X, y)
        assert explained._explainer_cache == {}
        explained._explainer_cache['step'] = object()
        explained.fit(X, y)
        assert explained._explainer_cache == {}


# =============================================================================
# Échantillon de référence
# =============================================================================
class TestBackground:
    """``background_`` holds ``n_background`` rows of ``X``, drawn with ``random_state``."""

    def test_sample_of_a_dataframe(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge(), n_background=10, random_state=0).fit(X, y)
        background = explained.background_
        assert isinstance(background, pd.DataFrame) and len(background) == 10
        # Lignes de X, dans l'ordre de X, avec leurs étiquettes et leurs dtypes
        assert background.index.is_monotonic_increasing
        pd.testing.assert_frame_equal(background, X.loc[background.index])

    def test_seeded_draw(self):
        X, y = make_regression()
        index = [
            FeatureImportanceRegressor(Ridge(), n_background=10, random_state=seed).fit(X, y).background_.index
            for seed in (0, 0, 1)
        ]
        assert index[0].equals(index[1])
        assert not index[0].equals(index[2])

    def test_every_row_when_n_background_exceeds_the_rows(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge(), n_background=100).fit(X, y)
        pd.testing.assert_frame_equal(explained.background_, X)

    def test_panel_index_is_kept(self):
        X, y = build_adapter_panel()
        explained = FeatureImportanceRegressor(Ridge(), n_background=20, random_state=0).fit(X, y)
        positions = X.index.get_indexer(explained.background_.index)
        assert len(positions) == 20 and (positions >= 0).all()
        assert (np.diff(positions) > 0).all()

    def test_numpy_input(self):
        X, y = make_regression()
        values = X.to_numpy()
        explained = FeatureImportanceRegressor(Ridge(), n_background=100).fit(values, y.to_numpy())
        assert isinstance(explained.background_, np.ndarray)
        np.testing.assert_array_equal(explained.background_, values)

    @pytest.mark.parametrize('to_sparse', [sp.csr_matrix, sp.coo_matrix, sp.coo_array])
    def test_sparse_input(self, to_sparse):
        X, y = make_regression()
        sparse = to_sparse(X.to_numpy())
        explained = FeatureImportanceRegressor(LinearRegression(), n_background=100).fit(sparse, y)
        assert sp.issparse(explained.background_) and explained.background_.format == 'csr'
        np.testing.assert_array_equal(explained.background_.toarray(), X.to_numpy())
        sampled = FeatureImportanceRegressor(LinearRegression(), n_background=7, random_state=0).fit(sparse, y)
        assert sampled.background_.shape == (7, 3)

    def test_input_is_not_modified(self):
        X, y = make_regression()
        values = X.to_numpy(copy=True)
        values.flags.writeable = False
        before = X.copy()
        FeatureImportanceRegressor(Ridge(), n_background=10, random_state=0).fit(X, y)
        FeatureImportanceRegressor(Ridge(), n_background=10, random_state=0).fit(values, y)
        pd.testing.assert_frame_equal(X, before)
        np.testing.assert_array_equal(values, before.to_numpy())


# =============================================================================
# Modèle déjà entraîné
# =============================================================================
class TestFrozenEstimator:
    """A pre-fitted model is explained through ``FrozenEstimator``, never refitted."""

    def test_prefitted_model_is_explained_without_refit(self):
        X, y = make_regression()
        fitted = Ridge().fit(X, y)
        coef = fitted.coef_.copy()
        X_other, y_other = make_regression(seed=1)
        explained = FeatureImportanceRegressor(
            FrozenEstimator(fitted), global_importance_methods=permutation(), n_background=10, random_state=0
        ).fit(X_other, y_other)
        # Modèle gelé intact, prédictions identiques, fond tiré des données du fit
        np.testing.assert_array_equal(fitted.coef_, coef)
        assert explained.estimator_.estimator is fitted
        np.testing.assert_allclose(explained.predict(X), fitted.predict(X))
        assert explained.background_.index.isin(X_other.index).all()
        importances = explained.get_global_importance(X, y)
        assert max(importances, key=importances.get) == 'a'

    def test_not_fitted_before_fit(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(FrozenEstimator(Ridge().fit(X, y)))
        with pytest.raises(NotFittedError, match='FeatureImportanceRegressor'):
            explained.predict(X)


# =============================================================================
# Classifieur
# =============================================================================
class TestClassifier:
    """Labels and conditional methods of ``FeatureImportanceClassifier``."""

    def test_textual_classes(self):
        X, labels = make_classification()
        explained = FeatureImportanceClassifier(LogisticRegression()).fit(X, labels)
        assert explained.classes_.tolist() == ['down', 'up']
        assert set(explained.predict(X)) == {'down', 'up'}
        # Probabilités dans l'ordre de classes_, score délégué
        np.testing.assert_allclose(explained.predict_proba(X), explained.estimator_.predict_proba(X))
        assert explained.score(X, labels) == explained.estimator_.score(X, labels)

    @pytest.mark.parametrize(
        'estimator, present, absent',
        [
            (SVC(), {'decision_function'}, {'predict_proba', 'predict_log_proba'}),
            (LogisticRegression(), {'predict_proba', 'predict_log_proba', 'decision_function'}, set()),
            (DecisionTreeClassifier(random_state=0), {'predict_proba', 'predict_log_proba'}, {'decision_function'}),
        ],
    )
    def test_conditional_methods_follow_the_wrapped_estimator(self, estimator, present, absent):
        X, labels = make_classification()
        explained = FeatureImportanceClassifier(estimator)
        fitted = clone(explained).fit(X, labels)
        # Même disponibilité avant et après le fit
        for candidate in (explained, fitted):
            assert all(hasattr(candidate, method) for method in present)
            assert not any(hasattr(candidate, method) for method in absent)

    def test_regressor_has_no_classifier_method(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge()).fit(X, y)
        assert not any(hasattr(explained, method) for method in ('predict_proba', 'decision_function', 'classes_'))


# =============================================================================
# Méthodes appelées avant le fit
# =============================================================================
class TestNotFitted:
    """Every method raises the predictor's own ``NotFittedError`` before ``fit``."""

    @pytest.mark.parametrize(
        'method',
        ['predict', 'predict_proba', 'score', 'get_global_importance', 'get_local_importance'],
    )
    def test_methods_before_fit(self, method):
        X, labels = make_classification()
        # Modèle gelé déjà entraîné : seul le contrôle du méta-estimateur peut refuser l'appel
        explained = FeatureImportanceClassifier(
            FrozenEstimator(LogisticRegression().fit(X, labels)), local_importance_methods='shap'
        )
        calls = {
            'predict': lambda: explained.predict(X),
            'predict_proba': lambda: explained.predict_proba(X),
            'score': lambda: explained.score(X, labels),
            'get_global_importance': lambda: explained.get_global_importance(X, labels),
            'get_local_importance': lambda: explained.get_local_importance(X.iloc[:2]),
        }
        with pytest.raises(NotFittedError, match='FeatureImportanceClassifier'):
            calls[method]()


# =============================================================================
# Poids des lignes et routage des métadonnées
# =============================================================================
class TestSampleWeight:
    """``sample_weight`` reaches the wrapped estimator, routed when routing is enabled."""

    @staticmethod
    def weights(n_rows: int) -> np.ndarray:
        """Increasing weights of the rows."""
        return np.linspace(0.1, 2.0, n_rows)

    def test_fit_and_score_parameters_without_routing(self):
        X, y = make_regression()
        weights = self.weights(len(X))
        explained = FeatureImportanceRegressor(Ridge()).fit(X, y, sample_weight=weights)
        expected = Ridge().fit(X, y, sample_weight=weights)
        np.testing.assert_allclose(explained.estimator_.coef_, expected.coef_)
        assert explained.score(X, y, sample_weight=weights) == pytest.approx(
            expected.score(X, y, sample_weight=weights)
        )

    def test_requested_sample_weight_is_routed(self):
        X, y = make_regression()
        weights = self.weights(len(X))
        expected = Ridge().fit(X, y, sample_weight=weights)
        with config_context(enable_metadata_routing=True):
            ridge = Ridge().set_fit_request(sample_weight=True).set_score_request(sample_weight=True)
            explained = FeatureImportanceRegressor(ridge).fit(X, y, sample_weight=weights)
            score = explained.score(X, y, sample_weight=weights)
        np.testing.assert_allclose(explained.estimator_.coef_, expected.coef_)
        assert score == pytest.approx(expected.score(X, y, sample_weight=weights))

    def test_unrequested_sample_weight_is_refused_with_routing(self):
        X, y = make_regression()
        with config_context(enable_metadata_routing=True):
            with pytest.raises(UnsetMetadataPassedError):
                FeatureImportanceRegressor(Ridge()).fit(X, y, sample_weight=self.weights(len(X)))

    def test_routing_describes_the_wrapped_estimator(self):
        with config_context(enable_metadata_routing=True):
            routing = FeatureImportanceRegressor(Ridge().set_fit_request(sample_weight=True)).get_metadata_routing()
        assert routing.consumes('fit', ['sample_weight']) == {'sample_weight'}
        assert routing.consumes('score', ['sample_weight']) == set()


# =============================================================================
# Étiquettes
# =============================================================================
class TestTags:
    """The tags follow those of the wrapped estimator."""

    def test_input_and_target_tags(self):
        assert get_tags(FeatureImportanceRegressor(HistGradientBoostingRegressor())).input_tags.allow_nan
        linear = get_tags(FeatureImportanceRegressor(LinearRegression()))
        assert not linear.input_tags.allow_nan
        assert linear.target_tags.multi_output
        assert get_tags(FeatureImportanceClassifier(LogisticRegression())).estimator_type == 'classifier'

    def test_classifier_and_regressor_tags(self):
        # Étiquettes propres au type, différentes des valeurs par défaut des mixins
        assert get_tags(FeatureImportanceClassifier(DecisionTreeClassifier())).classifier_tags.multi_label
        assert get_tags(FeatureImportanceClassifier(DummyClassifier())).classifier_tags.poor_score
        assert get_tags(FeatureImportanceRegressor(DummyRegressor())).regressor_tags.poor_score
        assert not get_tags(FeatureImportanceRegressor(Ridge())).regressor_tags.poor_score

    def test_object_without_tags(self):
        tags = get_tags(FeatureImportanceRegressor(object()))
        assert tags.estimator_type == 'regressor'
        assert not tags.input_tags.allow_nan

    def test_missing_values_reach_an_estimator_allowing_them(self):
        X, y = make_regression()
        X_missing = X.copy()
        X_missing.iloc[::7, 1] = np.nan
        explained = FeatureImportanceRegressor(HistGradientBoostingRegressor(max_iter=20, random_state=0))
        assert np.isfinite(explained.fit(X_missing, y).predict(X_missing)).all()


# =============================================================================
# Découpage d'un pipeline et noms des variables à une étape
# =============================================================================
@pytest.mark.internal
class TestSplitAtStep:
    """``_split_at_step`` slices a fitted pipeline by indexing."""

    @staticmethod
    def fitted_pipeline() -> Pipeline:
        """Fitted pipeline: scaler, selection of two columns, ridge."""
        X, y = make_regression()
        pipeline = Pipeline([('scale', StandardScaler()), ('select', SelectKBest(f_regression, k=2)), ('model', Ridge())])
        return pipeline.fit(X, y)

    def test_input_of_the_final_estimator(self):
        from tsforecast.explain.base import _split_at_step

        X, _ = make_regression()
        pipeline = self.fitted_pipeline()
        split = _split_at_step(pipeline, None)
        assert [name for name, _ in split.transformer.steps] == ['scale', 'select']
        assert split.model is pipeline[-1]
        np.testing.assert_allclose(split.model.predict(split.transformer.transform(X)), pipeline.predict(X))

    def test_named_step(self):
        from tsforecast.explain.base import _split_at_step

        X, _ = make_regression()
        pipeline = self.fitted_pipeline()
        split = _split_at_step(pipeline, 'scale')
        assert [name for name, _ in split.transformer.steps] == ['scale']
        assert [name for name, _ in split.model.steps] == ['select', 'model']
        np.testing.assert_allclose(split.model.predict(split.transformer.transform(X)), pipeline.predict(X))

    def test_original_columns(self):
        from tsforecast.explain.base import _split_at_step

        pipeline = self.fitted_pipeline()
        split = _split_at_step(pipeline, 'original')
        assert split.transformer is None and split.model is pipeline

    def test_estimator_without_steps(self):
        from tsforecast.explain.base import _split_at_step

        X, y = make_regression()
        ridge = Ridge().fit(X, y)
        for step in (None, 'original'):
            assert _split_at_step(ridge, step) == (None, ridge)
        with pytest.raises(ValueError, match='has no steps'):
            _split_at_step(ridge, 'scale')

    @pytest.mark.parametrize('step, message', [('nope', "Unknown step 'nope'"), ('model', 'final estimator')])
    def test_invalid_steps(self, step, message):
        from tsforecast.explain.base import _split_at_step

        with pytest.raises(ValueError, match=message):
            _split_at_step(self.fitted_pipeline(), step)

    def test_single_step_pipeline(self):
        from tsforecast.explain.base import _split_at_step

        X, y = make_regression()
        pipeline = Pipeline([('model', Ridge())]).fit(X, y)
        assert _split_at_step(pipeline, None) == (None, pipeline['model'])

    def test_frozen_pipeline_is_unwrapped(self):
        from tsforecast.explain.base import _split_at_step

        pipeline = self.fitted_pipeline()
        split = _split_at_step(FrozenEstimator(pipeline), 'scale')
        assert split.transformer.steps[0][1] is pipeline['scale']

    def test_sliced_xy_pipeline_transforms_X_alone(self):
        from tsforecast.explain.base import _split_at_step

        X, y = build_adapter_series()
        kept = np.arange(len(y)) % 5 != 1
        pipeline = XYPipeline([('drop', DropNaNTarget()), ('scale', StandardScaler()), ('model', Ridge())])
        pipeline.fit(X, y.where(kept))
        split = _split_at_step(pipeline, None)
        # Tranche restée XYPipeline : sans cible, aucune ligne retirée
        assert type(split.transformer) is XYPipeline
        X_t = split.transformer.transform(X)
        assert len(X_t) == len(X)
        np.testing.assert_allclose(np.asarray(X_t), StandardScaler().fit(X[kept]).transform(X))
        np.testing.assert_allclose(split.model.predict(np.asarray(X_t)), pipeline.predict(X))


@pytest.mark.internal
class TestFeatureNamesAt:
    """``_feature_names_at``: names of the slice, of the next step, or positional."""

    def test_names_given_by_the_slice(self):
        from tsforecast.explain.base import _feature_names_at, _split_at_step

        X, y = make_mixed()
        split = _split_at_step(encoded_forest().fit(X, y), None)
        assert _feature_names_at(split, ['a', 'b', 'cat'], 5) == [
            'num__a', 'num__b', 'cat__cat_u', 'cat__cat_v', 'cat__cat_w',
        ]

    def test_names_learnt_by_the_next_step(self):
        from tsforecast.explain.base import _feature_names_at, _split_at_step

        X, y = make_regression()
        pipeline = Pipeline([('identity', FunctionTransformer()), ('model', Ridge())]).fit(X, y)
        assert _feature_names_at(_split_at_step(pipeline, None), FEATURES, 3) == FEATURES

    def test_positional_names(self):
        from tsforecast.explain.base import _feature_names_at, _split_at_step

        X, y = make_regression()
        pipeline = Pipeline([('identity', FunctionTransformer()), ('model', Ridge())]).fit(X.to_numpy(), y)
        assert _feature_names_at(_split_at_step(pipeline, None), ['x0', 'x1', 'x2'], 3) == ['x0', 'x1', 'x2']

    def test_input_names_without_slice(self):
        from tsforecast.explain.base import _feature_names_at, _split_at_step

        X, y = make_regression()
        split = _split_at_step(Ridge().fit(X, y), None)
        assert _feature_names_at(split, FEATURES, 3) == FEATURES


# =============================================================================
# Méthodes d'importance lisant l'estimateur entraîné
# =============================================================================
class TestImportanceMethods:
    """The importance methods slice ``estimator_`` at the requested step."""

    def test_permutation_at_a_named_step(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(three_step_pipeline(), global_importance_methods=permutation())
        importances = explained.fit(X, y).get_global_importance(X, y, preprocessing_step='impute')
        assert list(importances) == FEATURES
        assert max(importances, key=importances.get) == 'a'

    def test_importance_step_on_the_original_columns(self):
        X, y = make_mixed()
        explained = FeatureImportanceRegressor(
            encoded_forest(), global_importance_methods=permutation(), importance_step='original'
        ).fit(X, y)
        # Colonnes brutes, dont la colonne textuelle, permutées à travers tout le pipeline
        importances = explained.get_global_importance(X, y)
        assert list(importances) == ['a', 'b', 'cat']
        assert importances['a'] > importances['cat'] > importances['b']

    def test_native_importances_at_the_input_of_the_final_estimator(self):
        X, y = make_mixed()
        explained = FeatureImportanceRegressor(encoded_forest(), global_importance_methods='native').fit(X, y)
        importances = explained.get_global_importance()
        assert list(importances) == ['num__a', 'num__b', 'cat__cat_u', 'cat__cat_v', 'cat__cat_w']

    def test_methods_are_checked_again_at_explanation(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge(), global_importance_methods=permutation()).fit(X, y)
        # Méthodes changées après le fit : deux calculateurs de même nom
        explained.set_params(global_importance_methods=[permutation(), permutation()])
        with pytest.raises(ValueError, match="'permutation' is requested twice"):
            explained.get_global_importance(X, y)

    def test_several_global_methods(self):
        pytest.importorskip('shap')
        X, y = make_mixed()
        explained = FeatureImportanceRegressor(
            encoded_forest(), global_importance_methods=['native', permutation(), 'shap'], random_state=0
        ).fit(X, y)
        # Une entrée par méthode, dans l'ordre demandé, mêmes variables à l'entrée de la forêt
        importances = explained.get_global_importance(X, y)
        assert list(importances) == ['native', 'permutation', 'shap']
        assert list(importances['permutation']) == list(importances['native'])
        assert list(importances['shap']) == list(importances['native'])

    @pytest.mark.parametrize('with_X', [False, True])
    def test_permutation_without_data(self, with_X):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge(), global_importance_methods=permutation()).fit(X, y)
        with pytest.raises(ValueError, match='Permutation importance requires X and y'):
            explained.get_global_importance(X if with_X else None)

    def test_global_shap_without_data(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge(), global_importance_methods='shap').fit(X, y)
        with pytest.raises(ValueError, match='SHAP requires X'):
            explained.get_global_importance()

    def test_local_importance_without_local_method(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge()).fit(X, y)
        with pytest.raises(ValueError, match='No local importance method'):
            explained.get_local_importance(X.iloc[:2])

    def test_unavailable_native_importance_is_reported_at_explanation(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge(), global_importance_methods='native').fit(X, y)
        with pytest.raises(ValueError, match='feature_importances_'):
            explained.get_global_importance()

    def test_mapping_back_through_a_column_transformer(self):
        X, y = make_mixed()
        explained = FeatureImportanceRegressor(encoded_forest(), global_importance_methods='native').fit(X, y)
        importances = explained.get_global_importance()
        original = explained.compute_feature_importances_at_step(importances)
        # Indicatrices sommées sur leur colonne, colonnes numériques reprises une à une
        assert set(original) == {'a', 'b', 'cat'}
        assert original['a'] == pytest.approx(importances['num__a'])
        assert original['cat'] == pytest.approx(
            importances['cat__cat_u'] + importances['cat__cat_v'] + importances['cat__cat_w']
        )

    def test_mapping_without_preprocessing_or_to_the_same_step(self):
        X, y = make_regression()
        importances = dict.fromkeys(FEATURES, 1.0)
        # Estimateur sans prétraitement, puis pipeline remonté vers sa propre étape
        explained = FeatureImportanceRegressor(Ridge()).fit(X, y)
        assert explained.compute_feature_importances_at_step(importances) is importances
        explained = FeatureImportanceRegressor(three_step_pipeline()).fit(X, y)
        assert explained.compute_feature_importances_at_step(importances, 'scale', 'scale') is importances

    @pytest.mark.parametrize('steps', [{'from_step': 'nope'}, {'to_step': 'nope'}])
    def test_mapping_with_an_unknown_step(self, steps):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(three_step_pipeline()).fit(X, y)
        with pytest.raises(ValueError, match="Step 'nope' not found"):
            explained.compute_feature_importances_at_step(dict.fromkeys(FEATURES, 1.0), **steps)

    def test_mapping_towards_a_later_step_is_refused(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(three_step_pipeline()).fit(X, y)
        with pytest.raises(ValueError, match='earlier step'):
            explained.compute_feature_importances_at_step(
                dict.fromkeys(FEATURES, 1.0), from_step='impute', to_step='scale'
            )

    def test_local_shap_uses_the_background_sample(self):
        pytest.importorskip('shap')
        X, y = make_regression()
        explained = FeatureImportanceRegressor(
            LinearRegression(), local_importance_methods='shap', n_background=20, random_state=0
        ).fit(X, y)
        local = explained.get_local_importance(X.iloc[:3])
        assert list(local) == ['0', '1', '2']
        # Valeurs SHAP d'un modèle linéaire : coefficient × écart à la moyenne du fond
        coef = explained.estimator_.coef_
        expected = coef * (X.iloc[0].to_numpy() - explained.background_.mean().to_numpy())
        np.testing.assert_allclose([local['0'][name] for name in FEATURES], expected)

    def test_several_local_methods_on_an_array(self):
        pytest.importorskip('shap')
        pytest.importorskip('lime')
        X, y = make_regression()
        explained = FeatureImportanceRegressor(
            LinearRegression(), local_importance_methods=['shap', 'lime'], n_background=20, random_state=0
        ).fit(X.to_numpy(), y.to_numpy())
        # Lignes d'un tableau identifiées par leur position, variables nommées x0, x1, x2
        local = explained.get_local_importance(X.to_numpy()[5:7])
        assert list(local) == ['shap', 'lime']
        assert list(local['shap']) == ['0', '1'] and list(local['lime']) == ['0', '1']
        assert list(local['shap']['0']) == ['x0', 'x1', 'x2']
        assert '_error' not in local['lime']['0']
