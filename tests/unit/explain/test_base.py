"""Unit tests of ``tsforecast.explain.base``: the feature importance predictors as sklearn estimators.

The checks of ``sklearn.utils.estimator_checks`` on regressors and classifiers (alone and in
pipelines) and the unit rules of the adapter contract on a wrapped ridge; then targeted scenarios:
constructor storing its parameters unchanged, ``fit`` (validation of the methods and parameters,
clone of the wrapped estimator, numpy and pandas inputs, background sample, explainer cache),
pre-fitted models through ``FrozenEstimator``, classifier labels and conditional methods,
``NotFittedError``, ``sample_weight`` with and without metadata routing, delegated tags; the
importance methods at a level and aggregated to an earlier one, the local importances and
explanations, and the SHAP explainer cached by level (explanation reused without calling the model,
cache left out of the pickle).
"""
import pickle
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
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import get_tags
from sklearn.utils.estimator_checks import parametrize_with_checks

from tests.support.adapter_cases import explain_ridge_case
from tests.support.adapter_contract import AdapterContractTests
from tests.support.datasets import build_adapter_panel
from tests.support.estimators import RecordingEstimator
from tsforecast.explain import FeatureImportanceClassifier, FeatureImportanceRegressor
from tsforecast.explain.importance import LIMELocalCalculator, PermutationImportanceCalculator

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
    # Générateur du jeu
    rng = np.random.default_rng(seed)
    # Variables numériques a et b, variable textuelle cat
    X = pd.DataFrame({
        'a': rng.normal(size=n_rows),
        'b': rng.normal(size=n_rows),
        'cat': pd.array(np.resize(['u', 'v', 'w'], n_rows), dtype='str'),
    })
    # Cible : effet de a et indicatrice de la catégorie u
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


# Contrôles de sklearn sur les prédicteurs, seuls et en pipeline
@parametrize_with_checks(CHECKED_ESTIMATORS)
def test_sklearn_estimator_checks(estimator, check):
    """Every check of ``sklearn.utils.estimator_checks`` passes, none expected to fail."""
    check(estimator)


# Classe des règles unitaires du contrat des adapters, prédicteur autour d'une ridge
class TestExplainedRidgeContract(AdapterContractTests):
    """Unit rules of the adapter contract, the predictor wrapping a ridge regression."""

    case = explain_ridge_case()


# =============================================================================
# Constructeur
# =============================================================================
class TestConstructor:
    """The constructor stores its parameters, without conversion nor validation."""

    # Paramètres stockés tels que reçus
    def test_parameters_are_stored_unchanged(self):
        # Estimateur et méthodes locales donnés au constructeur
        ridge = Ridge()
        local_methods = [permutation()]
        # Prédicteur construit avec tous les paramètres
        explained = FeatureImportanceRegressor(
            ridge,
            global_importance_methods='permutation',
            local_importance_methods=local_methods,
            importance_step='scale',
            n_background=5,
            random_state=3,
        )
        # Paramètres relus : mêmes noms, mêmes objets que ceux donnés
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

    # Valeurs invalides acceptées jusqu'au fit
    def test_invalid_values_are_accepted_until_fit(self):
        explained = FeatureImportanceRegressor(Ridge(), global_importance_methods='unknown', n_background=0)
        assert explained.get_params()['global_importance_methods'] == 'unknown'

    # Paramètres imbriqués lus et posés avant le fit
    def test_nested_parameters_before_fit(self):
        explained = FeatureImportanceRegressor(Ridge(alpha=2.0))
        assert explained.get_params()['estimator__alpha'] == 2.0
        explained.set_params(estimator__alpha=5.0)
        assert explained.estimator.alpha == 5.0

    # Refus des paramètres supprimés
    @pytest.mark.parametrize('removed', ['verbose', 'log_filename'])
    def test_removed_parameters_are_rejected(self, removed):
        with pytest.raises(TypeError):
            FeatureImportanceRegressor(Ridge(), **{removed: True})

    # Paramètres après l'estimateur nommés seulement
    def test_parameters_after_the_estimator_are_keyword_only(self):
        with pytest.raises(TypeError):
            FeatureImportanceRegressor(Ridge(), 'permutation')


# =============================================================================
# Entraînement
# =============================================================================
class TestFit:
    """``fit`` validates the methods, fits a clone and records the feature attributes."""

    # Estimateur enveloppé cloné, jamais modifié
    def test_wrapped_estimator_is_cloned(self):
        X, y = make_regression()
        ridge = Ridge()
        explained = FeatureImportanceRegressor(ridge).fit(X, y)
        # Objet passé en paramètre jamais entraîné, copie entraînée à sa place
        assert not hasattr(ridge, 'coef_')
        assert explained.estimator_ is not ridge
        np.testing.assert_allclose(explained.predict(X), Ridge().fit(X, y).predict(X))

    # Entrée en DataFrame : noms des colonnes enregistrés
    def test_dataframe_input_records_the_column_names(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge()).fit(X, y)
        assert explained.n_features_in_ == 3
        assert explained.feature_names_in_.dtype == object
        assert explained.feature_names_in_.tolist() == FEATURES

    # Entrée en tableau : pas de noms de colonnes, nombre de colonnes enregistré
    def test_numpy_input(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge()).fit(X.to_numpy(), y.to_numpy())
        assert explained.n_features_in_ == 3
        assert not hasattr(explained, 'feature_names_in_')
        assert explained.predict(X.to_numpy()).shape == (len(X),)

    # Noms de colonnes entiers : pas de feature_names_in_
    def test_integer_column_names_are_not_feature_names(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge()).fit(X.set_axis([0, 1, 2], axis=1), y)
        assert explained.n_features_in_ == 3
        assert not hasattr(explained, 'feature_names_in_')

    # Refus de noms de colonnes de types mêlés
    def test_mixed_column_names_are_refused(self):
        X, y = make_regression()
        with pytest.raises(TypeError, match='Feature names'):
            FeatureImportanceRegressor(Ridge()).fit(X.set_axis(['a', 1, 'c'], axis=1), y)

    # Méthodes valides acceptées, par nom ou par instance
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

    # Refus des paramètres invalides au fit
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

    # Refus des méthodes d'un type invalide
    @pytest.mark.parametrize('methods', [3, [object()], ['permutation', 1.5]])
    def test_methods_of_an_invalid_type_are_refused(self, methods):
        X, y = make_regression()
        with pytest.raises(TypeError, match='calculator'):
            FeatureImportanceRegressor(Ridge(), global_importance_methods=methods).fit(X, y)

    # Cache des explainers vidé à chaque fit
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

    # Fond tiré d'un DataFrame : index et dtypes gardés
    def test_sample_of_a_dataframe(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge(), n_background=10, random_state=0).fit(X, y)
        background = explained.background_
        assert isinstance(background, pd.DataFrame) and len(background) == 10
        # Lignes de X, dans l'ordre de X, avec leurs étiquettes et leurs dtypes
        assert background.index.is_monotonic_increasing
        pd.testing.assert_frame_equal(background, X.loc[background.index])

    # Tirage du fond reproductible avec une graine
    def test_seeded_draw(self):
        # Fonds tirés avec les graines 0, 0 puis 1
        X, y = make_regression()
        index = [
            FeatureImportanceRegressor(Ridge(), n_background=10, random_state=seed).fit(X, y).background_.index
            for seed in (0, 0, 1)
        ]
        # Même graine, mêmes lignes ; autre graine, autres lignes
        assert index[0].equals(index[1])
        assert not index[0].equals(index[2])

    # Toutes les lignes gardées quand n_background dépasse leur nombre
    def test_every_row_when_n_background_exceeds_the_rows(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge(), n_background=100).fit(X, y)
        pd.testing.assert_frame_equal(explained.background_, X)

    # Fond tiré d'un panel : index (entité, date) gardé
    def test_panel_index_is_kept(self):
        X, y = build_adapter_panel()
        explained = FeatureImportanceRegressor(Ridge(), n_background=20, random_state=0).fit(X, y)
        positions = X.index.get_indexer(explained.background_.index)
        assert len(positions) == 20 and (positions >= 0).all()
        assert (np.diff(positions) > 0).all()

    # Fond tiré d'un tableau : tableau rendu
    def test_numpy_input(self):
        X, y = make_regression()
        values = X.to_numpy()
        explained = FeatureImportanceRegressor(Ridge(), n_background=100).fit(values, y.to_numpy())
        assert isinstance(explained.background_, np.ndarray)
        np.testing.assert_array_equal(explained.background_, values)

    # Fond tiré d'une matrice creuse : matrice CSR rendue
    @pytest.mark.parametrize('to_sparse', [sp.csr_matrix, sp.coo_matrix, sp.coo_array])
    def test_sparse_input(self, to_sparse):
        # Entrée en matrice creuse
        X, y = make_regression()
        sparse = to_sparse(X.to_numpy())
        explained = FeatureImportanceRegressor(LinearRegression(), n_background=100).fit(sparse, y)
        # Fond complet : matrice CSR des mêmes valeurs
        assert sp.issparse(explained.background_) and explained.background_.format == 'csr'
        np.testing.assert_array_equal(explained.background_.toarray(), X.to_numpy())
        # Fond tiré : sept lignes
        sampled = FeatureImportanceRegressor(LinearRegression(), n_background=7, random_state=0).fit(sparse, y)
        assert sampled.background_.shape == (7, 3)

    # Entrée jamais modifiée par le fit
    def test_input_is_not_modified(self):
        # Copies de référence de l'entrée, tableau en lecture seule
        X, y = make_regression()
        values = X.to_numpy(copy=True)
        values.flags.writeable = False
        before = X.copy()
        # Fit sur un DataFrame, puis sur un tableau en lecture seule
        FeatureImportanceRegressor(Ridge(), n_background=10, random_state=0).fit(X, y)
        FeatureImportanceRegressor(Ridge(), n_background=10, random_state=0).fit(values, y)
        # Entrées inchangées
        pd.testing.assert_frame_equal(X, before)
        np.testing.assert_array_equal(values, before.to_numpy())


# =============================================================================
# Modèle déjà entraîné
# =============================================================================
class TestFrozenEstimator:
    """A pre-fitted model is explained through ``FrozenEstimator``, never refitted."""

    # Modèle déjà entraîné expliqué sans nouvel ajustement
    def test_prefitted_model_is_explained_without_refit(self):
        # Modèle déjà entraîné, gelé
        X, y = make_regression()
        fitted = Ridge().fit(X, y)
        coef = fitted.coef_.copy()
        # Prédicteur ajusté sur un autre jeu : l'estimateur gelé n'est pas réajusté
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
        assert importances['permutation'].idxmax() == 'a'

    # Erreur de non-entraînement avant le fit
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

    # Classes textuelles d'un classifieur
    def test_textual_classes(self):
        X, labels = make_classification()
        explained = FeatureImportanceClassifier(LogisticRegression()).fit(X, labels)
        assert explained.classes_.tolist() == ['down', 'up']
        assert set(explained.predict(X)) == {'down', 'up'}
        # Probabilités dans l'ordre de classes_, score délégué
        np.testing.assert_allclose(explained.predict_proba(X), explained.estimator_.predict_proba(X))
        assert explained.score(X, labels) == explained.estimator_.score(X, labels)

    # Méthodes conditionnelles disponibles selon l'estimateur enveloppé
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

    # Régresseur sans méthodes de classifieur
    def test_regressor_has_no_classifier_method(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge()).fit(X, y)
        assert not any(hasattr(explained, method) for method in ('predict_proba', 'decision_function', 'classes_'))


# =============================================================================
# Méthodes appelées avant le fit
# =============================================================================
class TestNotFitted:
    """Every method raises the predictor's own ``NotFittedError`` before ``fit``."""

    # Méthodes d'explication avant le fit : erreur de non-entraînement
    @pytest.mark.parametrize(
        'method',
        [
            'predict', 'predict_proba', 'score', 'get_global_importance', 'get_local_importance',
            'get_shap_explanation', 'get_lime_explanations',
        ],
    )
    def test_methods_before_fit(self, method):
        X, labels = make_classification()
        # Modèle gelé déjà entraîné : seul le contrôle du méta-estimateur peut refuser l'appel
        explained = FeatureImportanceClassifier(
            FrozenEstimator(LogisticRegression().fit(X, labels)), local_importance_methods='shap'
        )
        # Dictionnaire méthode -> appel de cette méthode sur le prédicteur non ajusté
        calls = {
            'predict': lambda: explained.predict(X),
            'predict_proba': lambda: explained.predict_proba(X),
            'score': lambda: explained.score(X, labels),
            'get_global_importance': lambda: explained.get_global_importance(X, labels),
            'get_local_importance': lambda: explained.get_local_importance(X.iloc[:2]),
            'get_shap_explanation': lambda: explained.get_shap_explanation(X.iloc[:2]),
            'get_lime_explanations': lambda: explained.get_lime_explanations(X.iloc[:2]),
        }
        # Erreur de non-entraînement du prédicteur lui-même
        with pytest.raises(NotFittedError, match='FeatureImportanceClassifier'):
            calls[method]()


# =============================================================================
# Poids des lignes et routage des métadonnées
# =============================================================================
class TestSampleWeight:
    """``sample_weight`` reaches the wrapped estimator, routed when routing is enabled."""

    # Poids croissants des lignes
    @staticmethod
    def weights(n_rows: int) -> np.ndarray:
        """Increasing weights of the rows."""
        return np.linspace(0.1, 2.0, n_rows)

    # Paramètres du fit et du score transmis sans routage
    def test_fit_and_score_parameters_without_routing(self):
        # Poids croissants des lignes
        X, y = make_regression()
        weights = self.weights(len(X))
        # Fit pondéré, comparé à la ridge seule
        explained = FeatureImportanceRegressor(Ridge()).fit(X, y, sample_weight=weights)
        expected = Ridge().fit(X, y, sample_weight=weights)
        np.testing.assert_allclose(explained.estimator_.coef_, expected.coef_)
        # Score pondéré égal à celui de la ridge seule
        assert explained.score(X, y, sample_weight=weights) == pytest.approx(
            expected.score(X, y, sample_weight=weights)
        )

    # Poids demandés par l'estimateur enveloppé, routés
    def test_requested_sample_weight_is_routed(self):
        # Référence : ridge ajustée avec les poids
        X, y = make_regression()
        weights = self.weights(len(X))
        expected = Ridge().fit(X, y, sample_weight=weights)
        # Routage actif : la ridge demande les poids au fit et au score
        with config_context(enable_metadata_routing=True):
            ridge = Ridge().set_fit_request(sample_weight=True).set_score_request(sample_weight=True)
            explained = FeatureImportanceRegressor(ridge).fit(X, y, sample_weight=weights)
            score = explained.score(X, y, sample_weight=weights)
        # Coefficients et score égaux à ceux de la référence
        np.testing.assert_allclose(explained.estimator_.coef_, expected.coef_)
        assert score == pytest.approx(expected.score(X, y, sample_weight=weights))

    # Poids non demandés par l'estimateur enveloppé, refusés avec le routage
    def test_unrequested_sample_weight_is_refused_with_routing(self):
        X, y = make_regression()
        with config_context(enable_metadata_routing=True):
            with pytest.raises(UnsetMetadataPassedError):
                FeatureImportanceRegressor(Ridge()).fit(X, y, sample_weight=self.weights(len(X)))

    # Routage des métadonnées décrit par l'estimateur enveloppé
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

    # Étiquettes d'entrée et de cible reprises de l'estimateur enveloppé
    def test_input_and_target_tags(self):
        assert get_tags(FeatureImportanceRegressor(HistGradientBoostingRegressor())).input_tags.allow_nan
        linear = get_tags(FeatureImportanceRegressor(LinearRegression()))
        assert not linear.input_tags.allow_nan
        assert linear.target_tags.multi_output
        assert get_tags(FeatureImportanceClassifier(LogisticRegression())).estimator_type == 'classifier'

    # Étiquettes de classifieur et de régresseur reprises de l'estimateur enveloppé
    def test_classifier_and_regressor_tags(self):
        # Étiquettes propres au type, différentes des valeurs par défaut des mixins
        assert get_tags(FeatureImportanceClassifier(DecisionTreeClassifier())).classifier_tags.multi_label
        assert get_tags(FeatureImportanceClassifier(DummyClassifier())).classifier_tags.poor_score
        assert get_tags(FeatureImportanceRegressor(DummyRegressor())).regressor_tags.poor_score
        assert not get_tags(FeatureImportanceRegressor(Ridge())).regressor_tags.poor_score

    # Objet enveloppé sans étiquettes : étiquettes de la classe seules
    def test_object_without_tags(self):
        tags = get_tags(FeatureImportanceRegressor(object()))
        assert tags.estimator_type == 'regressor'
        assert not tags.input_tags.allow_nan

    # Valeurs manquantes transmises à un estimateur qui les accepte
    def test_missing_values_reach_an_estimator_allowing_them(self):
        X, y = make_regression()
        X_missing = X.copy()
        X_missing.iloc[::7, 1] = np.nan
        explained = FeatureImportanceRegressor(HistGradientBoostingRegressor(max_iter=20, random_state=0))
        assert np.isfinite(explained.fit(X_missing, y).predict(X_missing)).all()


# =============================================================================
# Méthodes d'importance lisant l'estimateur entraîné
# =============================================================================
class TestImportanceMethods:
    """The importance methods explain ``estimator_`` at the requested level and return pandas objects."""

    # Permutation à l'étape nommée
    def test_permutation_at_a_named_step(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(three_step_pipeline(), global_importance_methods=permutation())
        importances = explained.fit(X, y).get_global_importance(X, y, step='impute')
        assert importances.index.tolist() == FEATURES
        assert importances['permutation'].idxmax() == 'a'

    # Niveau par défaut sur les colonnes de X
    def test_importance_step_on_the_original_columns(self):
        X, y = make_mixed()
        explained = FeatureImportanceRegressor(
            encoded_forest(), global_importance_methods=permutation(), importance_step='original'
        ).fit(X, y)
        # Colonnes brutes, dont la colonne textuelle, permutées à travers tout le pipeline
        importances = explained.get_global_importance(X, y)
        assert importances.index.tolist() == ['a', 'b', 'cat']
        assert importances.loc['a', 'permutation'] > importances.loc['cat', 'permutation'] > importances.loc['b', 'permutation']

    # Importances natives à l'entrée de l'estimateur final
    def test_native_importances_at_the_input_of_the_final_estimator(self):
        X, y = make_mixed()
        explained = FeatureImportanceRegressor(encoded_forest(), global_importance_methods='native').fit(X, y)
        importances = explained.get_global_importance()
        assert importances.index.tolist() == ['num__a', 'num__b', 'cat__cat_u', 'cat__cat_v', 'cat__cat_w']
        # Niveau réservé 'final' : même résultat que le niveau par défaut
        pd.testing.assert_frame_equal(explained.get_global_importance(step='final'), importances)

    # Méthodes revalidées à chaque explication
    def test_methods_are_checked_again_at_explanation(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge(), global_importance_methods=permutation()).fit(X, y)
        # Méthodes changées après le fit : deux calculateurs de même nom
        explained.set_params(global_importance_methods=[permutation(), permutation()])
        with pytest.raises(ValueError, match="'permutation' is requested twice"):
            explained.get_global_importance(X, y)

    # Plusieurs méthodes globales, une colonne chacune
    def test_several_global_methods(self):
        pytest.importorskip('shap')
        X, y = make_mixed()
        explained = FeatureImportanceRegressor(
            encoded_forest(), global_importance_methods=['native', permutation(), 'shap'], random_state=0
        ).fit(X, y)
        # Une colonne par méthode, dans l'ordre demandé, mêmes variables à l'entrée de la forêt
        importances = explained.get_global_importance(X, y)
        assert importances.columns.tolist() == ['native', 'permutation', 'permutation_std', 'shap']
        assert importances.index.tolist() == ['num__a', 'num__b', 'cat__cat_u', 'cat__cat_v', 'cat__cat_w']

    # Refus d'une permutation sans données
    @pytest.mark.parametrize('with_X, message', [(False, 'require X'), (True, 'requires X and y')])
    def test_permutation_without_data(self, with_X, message):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge(), global_importance_methods=permutation()).fit(X, y)
        with pytest.raises(ValueError, match=message):
            explained.get_global_importance(X if with_X else None)

    # Refus d'un SHAP global sans données ni explication
    def test_global_shap_without_data(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge(), global_importance_methods='shap').fit(X, y)
        with pytest.raises(ValueError, match="methods \\['shap'\\] require X"):
            explained.get_global_importance()

    # Refus d'une importance locale sans méthode locale configurée
    def test_local_importance_without_local_method(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge()).fit(X, y)
        with pytest.raises(ValueError, match='No local importance method'):
            explained.get_local_importance(X.iloc[:2])

    # Importances natives absentes, signalées à l'explication
    def test_unavailable_native_importance_is_reported_at_explanation(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(Ridge(), global_importance_methods='native').fit(X, y)
        with pytest.raises(ValueError, match='feature_importances_'):
            explained.get_global_importance()

    # Refus d'une étape nommée comme un niveau réservé
    def test_step_named_like_a_reserved_level_is_refused(self):
        X, y = make_regression()
        pipeline = Pipeline([('final', StandardScaler()), ('model', Ridge())])
        explained = FeatureImportanceRegressor(pipeline, global_importance_methods='native').fit(X, y)
        with pytest.raises(ValueError, match='rename the step'):
            explained.get_global_importance(step='final')


# Classe de tests de la remontée vers un niveau antérieur
class TestAggregation:
    """``aggregate_to`` gives the importances at an earlier level."""

    # Importances natives sommées à travers un ColumnTransformer
    def test_native_importances_summed_through_a_column_transformer(self):
        X, y = make_mixed()
        explained = FeatureImportanceRegressor(encoded_forest(), global_importance_methods='native').fit(X, y)
        final = explained.get_global_importance()
        original = explained.get_global_importance(aggregate_to='original')
        # Indicatrices sommées sur leur colonne, colonnes numériques reprises une à une
        assert original.index.tolist() == ['a', 'b', 'cat']
        assert original.loc['a', 'native'] == final.loc['num__a', 'native']
        assert original.loc['cat', 'native'] == pytest.approx(
            final.loc[['cat__cat_u', 'cat__cat_v', 'cat__cat_w'], 'native'].sum()
        )

    # Remontée vers le même niveau : identité
    def test_aggregation_to_the_same_level_is_the_identity(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(three_step_pipeline(), global_importance_methods=permutation()).fit(X, y)
        pd.testing.assert_frame_equal(
            explained.get_global_importance(X, y, step='scale', aggregate_to='scale'),
            explained.get_global_importance(X, y, step='scale'),
        )

    # Refus d'une étape inconnue
    @pytest.mark.parametrize('levels', [{'step': 'nope'}, {'aggregate_to': 'nope'}])
    def test_unknown_step(self, levels):
        X, y = make_regression()
        forest = Pipeline([('scale', StandardScaler()), ('model', RandomForestRegressor(n_estimators=2, random_state=0))])
        explained = FeatureImportanceRegressor(forest, global_importance_methods='native').fit(X, y)
        with pytest.raises(ValueError, match="Unknown step 'nope'"):
            explained.get_global_importance(**levels)

    # Refus d'un niveau de rendu postérieur au niveau d'explication
    def test_later_level_is_refused(self):
        X, y = make_regression()
        explained = FeatureImportanceRegressor(three_step_pipeline(), global_importance_methods=permutation()).fit(X, y)
        with pytest.raises(ValueError, match='earlier level only'):
            explained.get_global_importance(X, y, step='impute', aggregate_to='scale')


# Classe de tests des explications locales
class TestLocalExplanations:
    """Local importances, SHAP explanation and LIME explanations of the fitted predictor."""

    # SHAP local calculé avec le fond du fit
    def test_local_shap_uses_the_background_sample(self):
        # Prédicteur à SHAP local, fond de vingt lignes
        pytest.importorskip('shap')
        X, y = make_regression()
        explained = FeatureImportanceRegressor(
            LinearRegression(), local_importance_methods='shap', n_background=20, random_state=0
        ).fit(X, y)
        # Contributions des trois premières lignes, indexées comme elles
        local = explained.get_local_importance(X.iloc[:3])['shap']
        assert local.index.equals(X.index[:3]) and local.columns.tolist() == FEATURES
        # Valeurs SHAP d'un modèle linéaire : coefficient × écart à la moyenne du fond
        coef = explained.estimator_.coef_
        expected = coef * (X.iloc[:3].to_numpy() - explained.background_.mean().to_numpy())
        np.testing.assert_allclose(local.to_numpy(), expected, atol=1e-10)

    # Plusieurs méthodes locales sur un tableau
    def test_several_local_methods_on_an_array(self):
        pytest.importorskip('shap')
        pytest.importorskip('lime')
        X, y = make_regression()
        explained = FeatureImportanceRegressor(
            LinearRegression(), local_importance_methods=['shap', 'lime'], n_background=20, random_state=0
        ).fit(X.to_numpy(), y.to_numpy())
        # Lignes d'un tableau indexées par leur position, variables nommées x0, x1, x2
        local = explained.get_local_importance(X.to_numpy()[5:7])
        assert list(local) == ['shap', 'lime']
        for frame in local.values():
            assert frame.index.tolist() == [0, 1] and frame.columns.tolist() == ['x0', 'x1', 'x2']

    # Explication d'un panel à étiquettes textuelles
    def test_panel_explanation_with_textual_labels(self):
        # Panel et étiquettes textuelles de classe
        pytest.importorskip('shap')
        X, y = build_adapter_panel(n_dates=12)
        labels = pd.Series(np.where(y > y.median(), 'up', 'down'), index=y.index, dtype='str')
        # Classifieur en pipeline, SHAP local
        explained = FeatureImportanceClassifier(
            make_pipeline(StandardScaler(), LogisticRegression()), local_importance_methods='shap',
            n_background=10, random_state=0,
        ).fit(X, labels)
        # Blocs de classes : valeurs opposées pour un classifieur binaire
        local = explained.get_local_importance(X.iloc[:4], classes=['down', 'up'])['shap']
        assert local.index.equals(X.index[:4])
        assert local.columns.names == ['class', 'feature']
        np.testing.assert_allclose(local['up'].to_numpy(), -local['down'].to_numpy(), atol=1e-12)
        # Explication SHAP : classes nommées, une valeur par ligne, variable et classe
        explanation = explained.get_shap_explanation(X.iloc[:4])
        assert explanation.output_names == ['down', 'up'] and explanation.values.shape == (4, 2, 2)

    # Explications LIME aux réglages du calculateur configuré
    def test_lime_explanations_follow_the_configured_calculator(self):
        # Prédicteur dont la méthode locale est un calculateur LIME configuré
        pytest.importorskip('lime')
        X, y = make_regression()
        explained = FeatureImportanceRegressor(
            LinearRegression(), local_importance_methods=LIMELocalCalculator(num_samples=50, random_state=0)
        ).fit(X, y)
        # Explications LIME de deux lignes, puis poids locaux
        explanations = explained.get_lime_explanations(X.iloc[:2])
        assert explanations.index.equals(X.index[:2])
        local = explained.get_local_importance(X.iloc[:2])['lime']
        # Mêmes poids, lus dans les explications et dans les importances locales
        weights = dict(explanations.iloc[0].as_map()[1])
        np.testing.assert_allclose([weights[position] for position in range(3)], local.iloc[0].to_numpy())


# Classe de tests du cache des explainers
class TestExplainerCache:
    """The SHAP explainer built on ``background_`` is cached by level, never pickled."""

    # Compteur des constructions d'explainers SHAP
    @staticmethod
    def counting(monkeypatch):
        """Replace ``shap.Explainer`` by a wrapper counting its constructions."""
        shap = pytest.importorskip('shap')
        built = []
        original = shap.Explainer

        # Construction comptée, puis déléguée à shap
        def explainer(*args, **kwargs):
            built.append(kwargs.get('algorithm'))
            return original(*args, **kwargs)

        monkeypatch.setattr(shap, 'Explainer', explainer)
        return built

    # Une construction d'explainer par niveau
    def test_one_construction_per_level(self, monkeypatch):
        built = self.counting(monkeypatch)
        X, y = make_regression()
        explained = FeatureImportanceRegressor(
            three_step_pipeline(), global_importance_methods='shap', local_importance_methods='shap',
            n_background=10, random_state=0,
        ).fit(X, y)
        # Entrée de l'estimateur final, nommée 'final' ou par son étape : un seul explainer
        first = explained.get_local_importance(X.iloc[:3])['shap']
        explained.get_global_importance(X.iloc[:5])
        explanation = explained.get_shap_explanation(X.iloc[:3], step='scale')
        assert len(built) == 1
        np.testing.assert_array_equal(explanation.values, first.to_numpy())
        # Autre niveau : un second explainer, mis en cache
        explained.get_shap_explanation(X.iloc[:3], step='impute')
        explained.get_local_importance(X.iloc[:3], step='impute')
        assert len(built) == 2 and len(explained._explainer_cache) == 2
        # Fond donné à l'appel : explainer construit hors du cache
        explained.get_shap_explanation(X.iloc[:3], background=X.iloc[:10])
        assert len(built) == 3 and len(explained._explainer_cache) == 2

    # Explication réutilisée sans appel du modèle
    def test_explanation_reused_without_model_call(self):
        # Pipeline dont l'estimateur final enregistre ses appels
        pytest.importorskip('shap')
        X, y = make_regression()
        explained = FeatureImportanceRegressor(
            make_pipeline(StandardScaler(), RecordingEstimator(LinearRegression())),
            global_importance_methods='shap', local_importance_methods='shap', n_background=10, random_state=0,
        ).fit(X, y)
        # Explication calculée, nombre d'appels du modèle noté
        explanation = explained.get_shap_explanation(X.iloc[:5])
        # Modèle final enregistrant chacune de ses prédictions
        recorder = explained.estimator_[-1]
        calls = len(recorder.predict_X_)
        global_shap = explained.get_global_importance(X.iloc[:5], explanation=explanation)
        local_shap = explained.get_local_importance(X.iloc[:5], explanation=explanation)['shap']
        assert len(recorder.predict_X_) == calls
        np.testing.assert_allclose(global_shap['shap'], np.abs(explanation.values).mean(axis=0))
        np.testing.assert_array_equal(local_shap.to_numpy(), explanation.values)

    # Sérialisation après une explication : cache exclu
    def test_pickle_after_an_explanation(self):
        # Prédicteur après une explication : un explainer en cache
        pytest.importorskip('shap')
        X, y = make_regression()
        explained = FeatureImportanceRegressor(
            LinearRegression(), local_importance_methods='shap', n_background=10, random_state=0
        ).fit(X, y)
        before = explained.get_local_importance(X.iloc[:3])['shap']
        assert len(explained._explainer_cache) == 1
        # Sérialisation puis relecture
        restored = pickle.loads(pickle.dumps(explained))
        # Cache absent de la copie, gardé par l'original, explications identiques
        assert '_explainer_cache' not in restored.__dict__ and len(explained._explainer_cache) == 1
        pd.testing.assert_frame_equal(restored.get_local_importance(X.iloc[:3])['shap'], before)
