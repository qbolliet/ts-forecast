"""Unit tests of ``tsforecast.explain.importance.utils``: shared helpers of the calculators.

The prediction function (columns learnt by the model, single output; a model declaring
``predict_rowwise`` called at the labels of the explained row, refused outside an explained row),
the checks run before SHAP and LIME (numeric columns, missing values, trial call without the index
of ``X``, or on two rows sharing the labels of the explained row), the integer seed
and the restored global generator, the classes explained for a classifier, the pandas results,
the representation of the calculators, and the rebuilt ``shap.Explanation`` (single margin of a
binary classifier, width of the values).
"""
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC

from tests.support.estimators import RowRegressorAdapter, RowwiseRegressorAdapter
from tests.support.datasets import build_adapter_series
from tsforecast.explain.importance import LIMELocalCalculator, PermutationImportanceCalculator
from tsforecast.explain.importance.utils import (
    _accepted,
    _as_frame,
    _check_missing,
    _check_numeric,
    _class_selection,
    _ClassSelection,
    _explained_row,
    _global_seed,
    _is_rowwise,
    _local_frame,
    _PredictionFunction,
    _prediction_function,
    _probe,
    _seed_from,
    _select_classes,
    _shap_explanation,
)

pytestmark = pytest.mark.internal


# Fonction de construction d'un petit jeu de régression
def make_data(n_rows: int = 20):
    """``(X, y)``: columns ``a``, ``b``, ``y = 2·a``."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(n_rows, 2)), columns=['a', 'b'])
    return X, 2.0 * X['a']


# Régresseur à deux sorties
class TwoOutputs(RegressorMixin, BaseEstimator):
    """Regressor predicting two targets."""

    # Apprentissage du nombre de colonnes
    def fit(self, X, y):
        self.n_features_in_ = np.shape(X)[1]
        return self

    # Deux sorties nulles par ligne
    def predict(self, X):
        return np.zeros((len(X), 2))


# Classifieur prédisant une étiquette absente de classes_
class StrayClassifier(ClassifierMixin, BaseEstimator):
    """Classifier whose ``predict`` returns a label outside ``classes_``."""

    # Classes connues : down et up
    def fit(self, X, y):
        self.classes_ = np.array(['down', 'up'])
        return self

    # Étiquette inconnue pour chaque ligne
    def predict(self, X):
        return np.array(['sideways'] * len(X))


# Adapter ligne à ligne relevant l'index des lignes reçues par predict_rowwise
class IndexRecordingAdapter(RowwiseRegressorAdapter):
    """``RowwiseRegressorAdapter`` recording the index of each frame given to ``predict_rowwise``."""

    # Relevé de l'index, puis prévision ligne à ligne
    def predict_rowwise(self, X):
        self.indexes_ = getattr(self, 'indexes_', []) + [X.index]
        return super().predict_rowwise(X)


# Adapter déclarant predict_rowwise mais refusant les étiquettes répétées
class DuplicateRefusingAdapter(RowRegressorAdapter):
    """Adapter whose ``predict_rowwise`` is its ``predict``, which refuses repeated labels."""

    # Prévision ordinaire, doublons refusés
    def predict_rowwise(self, X):
        return self.predict(X)


# Classe de tests de la fonction de prédiction appelée par SHAP et LIME
class TestPredictionFunction:
    """Prediction of the model on arrays, in the form it learnt."""

    # Colonnes remises dans l'ordre appris par le modèle
    def test_columns_are_reordered_as_learnt(self):
        X, y = make_data()
        model = LinearRegression().fit(X[['b', 'a']], y)
        prediction = _PredictionFunction(model, ['a', 'b'], 'predict')
        np.testing.assert_allclose(prediction(X.to_numpy()), model.predict(X[['b', 'a']]))

    # Modèle appris sans noms : tableau reçu tel quel
    def test_model_without_names_receives_an_array(self):
        X, y = make_data()
        model = LinearRegression().fit(X.to_numpy(), y)
        prediction = _PredictionFunction(model, ['x0', 'x1'], 'predict')
        assert prediction.columns is None
        np.testing.assert_allclose(prediction(X.to_numpy()), model.predict(X.to_numpy()))

    # Refus d'un modèle qui a appris d'autres colonnes
    def test_other_learnt_columns_are_refused(self):
        X, y = make_data()
        with pytest.raises(ValueError, match='learnt the columns'):
            _PredictionFunction(LinearRegression().fit(X, y), ['a', 'c'], 'predict')

    # Sortie à une colonne aplatie, sortie à plusieurs colonnes refusée
    def test_single_column_output_is_flattened_and_several_refused(self):
        X, y = make_data()
        model = LinearRegression().fit(X, y.to_frame())
        assert _PredictionFunction(model, ['a', 'b'], 'predict')(X.to_numpy()).shape == (len(X),)
        prediction = _PredictionFunction(TwoOutputs().fit(X, y), ['a', 'b'], 'predict')
        with pytest.raises(ValueError, match='predicting 2 targets'):
            prediction(X.to_numpy())

    # Refus d'une sortie multi-étiquettes
    def test_multi_label_output_is_refused(self):
        prediction = _PredictionFunction(LinearRegression(), ['a'], 'predict_proba')
        with pytest.raises(ValueError, match='multi-label'):
            prediction.shape_output([np.zeros((2, 2)), np.zeros((2, 2))])

    # Fonction de prédiction sérialisable
    def test_picklable(self):
        X, y = make_data()
        prediction = _PredictionFunction(LinearRegression().fit(X, y), ['a', 'b'], 'predict')
        restored = pickle.loads(pickle.dumps(prediction))
        np.testing.assert_allclose(restored(X.to_numpy()), prediction(X.to_numpy()))

    # Classifieur sans probabilités refusé
    def test_classifier_needs_predict_proba(self):
        X, y = make_data()
        labels = np.where(y > 0, 'up', 'down')
        assert _prediction_function(LogisticRegression().fit(X, labels), ['a', 'b'], 'SHAP').method == 'predict_proba'
        with pytest.raises(ValueError, match='has no predict_proba'):
            _prediction_function(SVC().fit(X, labels), ['a', 'b'], 'LIME')


# Classe de tests de la prédiction ligne à ligne aux étiquettes de la ligne expliquée
class TestRowwisePrediction:
    """A model declaring ``predict_rowwise`` receives the rows at the labels of the explained row."""

    # Détection d'un modèle qui déclare predict_rowwise
    def test_detection(self):
        X, y = build_adapter_series(n_dates=12)
        model = RowwiseRegressorAdapter().fit(X, y)
        assert _is_rowwise(model) and _is_rowwise(FrozenEstimator(model))
        assert not _is_rowwise(RowRegressorAdapter().fit(X, y)) and not _is_rowwise(LinearRegression())
        assert _PredictionFunction(model, list(X.columns), 'predict').rowwise

    # Lignes synthétiques placées aux étiquettes de la ligne expliquée
    def test_rows_placed_at_the_labels_of_the_explained_row(self):
        X, y = build_adapter_series(n_dates=12)
        model = IndexRecordingAdapter().fit(X, y)
        # Trois lignes synthétiques, colonnes données dans un autre ordre que celui appris
        prediction = _PredictionFunction(model, ['x2', 'x1'], 'predict')
        with _explained_row(X.index[[5]]):
            output = prediction(X[['x2', 'x1']].to_numpy()[:3])
        assert model.indexes_[-1].equals(X.index[[5, 5, 5]])
        np.testing.assert_allclose(output, model.regressor_.predict(X.to_numpy()[:3]))

    # Refus d'un appel hors d'une ligne expliquée
    def test_refused_outside_an_explained_row(self):
        X, y = build_adapter_series(n_dates=12)
        prediction = _PredictionFunction(RowwiseRegressorAdapter().fit(X, y), list(X.columns), 'predict')
        with pytest.raises(RuntimeError, match='no explained row is set'):
            prediction(X.to_numpy()[:2])

    # Ligne expliquée retirée en sortie du bloc
    def test_explained_row_is_reset_after_the_block(self):
        # Modèle ligne à ligne entraîné
        X, y = build_adapter_series(n_dates=12)
        prediction = _PredictionFunction(RowwiseRegressorAdapter().fit(X, y), list(X.columns), 'predict')
        # Erreur levée dans le bloc : ligne expliquée retirée malgré tout
        with pytest.raises(KeyError):
            with _explained_row(X.index[[0]]):
                raise KeyError('inside')
        # Appel hors du bloc : refusé
        with pytest.raises(RuntimeError, match='no explained row is set'):
            prediction(X.to_numpy()[:1])

    # Fonction de prédiction ligne à ligne sérialisable
    def test_picklable(self):
        X, y = build_adapter_series(n_dates=12)
        prediction = _PredictionFunction(RowwiseRegressorAdapter().fit(X, y), list(X.columns), 'predict')
        restored = pickle.loads(pickle.dumps(prediction))
        with _explained_row(X.index[[2]]):
            np.testing.assert_allclose(restored(X.to_numpy()[:2]), prediction(X.to_numpy()[:2]))


# Classe de tests des contrôles des lignes expliquées et de l'appel d'essai
class TestChecks:
    """Checks run before SHAP and LIME."""

    # Nombres stockés en objets, acceptés comme numériques
    def test_numbers_stored_as_objects_are_numeric(self):
        _check_numeric(pd.DataFrame({'a': pd.array([1.0, 2.0], dtype=object)}), 'SHAP')

    # Refus d'une colonne textuelle, avec le conseil de viser l'entrée de l'estimateur final
    @pytest.mark.parametrize('method, lead', [('SHAP', 'replaces column values'), ('LIME', 'samples new column values')])
    def test_textual_column_is_refused(self, method, lead):
        with pytest.raises(ValueError, match=f"{lead}.*'region' is not numeric.*step='final'"):
            _check_numeric(pd.DataFrame({'a': [1.0], 'region': ['north']}), method)

    # Refus des valeurs manquantes ; SHAP les admet pour un modèle qui les accepte, LIME jamais
    def test_missing_values(self):
        values = np.array([[1.0, np.nan]])
        with pytest.raises(ValueError, match="column 'b' has some"):
            _check_missing(values, ['a', 'b'], 'SHAP', LinearRegression())
        # SHAP sur un modèle qui accepte les valeurs manquantes
        _check_missing(values, ['a', 'b'], 'SHAP', HistGradientBoostingRegressor())
        with pytest.raises(ValueError, match='LIME cannot explain'):
            _check_missing(values, ['a', 'b'], 'LIME', HistGradientBoostingRegressor())

    # Appel d'essai : refus d'un modèle qui exige l'index de dates
    def test_probe_refuses_a_model_needing_the_date_index(self):
        # Modèle qui exige l'index de dates
        X, y = build_adapter_series(n_dates=12)
        prediction = _PredictionFunction(RowRegressorAdapter().fit(X, y), list(X.columns), 'predict')
        # Appel d'essai refusé, avec l'erreur du modèle en cause
        with pytest.raises(
            ValueError, match="SHAP calls the prediction of RowRegressorAdapter.*declares predict_rowwise.*'permutation'"
        ) as error:
            _probe(prediction, X.to_numpy()[:1], 'SHAP')
        assert isinstance(error.value.__cause__, TypeError)

    # Appel d'essai d'un modèle ligne à ligne, aux étiquettes de la ligne
    def test_probe_of_a_rowwise_model(self):
        X, y = build_adapter_series(n_dates=12)
        model = IndexRecordingAdapter().fit(X, y)
        prediction = _PredictionFunction(model, list(X.columns), 'predict')
        # Sans ligne expliquée : aucun appel
        _probe(prediction, X.to_numpy()[:1], 'LIME')
        _probe(prediction, X.to_numpy()[:1], 'LIME', labels=X.index[:0])
        assert not hasattr(model, 'indexes_')
        # Deux copies de la ligne aux étiquettes de la première ligne expliquée
        _probe(prediction, X.to_numpy()[3:5], 'LIME', labels=X.index[[7, 8]])
        assert model.indexes_[-1].equals(X.index[[7, 7]])

    # Appel d'essai : refus d'un modèle ligne à ligne qui refuse les étiquettes répétées
    def test_probe_refuses_a_rowwise_model_refusing_repeated_labels(self):
        # Modèle ligne à ligne qui refuse les étiquettes répétées
        X, y = build_adapter_series(n_dates=12)
        prediction = _PredictionFunction(DuplicateRefusingAdapter().fit(X, y), list(X.columns), 'predict')
        # Appel d'essai aux étiquettes de la première ligne, refusé, avec l'erreur du modèle en cause
        with pytest.raises(
            ValueError, match="LIME calls predict_rowwise of DuplicateRefusingAdapter.*Duplicated.*'permutation'"
        ) as error:
            _probe(prediction, X.to_numpy()[:1], 'LIME', labels=X.index[:1])
        assert isinstance(error.value.__cause__, ValueError)

    # Appel d'essai : contrôle de la forme de la sortie
    def test_probe_checks_the_output(self):
        X, y = make_data()
        prediction = _PredictionFunction(TwoOutputs().fit(X, y), ['a', 'b'], 'predict')
        with pytest.raises(ValueError, match='predicting 2 targets'):
            _probe(prediction, X.to_numpy()[:1], 'SHAP')


# Classe de tests des graines
class TestSeed:
    """Integer seeds and the global generator of numpy."""

    # Graine reproductible d'un Generator, refus d'une chaîne ou d'un booléen
    def test_seed_from_generators(self):
        assert _seed_from(np.random.default_rng(0)) == _seed_from(np.random.default_rng(0))
        with pytest.raises(ValueError, match='random_state must be'):
            _seed_from('zero')
        with pytest.raises(ValueError, match='random_state must be'):
            _seed_from(True)

    # État du générateur global restauré en sortie du bloc
    def test_global_generator_is_restored(self):
        # Premier tirage après la graine 123, attendu après restauration
        np.random.seed(123)
        expected = np.random.rand()
        np.random.seed(123)
        # Tirage dans le bloc, sous la graine 0
        with _global_seed(0):
            inside = np.random.rand()
        # État restauré : même tirage que sans le bloc
        assert np.random.rand() == expected
        with _global_seed(0):
            assert np.random.rand() == inside


# Classe de tests des classes expliquées d'un classifieur
class TestClasses:
    """Classes explained for a classifier."""

    # Régression logistique binaire à étiquettes textuelles
    @staticmethod
    def classifier():
        X, y = make_data()
        return X, LogisticRegression().fit(X, np.where(y > 0, 'up', 'down'))

    # Classe prédite, étiquette donnée et liste d'étiquettes
    def test_predicted_label_and_list(self):
        X, model = self.classifier()
        rows = _class_selection(model, X, None).rows
        np.testing.assert_array_equal(model.classes_[rows], model.predict(X))
        assert _class_selection(model, X, 'up').rows.tolist() == [1] * len(X)
        selection = _class_selection(model, X, ('up', 'down'))
        assert selection.blocks.tolist() == [1, 0] and selection.labels == ['up', 'down']

    # Refus de classes inconnues, en double ou demandées pour un régresseur
    @pytest.mark.parametrize('classes, message', [
        ('flat', "Unknown class 'flat'"),
        (['up', 'flat'], 'Unknown classes'),
        (['up', 'up'], 'listed twice'),
    ])
    def test_invalid_classes(self, classes, message):
        X, model = self.classifier()
        with pytest.raises(ValueError, match=message):
            _class_selection(model, X, classes)

    # Régresseur sans classes, refus d'une prédiction hors de classes_
    def test_regressor_and_stray_prediction(self):
        X, y = make_data()
        assert _class_selection(LinearRegression().fit(X, y), X, None) is None
        with pytest.raises(ValueError, match='only for a classifier'):
            _class_selection(LinearRegression().fit(X, y), X, 'up')
        with pytest.raises(ValueError, match='not all in classes_'):
            _class_selection(StrayClassifier().fit(X, y), X, None)

    # Blocs de valeurs gardés pour les classes sélectionnées
    def test_selected_blocks(self):
        values = np.arange(12.0).reshape(2, 2, 3)
        selected = _select_classes(values, _ClassSelection(None, np.array([2, 0]), ['c', 'a']))
        assert selected.shape == (2, 2, 2)
        np.testing.assert_array_equal(selected[:, 0, :], values[:, :, 2])


# Classe de tests de la mise en forme des résultats
class TestResults:
    """Pandas results and small helpers."""

    # Table locale indexée comme X
    def test_local_frame_keeps_the_index(self):
        index = pd.MultiIndex.from_product([['A'], pd.date_range('2024-01-31', periods=2, freq='ME')], names=['entity', 'date'])
        frame = _local_frame(np.ones((2, 2)), index, ['a', 'b'])
        assert frame.index.equals(index) and frame.columns.name == 'feature' and frame.columns.dtype == 'str'

    # Conversion en DataFrame : DataFrame inchangé, noms imposés, refus d'un nombre de noms erroné
    def test_as_frame(self):
        X, _ = make_data()
        assert _as_frame(X) is X
        assert _as_frame(X, ['p', 'q']).columns.tolist() == ['p', 'q']
        with pytest.raises(ValueError, match='3 feature names given for 2 columns'):
            _as_frame(X.to_numpy(), ['p', 'q', 'r'])

    # Paramètres d'appel retenus d'après la signature, fonction à arguments nommés libres
    def test_accepted_parameters(self):
        # Fonction acceptant tout argument nommé
        def explain(X, **kwargs):
            return X

        assert _accepted(explain, {'silent': True}) == {'silent': True}

    # Représentation des seuls paramètres modifiés
    def test_representation_shows_changed_parameters(self):
        assert repr(PermutationImportanceCalculator()) == 'PermutationImportanceCalculator()'
        assert repr(LIMELocalCalculator(num_samples=10, random_state=0)) == 'LIMELocalCalculator(num_samples=10, random_state=0)'


# Classe de tests de la mise en forme d'une explication SHAP
class TestShapExplanation:
    """Rebuilt ``shap.Explanation``."""

    # Marge unique d'un classifieur binaire, étendue aux deux classes
    def test_single_margin_of_a_binary_classifier(self):
        # Explication brute d'une marge unique, étendue à deux classes
        shap = pytest.importorskip('shap')
        raw = shap.Explanation(values=np.ones((2, 3)), base_values=np.full(2, 0.5))
        explanation = _shap_explanation(shap, raw, np.zeros((2, 3)), ['a', 'b', 'c'], ['down', 'up'])
        # Valeurs opposées pour les deux classes, valeurs de base opposées aussi
        assert explanation.values.shape == (2, 3, 2)
        np.testing.assert_array_equal(explanation.values[..., 0], -explanation.values[..., 1])
        np.testing.assert_array_equal(explanation.base_values, [[-0.5, 0.5], [-0.5, 0.5]])
        # Refus d'une marge unique pour trois classes
        with pytest.raises(ValueError, match='single output for 3 classes'):
            _shap_explanation(shap, raw, np.zeros((2, 3)), ['a', 'b', 'c'], ['p', 'q', 'r'])

    # Refus d'une largeur erronée, valeur de base scalaire diffusée
    def test_width_and_scalar_base_value(self):
        shap = pytest.importorskip('shap')
        raw = shap.Explanation(values=np.ones((2, 3)), base_values=np.float64(1.0))
        assert _shap_explanation(shap, raw, np.zeros((2, 3)), ['a', 'b', 'c'], None).base_values.tolist() == [1.0, 1.0]
        with pytest.raises(ValueError, match='values for 3 features, and 2 are explained'):
            _shap_explanation(shap, raw, np.zeros((2, 3)), ['a', 'b'], None)
