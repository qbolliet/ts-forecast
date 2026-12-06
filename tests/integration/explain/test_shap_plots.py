"""The ``shap.Explanation`` returned by ``tsforecast.explain`` drawn by ``shap.plots``, outside the package.

On a panel ``(entity, date)`` with a textual column one-hot encoded: ``beeswarm``, ``bar`` and
``waterfall`` (base value shown equal to the mean prediction of the background rows) for a regressor,
for one class of a classifier with textual labels, for the rows of one entity, and for an explanation
aggregated to the original columns. Drawn with the ``Agg`` backend, without display.
"""
from typing import Tuple

import numpy as np
import pandas as pd
import pytest

shap = pytest.importorskip('shap')
matplotlib = pytest.importorskip('matplotlib')
matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.linear_model import LinearRegression, LogisticRegression  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

from tsforecast.explain import FeatureImportanceClassifier, FeatureImportanceRegressor  # noqa: E402

# Le tracé d'une colonne textuelle remontée (données en NaN) passe par une moyenne de NaN
pytestmark = pytest.mark.filterwarnings('ignore:All-NaN slice encountered:RuntimeWarning')


# Fonction de construction du panel : entités A, B, C, fins de mois 2024
def make_panel(seed: int = 0) -> Tuple[pd.DataFrame, pd.Series]:
    """``(X, y)`` indexed by ``(entity, date)``: ``x1``, ``x2`` and ``region`` (constant by entity)."""
    # Générateur, dates et index (entité, date) du panel
    rng = np.random.default_rng(seed)
    dates = pd.date_range('2024-01-31', periods=12, freq='ME')
    index = pd.MultiIndex.from_product([['A', 'B', 'C'], dates], names=['entity', 'date'])
    # Colonne textuelle constante dans chaque entité
    region = np.where(index.get_level_values('entity') == 'B', 'south', 'north')
    X = pd.DataFrame(
        {'x1': rng.normal(size=len(index)), 'x2': rng.normal(size=len(index)), 'region': pd.array(region, dtype='str')},
        index=index,
    )
    # Cible : effets de x1, de x2 et de la région, avec un bruit
    y = 2.0 * X['x1'] - X['x2'] + 1.5 * (X['region'] == 'north') + 0.1 * rng.normal(size=len(index))
    return X, y.rename('y')


# Pipeline d'encodage, puis estimateur final
def encoded(model) -> Pipeline:
    """Unfitted ``Pipeline``: scaled ``x1``, ``x2``, one-hot ``region``, then ``model``."""
    encode = ColumnTransformer([('num', StandardScaler(), ['x1', 'x2']), ('cat', OneHotEncoder(), ['region'])])
    return Pipeline([('encode', encode), ('model', model)])


# Fonction de lecture de la valeur de base affichée par un waterfall
def shown_base_value() -> float:
    """Return the number written next to ``E[f(X)]`` on the current figure."""
    labels = [label.get_text() for axis in plt.gcf().axes for label in axis.get_xticklabels()]
    position = next(index for index, label in enumerate(labels) if 'E[f(X)]' in label)
    return float(labels[position + 1].strip('\n$= ').replace('−', '-'))


# Fixture de fermeture des figures après chaque test
@pytest.fixture(autouse=True)
def close_figures():
    """Close every figure drawn by the test."""
    yield
    plt.close('all')


# Fixture d'un régresseur entraîné sur le panel, et de ses lignes de test
@pytest.fixture
def fitted_regressor():
    """``(explained, X_test)``: predictor fitted on January to August, test rows from September."""
    X, y = make_panel()
    train = X.index.get_level_values('date') < '2024-09-01'
    explained = FeatureImportanceRegressor(
        encoded(LinearRegression()), local_importance_methods='shap', n_background=20, random_state=0
    ).fit(X[train], y[train])
    return explained, X[~train]


# Tracés shap.plots d'une explication de régresseur
def test_regressor_plots(fitted_regressor):
    explained, X_test = fitted_regressor
    explanation = explained.get_shap_explanation(X_test)
    shap.plots.beeswarm(explanation, show=False)
    shap.plots.bar(explanation, show=False)
    plt.close('all')
    shap.plots.waterfall(explanation[0], show=False)
    # Valeur de base : prédiction moyenne des lignes de fond
    expected = explained.predict(explained.background_).mean()
    assert shown_base_value() == pytest.approx(expected, abs=5e-4)


# Tracé d'une tranche d'une seule entité
def test_slice_of_one_entity(fitted_regressor):
    explained, X_test = fitted_regressor
    explanation = explained.get_shap_explanation(X_test)
    # Lignes de l'entité A, repérées sur l'index du panel
    mask = (X_test.index.get_level_values('entity') == 'A')
    sliced = explanation[mask]
    assert sliced.values.shape == (4, 4)
    shap.plots.beeswarm(sliced, show=False)
    shap.plots.bar(sliced, show=False)


# Tracé d'une explication remontée à une colonne textuelle
def test_explanation_aggregated_to_a_textual_column(fitted_regressor):
    # Explication remontée à la colonne textuelle
    explained, X_test = fitted_regressor
    explanation = explained.get_shap_explanation(X_test, aggregate_to='original')
    assert explanation.feature_names == ['x1', 'x2', 'region']
    # Tracés des valeurs, puis de l'importance moyenne
    shap.plots.beeswarm(explanation, show=False)
    shap.plots.bar(explanation, show=False)
    plt.close('all')
    # Cascade : valeur de base égale à la prédiction moyenne du fond
    shap.plots.waterfall(explanation[0], show=False)
    assert shown_base_value() == pytest.approx(explained.predict(explained.background_).mean(), abs=5e-4)


# Tracé d'une classe d'un classifieur
def test_one_class_of_a_classifier():
    # Étiquettes de classe selon la médiane de la cible
    X, y = make_panel()
    labels = pd.Series(np.where(y > y.median(), 'up', 'down'), index=y.index, dtype='str')
    explained = FeatureImportanceClassifier(
        encoded(LogisticRegression()), local_importance_methods='shap', n_background=20, random_state=0
    ).fit(X, labels)
    # Explication d'un classifieur : classes nommées
    explanation = explained.get_shap_explanation(X.iloc[:6])
    assert explanation.output_names == ['down', 'up']
    # Classe 'up' : dernière position de classes_
    up = explanation[:, :, 1]
    shap.plots.beeswarm(up, show=False)
    plt.close('all')
    shap.plots.waterfall(explanation[0, :, 1], show=False)
    expected = explained.predict_proba(explained.background_)[:, 1].mean()
    assert shown_base_value() == pytest.approx(expected, abs=5e-4)
