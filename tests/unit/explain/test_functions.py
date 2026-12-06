"""Unit tests of ``tsforecast.explain.functions``: importances of a fitted model, at a level of its pipeline.

``global_importance`` (permutation computed at the output level and equal to sklearn's, native
importances summed over the children of a one-hot column, mean absolute SHAP value of the summed
local values, rows without target left out), ``local_importance`` (closed form of the SHAP value of a
one-hot column, additivity at the original columns, class blocks, panel index kept whatever the
resolution of the dates), ``shap_explanation`` (aggregated explanation, given explainer, refusal of a
textual column), ``lime_explanations``, ``feature_lineage``, the explanation reused without calling
the model, and the checks of the methods, levels and target.
"""
from typing import Tuple

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from tests.support.estimators import RecordingEstimator
from tests.support.perturbations import DATETIME_UNITS, datetime_units, with_datetime_resolution
from tsforecast.explain import (
    feature_lineage,
    global_importance,
    lime_explanations,
    local_importance,
    shap_explanation,
)
from tsforecast.explain.importance import (
    LIMELocalCalculator,
    NativeImportanceCalculator,
    PermutationImportanceCalculator,
    SHAPGlobalCalculator,
    SHAPLocalCalculator,
)

# Catégories de la colonne textuelle
CATEGORIES = ['u', 'v', 'w']


# Fonction de construction d'un jeu à colonne catégorielle
def make_mixed(n_rows: int = 60, seed: int = 0) -> Tuple[pd.DataFrame, pd.Series]:
    """``(X, y)``: numeric ``a``, ``b`` and textual ``cat``; ``y = 3·a − b + 2·[cat = u]``."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        'a': rng.normal(size=n_rows),
        'cat': pd.array(rng.choice(CATEGORIES, size=n_rows), dtype='str'),
        'b': rng.normal(size=n_rows),
    })
    y = 3.0 * X['a'] - X['b'] + 2.0 * (X['cat'] == 'u') + 0.1 * rng.normal(size=n_rows)
    return X, y.rename('y')


# Fonction de construction d'un panel (entity, date) à colonne catégorielle
def make_panel(n_dates: int = 8, seed: int = 0) -> Tuple[pd.DataFrame, pd.Series]:
    """``(X, y)`` indexed by ``(entity, date)``, entities ``A``, ``B``, ``C``, columns of :func:`make_mixed`."""
    X, y = make_mixed(n_rows=3 * n_dates, seed=seed)
    dates = pd.date_range('2024-01-31', periods=n_dates, freq='ME')
    index = pd.MultiIndex.from_product([['A', 'B', 'C'], dates], names=['entity', 'date'])
    return X.set_axis(index), y.set_axis(index)


# Pipeline d'encodage, puis estimateur final
def encoded(model) -> Pipeline:
    """Unfitted ``Pipeline``: scaled ``a``, ``b`` and one-hot ``cat``, then ``model``."""
    encode = ColumnTransformer([('num', StandardScaler(), ['a', 'b']), ('cat', OneHotEncoder(), ['cat'])])
    return Pipeline([('encode', encode), ('model', model)])


# Noms des colonnes à l'entrée de l'estimateur final
FINAL_NAMES = ['num__a', 'num__b', 'cat__cat_u', 'cat__cat_v', 'cat__cat_w']


# Fonction des valeurs SHAP exactes d'un modèle linéaire encodé, au niveau 'original'
def linear_original_shap(pipeline: Pipeline, X: pd.DataFrame, background: pd.DataFrame) -> pd.DataFrame:
    """Closed form: ``coef · (z − mean of z on the background)`` for ``a`` and ``b``, summed over the indicators of ``cat``."""
    coef = pipeline['model'].coef_
    # Colonnes à l'entrée du modèle, pour les lignes et pour le fond
    encoded_rows = pipeline['encode'].transform(X)
    encoded_background = pipeline['encode'].transform(background)
    contributions = coef * (encoded_rows - encoded_background.mean(axis=0))
    # Somme des indicatrices de cat
    return pd.DataFrame(
        {'a': contributions[:, 0], 'cat': contributions[:, 2:].sum(axis=1), 'b': contributions[:, 1]}, index=X.index
    )


class TestGlobalImportance:
    """Global importances at the output level."""

    def test_permutation_at_the_original_columns_equals_sklearn(self):
        X, y = make_mixed()
        pipeline = encoded(LinearRegression()).fit(X, y)
        calculator = PermutationImportanceCalculator(n_repeats=5, random_state=0)
        result = global_importance(pipeline, X, y, methods=calculator, aggregate_to='original')
        expected = permutation_importance(pipeline, X, y, n_repeats=5, random_state=0)
        assert result.index.tolist() == ['a', 'cat', 'b'] and result.index.dtype == 'str'
        np.testing.assert_array_equal(result['permutation'], expected.importances_mean)
        np.testing.assert_array_equal(result['permutation_std'], expected.importances_std)

    def test_rows_without_target_are_left_out(self):
        X, y = make_mixed()
        pipeline = encoded(LinearRegression()).fit(X, y)
        known = np.arange(len(y)) % 4 != 0
        calculator = PermutationImportanceCalculator(n_repeats=3, random_state=0)
        result = global_importance(pipeline, X, y.where(known), methods=calculator)
        expected = global_importance(pipeline, X[known], y[known], methods=calculator)
        pd.testing.assert_frame_equal(result, expected)

    def test_native_importances_are_summed_over_the_indicators(self):
        X, y = make_mixed()
        pipeline = encoded(RandomForestRegressor(n_estimators=10, random_state=0)).fit(X, y)
        final = global_importance(pipeline, methods='native')
        original = global_importance(pipeline, methods='native', aggregate_to='original')
        assert final.index.tolist() == FINAL_NAMES
        assert original.loc['cat', 'native'] == pytest.approx(final.loc[FINAL_NAMES[2:], 'native'].sum())
        assert original.loc['a', 'native'] == final.loc['num__a', 'native']
        assert original['native'].sum() == pytest.approx(1.0)

    def test_shap_is_the_mean_absolute_value_of_the_summed_local_values(self):
        pytest.importorskip('shap')
        X, y = make_mixed()
        pipeline = encoded(LinearRegression()).fit(X, y)
        background = X.iloc[:20]
        result = global_importance(pipeline, X, methods='shap', aggregate_to='original', background=background)
        expected = linear_original_shap(pipeline, X, background).abs().mean()
        np.testing.assert_allclose(result.loc[['a', 'cat', 'b'], 'shap'], expected.to_numpy(), atol=1e-10)

    def test_several_methods_in_the_requested_order(self):
        pytest.importorskip('shap')
        X, y = make_mixed()
        pipeline = encoded(RandomForestRegressor(n_estimators=5, random_state=0)).fit(X, y)
        result = global_importance(
            pipeline, X, y, methods=['shap', 'native', 'permutation'], background=X.iloc[:10], random_state=0
        )
        assert result.columns.tolist() == ['shap', 'native', 'permutation', 'permutation_std']
        assert result.dtypes.eq('float64').all() and result.index.name == 'feature'

    def test_random_state_reaches_the_methods_named_by_a_string(self):
        X, y = make_mixed()
        pipeline = encoded(LinearRegression()).fit(X, y)
        first = global_importance(pipeline, X, y, random_state=3)
        assert first.equals(global_importance(pipeline, X, y, random_state=3))
        assert not first.equals(global_importance(pipeline, X, y, random_state=4))

    @pytest.mark.parametrize('arguments, message', [
        ({'methods': 'permutation'}, "methods \\['permutation'\\] require X"),
        ({'methods': 'native', 'explanation': object()}, 'none is requested'),
        ({'methods': 'native', 'step': 'original', 'aggregate_to': 'final'}, 'earlier level only'),
        ({'methods': 'native', 'aggregate_to': 'nope'}, "Unknown step 'nope'"),
    ])
    def test_invalid_calls(self, arguments, message):
        X, y = make_mixed()
        pipeline = encoded(RandomForestRegressor(n_estimators=2, random_state=0)).fit(X, y)
        with pytest.raises(ValueError, match=message):
            global_importance(pipeline, **arguments)

    def test_target_aligned_on_X(self):
        X, y = make_mixed()
        pipeline = encoded(LinearRegression()).fit(X, y)
        with pytest.raises(ValueError, match='y must have the index of X'):
            global_importance(pipeline, X, y.set_axis(y.index + 1))
        with pytest.raises(ValueError, match='y has 59 rows, and X has 60'):
            global_importance(pipeline, X, y.to_numpy()[1:])

    def test_pca_is_refused_unless_its_lineage_is_given(self):
        X, y = make_mixed()
        X = X.drop(columns='cat')
        pipeline = Pipeline([('pca', PCA(n_components=2)), ('model', RandomForestRegressor(n_estimators=5, random_state=0))])
        pipeline.fit(X, y)
        with pytest.raises(ValueError, match="Step 'pca' \\(PCA\\) mixes its input columns"):
            global_importance(pipeline, methods='native', aggregate_to='original')
        result = global_importance(pipeline, methods='native', aggregate_to='original', lineage={'pca': {'pca0': 'a', 'pca1': 'b'}})
        assert result['native'].tolist() == pipeline['model'].feature_importances_.tolist()


class TestCheckMethods:
    """Methods named, given as instances, or refused."""

    @pytest.mark.parametrize('methods, error, message', [
        ('nope', ValueError, "Unknown global importance method 'nope'"),
        (SHAPLocalCalculator(), TypeError, "SHAPLocalCalculator computes 'local' importances"),
        (3, TypeError, 'method name or a calculator instance'),
        (['native', NativeImportanceCalculator()], ValueError, "'native' is requested twice"),
    ])
    def test_invalid_methods(self, methods, error, message):
        X, y = make_mixed()
        pipeline = encoded(RandomForestRegressor(n_estimators=2, random_state=0)).fit(X, y)
        with pytest.raises(error, match=message):
            global_importance(pipeline, X, y, methods=methods)

    def test_no_local_method(self):
        X, y = make_mixed()
        with pytest.raises(ValueError, match='No local importance method'):
            local_importance(encoded(LinearRegression()).fit(X, y), X, X, methods=[])


class TestLocalImportance:
    """Local importances at the output level."""

    def test_closed_form_and_additivity_at_the_original_columns(self):
        pytest.importorskip('shap')
        X, y = make_mixed()
        pipeline = encoded(LinearRegression()).fit(X, y)
        background = X.iloc[:20]
        local = local_importance(pipeline, X.iloc[20:30], background, aggregate_to='original')['shap']
        expected = linear_original_shap(pipeline, X.iloc[20:30], background)
        pd.testing.assert_frame_equal(local, expected, check_names=False, atol=1e-10)
        # Additivité : prédiction moyenne du fond plus somme des contributions
        np.testing.assert_allclose(
            pipeline.predict(background).mean() + local.sum(axis=1), pipeline.predict(X.iloc[20:30]), atol=1e-10
        )

    @pytest.mark.parametrize('unit', DATETIME_UNITS)
    def test_panel_index_is_kept_whatever_the_resolution(self, unit):
        pytest.importorskip('shap')
        X, y = make_panel()
        X, y = with_datetime_resolution(X, unit), with_datetime_resolution(y, unit)
        pipeline = encoded(LinearRegression()).fit(X, y)
        local = local_importance(pipeline, X, X.iloc[:10], aggregate_to='original')['shap']
        assert local.index.equals(X.index)
        assert datetime_units(local) == {('index', 1): unit}
        # Valeurs indépendantes de la résolution des dates
        reference = local_importance(pipeline, X.reset_index(drop=True), X.iloc[:10].reset_index(drop=True), aggregate_to='original')
        np.testing.assert_allclose(local.to_numpy(), reference['shap'].to_numpy(), atol=1e-12)

    def test_class_blocks_at_the_original_columns(self):
        pytest.importorskip('shap')
        X, y = make_mixed()
        labels = np.where(y > 0, 'up', 'down')
        pipeline = encoded(LogisticRegression()).fit(X, labels)
        local = local_importance(pipeline, X.iloc[:4], X.iloc[10:30], aggregate_to='original', classes=['up', 'down'])['shap']
        assert local.columns.tolist() == [(label, name) for label in ('up', 'down') for name in ('a', 'cat', 'b')]
        np.testing.assert_allclose(local['up'].to_numpy(), -local['down'].to_numpy(), atol=1e-12)

    def test_lime_at_the_final_step_and_aggregated(self):
        pytest.importorskip('lime')
        X, y = make_mixed()
        pipeline = encoded(LinearRegression()).fit(X, y)
        calculator = LIMELocalCalculator(num_samples=200, random_state=0)
        final = local_importance(pipeline, X.iloc[:3], X, methods=calculator)['lime']
        original = local_importance(pipeline, X.iloc[:3], X, methods=calculator, aggregate_to='original')['lime']
        assert final.columns.tolist() == FINAL_NAMES
        np.testing.assert_allclose(original['cat'], final[FINAL_NAMES[2:]].sum(axis=1))

    def test_background_is_required(self):
        pytest.importorskip('lime')
        X, y = make_mixed()
        pipeline = encoded(LinearRegression()).fit(X, y)
        with pytest.raises(ValueError, match="'lime' needs background rows"):
            local_importance(pipeline, X.iloc[:2], None, methods='lime')
        pytest.importorskip('shap')
        with pytest.raises(ValueError, match='SHAP needs background rows'):
            local_importance(pipeline, X.iloc[:2], None)


class TestExplanationReuse:
    """An explanation given to the importances is read without any call of the model."""

    def test_global_and_local_shap_without_model_call(self):
        pytest.importorskip('shap')
        X, y = make_mixed()
        pipeline = encoded(RecordingEstimator(LinearRegression())).fit(X, y)
        explanation = shap_explanation(pipeline, X.iloc[:10], X.iloc[20:40])
        recorder = pipeline['model']
        calls = len(recorder.predict_X_)
        global_shap = global_importance(pipeline, X.iloc[:10], methods='shap', explanation=explanation, aggregate_to='original')
        local_shap = local_importance(pipeline, X.iloc[:10], None, explanation=explanation)['shap']
        assert len(recorder.predict_X_) == calls
        np.testing.assert_array_equal(local_shap.to_numpy(), explanation.values)
        expected = local_importance(pipeline, X.iloc[:10], X.iloc[20:40], aggregate_to='original')['shap'].abs().mean()
        np.testing.assert_allclose(global_shap['shap'], expected.to_numpy(), atol=1e-12)

    def test_explanation_of_another_level_is_refused(self):
        pytest.importorskip('shap')
        X, y = make_mixed()
        pipeline = encoded(LinearRegression()).fit(X, y)
        explanation = shap_explanation(pipeline, X.iloc[:5], X.iloc[20:30], aggregate_to='original')
        with pytest.raises(ValueError, match="step 'model' has|describes the features"):
            local_importance(pipeline, X.iloc[:5], None, explanation=explanation)


class TestShapExplanation:
    """``shap.Explanation`` at a level, aggregated or not."""

    def test_aggregated_explanation(self):
        pytest.importorskip('shap')
        X, y = make_mixed()
        pipeline = encoded(LinearRegression()).fit(X, y)
        explanation = shap_explanation(pipeline, X.iloc[:5], X.iloc[20:40], aggregate_to='original')
        assert explanation.feature_names == ['a', 'cat', 'b']
        np.testing.assert_allclose(
            explanation.values, linear_original_shap(pipeline, X.iloc[:5], X.iloc[20:40]).to_numpy(), atol=1e-10
        )
        np.testing.assert_allclose(explanation.base_values, pipeline.predict(X.iloc[20:40]).mean(), atol=1e-10)
        # Valeurs numériques gardées, colonne textuelle en NaN et lisible dans display_data
        np.testing.assert_array_equal(explanation.data[:, 0], X['a'].iloc[:5])
        assert np.isnan(explanation.data[:, 1]).all()
        assert list(explanation.display_data[:, 1]) == X['cat'].iloc[:5].tolist()

    def test_given_explainer_and_algorithm(self):
        pytest.importorskip('shap')
        X, y = make_mixed()
        pipeline = encoded(LinearRegression()).fit(X, y)
        background = pipeline['encode'].transform(X.iloc[20:40])
        explainer = SHAPGlobalCalculator().build_explainer(pipeline['model'], background, feature_names=FINAL_NAMES)
        given = shap_explanation(pipeline, X.iloc[:5], None, explainer=explainer)
        computed = shap_explanation(pipeline, X.iloc[:5], X.iloc[20:40], algorithm='permutation', random_state=0)
        np.testing.assert_allclose(given.values, computed.values, atol=1e-8)

    def test_textual_column_is_refused_at_the_original_level(self):
        pytest.importorskip('shap')
        X, y = make_mixed()
        pipeline = encoded(LinearRegression()).fit(X, y)
        with pytest.raises(ValueError, match="'cat' is not numeric.*aggregate_to='original'"):
            shap_explanation(pipeline, X.iloc[:5], X.iloc[20:40], step='original')


def test_lime_explanations_are_indexed_like_X():
    pytest.importorskip('lime')
    X, y = make_panel()
    pipeline = encoded(LinearRegression()).fit(X, y)
    explanations = lime_explanations(pipeline, X.iloc[:2], X, random_state=0)
    assert explanations.index.equals(X.index[:2]) and explanations.dtype == object
    assert 1 in explanations.iloc[0].as_map()


def test_feature_lineage():
    X, y = make_mixed()
    pipeline = encoded(LinearRegression()).fit(X, y)
    lineage = feature_lineage(pipeline)
    assert lineage.to_dict() == {'num__a': 'a', 'num__b': 'b', 'cat__cat_u': 'cat', 'cat__cat_v': 'cat', 'cat__cat_w': 'cat'}
    assert lineage.dtype == 'str' and lineage.name == 'original' and lineage.index.name == 'feature'
    assert feature_lineage(pipeline, aggregate_to='final').tolist() == FINAL_NAMES
