"""Tests of the ``tsforecast.explain`` package import and of its optional dependencies.

The exported names; with ``shap`` and ``lime`` made unimportable, the ``native`` and
``permutation`` importances still compute (calculators and ``FeatureImportanceRegressor``)
while the SHAP and LIME calculators raise an ``ImportError`` naming their extra; in a
fresh interpreter, importing the package loads neither ``shap``, ``lime`` nor
``matplotlib``; with the extras installed, SHAP and LIME compute.
"""
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

import tsforecast.explain
from tsforecast.explain import FeatureImportanceRegressor
from tsforecast.explain.importance import (
    LIMELocalCalculator,
    NativeImportanceCalculator,
    PermutationImportanceCalculator,
    SHAPGlobalCalculator,
    SHAPLocalCalculator,
)

# Racine du dépôt, pour importer tsforecast depuis un interpréteur neuf
REPO_ROOT = Path(__file__).resolve().parents[3]
# Paquets que l'import de tsforecast.explain ne doit jamais charger
UNLOADED_PACKAGES = ('shap', 'lime', 'matplotlib')
# Noms des variables du jeu de test
FEATURES = ['a', 'b', 'c']


# Fonction de construction d'un petit jeu déterministe dominé par la variable 'a'
def make_data() -> tuple[pd.DataFrame, pd.Series]:
    """``(X, y)``: 60 rows, columns ``a``, ``b``, ``c``, ``y = 3·a + 0.1·b``."""
    # Générateur à graine fixe : jeu identique d'une exécution à l'autre
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 3)), columns=FEATURES)
    return X, 3 * X['a'] + 0.1 * X['b']


# Fixture de blocage de shap et lime, comme s'ils n'étaient pas installés
@pytest.fixture
def without_extras(block_package):
    """Make ``shap`` and ``lime`` unimportable during the test."""
    for package in ('shap', 'lime'):
        block_package(package)


def test_exported_names():
    assert sorted(tsforecast.explain.__all__) == [
        'BaseFeatureImportancePredictor',
        'FeatureImportanceClassifier',
        'FeatureImportanceRegressor',
        'importance',
    ]
    for name in tsforecast.explain.__all__:
        assert hasattr(tsforecast.explain, name)


class TestWithoutExtras:
    """``native`` and ``permutation`` need no extra; SHAP and LIME name theirs."""

    def test_native_and_permutation_calculators(self, without_extras):
        X, y = make_data()
        model = RandomForestRegressor(n_estimators=10, random_state=0).fit(X.to_numpy(), y)
        for calculator in (NativeImportanceCalculator(), PermutationImportanceCalculator(n_jobs=1)):
            importances = calculator.compute(model, X.to_numpy(), y.to_numpy(), FEATURES)
            # La variable dominante l'emporte
            assert max(importances, key=importances.get) == 'a'

    # Le calcul par permutation transmet un tableau sans noms à l'estimateur entraîné sur un DataFrame ;
    # la permutation du régresseur s'exécute sur tous les processeurs (lancement des processus : ~3 s)
    @pytest.mark.slow
    @pytest.mark.filterwarnings('ignore:X does not have valid feature names')
    def test_native_and_permutation_through_the_regressor(self, without_extras):
        X, y = make_data()
        regressor = FeatureImportanceRegressor(
            RandomForestRegressor(n_estimators=10, random_state=0),
            global_importance_methods=['native', 'permutation'],
        ).fit(X, y)
        importances = regressor.get_global_importance(X, y)
        assert set(importances) == {'native', 'permutation'}
        for method_importances in importances.values():
            assert max(method_importances, key=method_importances.get) == 'a'

    @pytest.mark.parametrize('calculator', [SHAPGlobalCalculator(), SHAPLocalCalculator()])
    def test_shap_names_its_extra(self, without_extras, calculator):
        X, y = make_data()
        model = LinearRegression().fit(X.to_numpy(), y)
        with pytest.raises(ImportError, match=r"ts-forecast\[explain-shap\]"):
            calculator.compute(model, X.to_numpy(), X.to_numpy()[:2], FEATURES)

    def test_shap_interactions_name_its_extra(self, without_extras):
        X, y = make_data()
        model = RandomForestRegressor(n_estimators=2, random_state=0).fit(X.to_numpy(), y)
        with pytest.raises(ImportError, match=r"ts-forecast\[explain-shap\]"):
            SHAPLocalCalculator().compute_interactions(model, X.to_numpy(), X.to_numpy()[:2], FEATURES)

    def test_lime_names_its_extra(self, without_extras):
        X, y = make_data()
        model = LinearRegression().fit(X.to_numpy(), y)
        with pytest.raises(ImportError, match=r"ts-forecast\[explain-lime\]"):
            LIMELocalCalculator(task_type='regression').compute(model, X.to_numpy(), X.to_numpy()[:2], FEATURES)


@pytest.mark.slow
def test_import_loads_no_optional_package():
    """One fresh interpreter (about two seconds): neither shap, lime nor matplotlib loaded."""
    code = textwrap.dedent(f'''
        import sys
        import tsforecast.explain

        # Aucun paquet optionnel ni de tracé chargé par l'import du paquet, même installé
        loaded = sorted({{name.split('.')[0] for name in sys.modules}} & set({UNLOADED_PACKAGES!r}))
        assert not loaded, loaded
    ''')
    result = subprocess.run(
        [sys.executable, '-c', code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr


class TestWithExtras:
    """SHAP and LIME compute once their extras are installed."""

    def test_shap_global_importance(self):
        pytest.importorskip('shap')
        X, y = make_data()
        model = LinearRegression().fit(X.to_numpy(), y)
        importances = SHAPGlobalCalculator(random_state=0).compute(model.predict, X.to_numpy(), y.to_numpy(), FEATURES)
        assert max(importances, key=importances.get) == 'a'

    def test_lime_local_importance(self):
        pytest.importorskip('lime')
        X, y = make_data()
        model = LinearRegression().fit(X.to_numpy(), y)
        calculator = LIMELocalCalculator(task_type='regression', num_samples=200, random_state=0)
        importances = calculator.compute(model, X.to_numpy(), X.to_numpy()[:1], FEATURES)
        # Une explication par ligne, sans erreur avalée
        assert list(importances) == ['0']
        assert '_error' not in importances['0']
