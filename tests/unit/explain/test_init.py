"""Tests of the ``tsforecast.explain`` package import and of its optional dependencies.

The exported names; with ``shap`` and ``lime`` made unimportable, the ``native`` and
``permutation`` importances still compute (calculators and ``FeatureImportanceRegressor``)
while the SHAP and LIME calculators raise an ``ImportError`` naming their extra; in a
fresh interpreter, importing the package loads neither ``shap``, ``lime`` nor
``matplotlib``; with the extras installed, SHAP and LIME compute. The import is checked before the
columns, so a missing extra is named first.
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


# Noms exportés par le paquet
def test_exported_names():
    # Liste exacte des noms exportés
    assert sorted(tsforecast.explain.__all__) == [
        'BaseFeatureImportancePredictor',
        'FeatureImportanceClassifier',
        'FeatureImportanceRegressor',
        'feature_lineage',
        'global_importance',
        'importance',
        'lime_explanations',
        'local_importance',
        'shap_explanation',
    ]
    # Parcours des noms exportés : chacun est un attribut du paquet
    for name in tsforecast.explain.__all__:
        assert hasattr(tsforecast.explain, name)


# Classe de tests sans shap ni lime installés
class TestWithoutExtras:
    """``native`` and ``permutation`` need no extra; SHAP and LIME name theirs before any other check."""

    # Calculateurs natif et par permutation, sans extra
    def test_native_and_permutation_calculators(self, without_extras):
        X, y = make_data()
        model = RandomForestRegressor(n_estimators=10, random_state=0).fit(X, y)
        for calculator in (NativeImportanceCalculator(), PermutationImportanceCalculator(n_jobs=1)):
            importances = calculator.compute(model, X, y=y)
            # La variable dominante l'emporte
            assert importances[calculator.name].idxmax() == 'a'

    # Importances natives et par permutation du prédicteur, sans extra
    def test_native_and_permutation_through_the_regressor(self, without_extras):
        # Prédicteur autour d'une forêt, avec une importance native et une permutation
        X, y = make_data()
        regressor = FeatureImportanceRegressor(
            RandomForestRegressor(n_estimators=10, random_state=0),
            global_importance_methods=['native', PermutationImportanceCalculator(n_jobs=1)],
        ).fit(X, y)
        # Une colonne par méthode, plus l'écart type de la permutation ; la même variable domine
        importances = regressor.get_global_importance(X, y)
        assert importances.columns.tolist() == ['native', 'permutation', 'permutation_std']
        assert importances['native'].idxmax() == importances['permutation'].idxmax() == 'a'

    # Message d'erreur de SHAP qui nomme l'extra à installer
    @pytest.mark.parametrize('calculator', [SHAPGlobalCalculator(), SHAPLocalCalculator()])
    def test_shap_names_its_extra(self, without_extras, calculator):
        X, y = make_data()
        model = LinearRegression().fit(X, y)
        # Colonne textuelle : l'import est vérifié avant le type des colonnes
        with pytest.raises(ImportError, match=r"ts-forecast\[explain-shap\]"):
            calculator.compute(model, X.assign(c='text'), background=X.iloc[:2])

    # Message d'erreur des interactions SHAP qui nomme l'extra à installer
    def test_shap_interactions_name_its_extra(self, without_extras):
        X, y = make_data()
        model = RandomForestRegressor(n_estimators=2, random_state=0).fit(X, y)
        with pytest.raises(ImportError, match=r"ts-forecast\[explain-shap\]"):
            SHAPLocalCalculator().compute_interactions(model, X.iloc[:2])

    # Message d'erreur de LIME qui nomme l'extra à installer
    def test_lime_names_its_extra(self, without_extras):
        X, y = make_data()
        model = LinearRegression().fit(X, y)
        with pytest.raises(ImportError, match=r"ts-forecast\[explain-lime\]"):
            LIMELocalCalculator().compute(model, X.iloc[:2].assign(c='text'), background=X)


# L'import du paquet ne charge aucun paquet tiers optionnel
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
    # Import dans un processus neuf, pour ne dépendre d'aucun import déjà fait
    result = subprocess.run(
        [sys.executable, '-c', code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr


# Classe de tests avec shap et lime installés
class TestWithExtras:
    """SHAP and LIME compute once their extras are installed."""

    # Importance SHAP globale avec l'extra
    def test_shap_global_importance(self):
        pytest.importorskip('shap')
        X, y = make_data()
        model = LinearRegression().fit(X, y)
        importances = SHAPGlobalCalculator(random_state=0).compute(model, X, background=X.iloc[:20])
        assert importances['shap'].idxmax() == 'a'

    # Importance LIME locale avec l'extra
    def test_lime_local_importance(self):
        pytest.importorskip('lime')
        X, y = make_data()
        model = LinearRegression().fit(X, y)
        calculator = LIMELocalCalculator(num_samples=200, random_state=0)
        importances = calculator.compute(model, X.iloc[:1], background=X)
        # Une ligne par ligne expliquée, indexée comme X, une colonne par variable
        assert importances.index.equals(X.index[:1]) and importances.columns.tolist() == FEATURES
        assert importances.iloc[0].abs().idxmax() == 'a'
