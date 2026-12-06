"""Unit tests of ``tsforecast.explain.importance.protocols``: calculator protocols and registry.

The calculators of the package follow the protocols (``name``, ``kind``, ``aggregation``,
``compute``); the registry lists and creates them from their names, refuses unknown names, and
creates LIME without any task type.
"""
import pytest

from tsforecast.explain.importance import (
    GlobalImportanceCalculator,
    ImportanceCalculatorFactory,
    LIMELocalCalculator,
    LocalImportanceCalculator,
    NativeImportanceCalculator,
    PermutationImportanceCalculator,
    SHAPGlobalCalculator,
    SHAPLocalCalculator,
)
from tsforecast.explain.importance.protocols import AGGREGATIONS


# Calculateurs globaux conformes au protocole
@pytest.mark.parametrize('calculator, aggregation', [
    (NativeImportanceCalculator(), 'global'),
    (PermutationImportanceCalculator(), None),
    (SHAPGlobalCalculator(), 'local'),
])
def test_global_calculators_follow_the_protocol(calculator, aggregation):
    assert isinstance(calculator, GlobalImportanceCalculator)
    assert calculator.kind == 'global' and calculator.aggregation == aggregation
    assert calculator.aggregation in AGGREGATIONS


# Calculateurs locaux conformes au protocole
@pytest.mark.parametrize('calculator', [SHAPLocalCalculator(), LIMELocalCalculator()])
def test_local_calculators_follow_the_protocol(calculator):
    assert isinstance(calculator, LocalImportanceCalculator)
    assert calculator.kind == 'local' and calculator.aggregation == 'local'


# Noms enregistrés au registre, dans l'ordre d'enregistrement
def test_registered_names():
    assert ImportanceCalculatorFactory.list_global_methods() == ['native', 'permutation', 'shap']
    assert ImportanceCalculatorFactory.list_local_methods() == ['shap', 'lime']


# Création d'un calculateur par son nom et ses paramètres
def test_calculators_are_created_with_their_parameters():
    calculator = ImportanceCalculatorFactory.get_global_calculator('permutation', n_repeats=3, within_entity=True)
    assert isinstance(calculator, PermutationImportanceCalculator)
    assert (calculator.n_repeats, calculator.within_entity) == (3, True)
    # LIME créé sans type de tâche : son mode suit le modèle expliqué
    assert isinstance(ImportanceCalculatorFactory.get_local_calculator('lime', num_samples=10), LIMELocalCalculator)


# Refus d'un nom absent du registre
@pytest.mark.parametrize('getter', ['get_global_calculator', 'get_local_calculator'])
def test_unknown_names_are_refused(getter):
    with pytest.raises(ValueError, match="Unknown .* importance method 'nope'"):
        getattr(ImportanceCalculatorFactory, getter)('nope')
