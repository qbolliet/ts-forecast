# Importation des modules
# Modules de base
import numpy as np
from typing import List, Dict

# Fonction auxiliaire de normalisation des features importances et d'association avec leur nom de colonne
def _normalize_and_map(
    importances: np.ndarray,
    feature_names: List[str]
) -> Dict[str, float]:
    """Normalize importance values and map to feature names.
    
    Args:
        importances: Raw importance values.
        feature_names: Corresponding feature names.
        
    Returns:
        Normalized dictionary of importances.
    """
    # Normalisation pour que la somme soit égale à 1
    total = np.sum(importances)
    if total > 0:
        importances = importances / total
    
    # Association des importances à leurs noms
    return dict(zip(feature_names, importances))