"""Deferred import of optional third-party packages, shared by the subpackages of ``tsforecast``.

Provides ``import_optional``, which imports a module at the point of use and, when its
package is missing, raises an ``ImportError`` naming what to install (an extra of
``ts-forecast``, a requirement installed apart, or the package itself).
"""
# Importation des modules
# Modules de base
import importlib
from types import ModuleType
from typing import Optional


# Fonction d'import différé d'un paquet optionnel
def import_optional(module: str, extra: Optional[str] = None, *, requirement: Optional[str] = None) -> ModuleType:
    """Import an optional third-party module, with an installation hint if it is missing.

    Only the absence of ``module`` itself (or of one of its parent packages)
    is turned into an installation hint; any other import error (missing
    transitive dependency, broken installation, error raised by the package)
    propagates unchanged. The hint installs ``requirement`` when given (a
    package installed apart from ``ts-forecast``, such as a Git reference),
    else the ``extra`` of ``ts-forecast``, else the package itself.

    Args:
        module: Dotted name of the module to import (``'darts'``,
            ``'sktime.forecasting.base'``).
        extra: Name of the ``ts-forecast`` extra that installs it
            (``'adapters-darts'``), or None.
        requirement: Requirement installing it apart from ``ts-forecast``
            (``'package @ git+https://...'``), or None.

    Returns:
        The imported module.

    Raises:
        ImportError: If ``module`` or one of its parent packages is not
            installed; the message names the package and what to install.

    Examples:
        >>> import_optional('json', 'adapters-example').dumps([1])
        '[1]'
        >>> try:
        ...     import_optional('tsforecast_missing_package.sub', 'adapters-example')
        ... except ImportError as error:
        ...     print(error)
        Module 'tsforecast_missing_package.sub' requires the 'tsforecast_missing_package' package. Install it with: pip install 'ts-forecast[adapters-example]'
        >>> try:
        ...     import_optional('tsforecast_missing_package', requirement='missing @ git+https://example.org/missing.git')
        ... except ImportError as error:
        ...     print(error)
        Module 'tsforecast_missing_package' requires the 'tsforecast_missing_package' package. Install it with: pip install 'missing @ git+https://example.org/missing.git'
    """
    # Tentative d'import
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as error:
        missing = error.name
        # Absence du module demandé ou d'un paquet parent : message d'installation
        if missing is not None and (module == missing or module.startswith(missing + ".")):
            package = module.split(".")[0]
            # Cible d'installation : exigence propre, sinon extra de ts-forecast, sinon le paquet seul
            if requirement is not None:
                target = requirement
            elif extra is not None:
                target = f"ts-forecast[{extra}]"
            else:
                target = package
            raise ImportError(
                f"Module '{module}' requires the '{package}' package. Install it with: pip install '{target}'"
            ) from error
        # Toute autre absence (dépendance du paquet tiers) remonte telle quelle
        raise
