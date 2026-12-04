"""Unit tests of ``tsforecast.utils._optional``, the deferred import of optional packages.

Covers ``import_optional``: installed module or submodule returned, missing package or
submodule, installation hint by extra, requirement or package name, blocked package,
missing transitive dependency and error raised by the package propagated unchanged.
"""
import pytest

from tsforecast.utils._optional import import_optional


class TestImportOptional:
    """Deferred import with an installation hint limited to the missing package itself."""

    def test_installed_module_is_returned(self):
        assert import_optional('json', 'adapters-x').dumps({'a': 1}) == '{"a": 1}'

    def test_installed_submodule_is_returned(self):
        module = import_optional('os.path', 'adapters-x')
        assert module.join('a', 'b').replace('\\', '/') == 'a/b'

    def test_missing_package_names_package_and_extra(self):
        with pytest.raises(ImportError, match=r"'tsf_absent_pkg' package.*ts-forecast\[adapters-x\]") as raised:
            import_optional('tsf_absent_pkg', 'adapters-x')
        assert isinstance(raised.value.__cause__, ModuleNotFoundError)

    def test_missing_package_names_the_requirement(self):
        requirement = 'tsf-absent @ git+https://example.org/tsf-absent.git@0123'
        with pytest.raises(ImportError) as raised:
            import_optional('tsf_absent_pkg', 'adapters-x', requirement=requirement)
        # L'exigence propre l'emporte sur l'extra
        assert f"pip install '{requirement}'" in str(raised.value)
        assert 'adapters-x' not in str(raised.value)

    def test_missing_package_without_hint_names_the_package(self):
        with pytest.raises(ImportError, match=r"pip install 'tsf_absent_pkg'$"):
            import_optional('tsf_absent_pkg.sub')

    def test_missing_submodule_of_installed_package(self):
        with pytest.raises(ImportError, match=r"Module 'json\.tsf_absent'.*'json' package"):
            import_optional('json.tsf_absent', 'adapters-x')

    def test_missing_parent_of_submodule(self):
        with pytest.raises(ImportError, match=r"'tsf_absent_pkg' package"):
            import_optional('tsf_absent_pkg.sub.module', 'adapters-x')

    def test_blocked_package(self, tmp_path, monkeypatch, block_package):
        (tmp_path / 'tsf_fake_pkg').mkdir()
        (tmp_path / 'tsf_fake_pkg' / '__init__.py').write_text('VALUE = 1\n')
        monkeypatch.syspath_prepend(str(tmp_path))
        assert import_optional('tsf_fake_pkg', 'adapters-x').VALUE == 1
        block_package('tsf_fake_pkg')
        with pytest.raises(ImportError, match=r'adapters-x'):
            import_optional('tsf_fake_pkg', 'adapters-x')

    def test_missing_transitive_dependency_propagates(self, tmp_path, monkeypatch):
        (tmp_path / 'tsf_needs_dep').mkdir()
        (tmp_path / 'tsf_needs_dep' / '__init__.py').write_text('import tsf_absent_dependency\n')
        monkeypatch.syspath_prepend(str(tmp_path))
        with pytest.raises(ModuleNotFoundError) as raised:
            import_optional('tsf_needs_dep', 'adapters-x')
        assert raised.value.name == 'tsf_absent_dependency'
        assert 'ts-forecast[' not in str(raised.value)

    def test_error_raised_by_the_package_propagates(self, tmp_path, monkeypatch):
        (tmp_path / 'tsf_broken_pkg').mkdir()
        (tmp_path / 'tsf_broken_pkg' / '__init__.py').write_text("raise ImportError('broken build')\n")
        monkeypatch.syspath_prepend(str(tmp_path))
        with pytest.raises(ImportError, match='^broken build$'):
            import_optional('tsf_broken_pkg', 'adapters-x')
