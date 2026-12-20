"""Compatibility machinery for the 0.2.x import aliases."""

import importlib
import importlib.abc
import importlib.util
import sys
import warnings


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target: str) -> None:
        self.target = target

    def create_module(self, spec):
        # The finder only answers names under the old package, so the target is always the matching module under the new package name.
        # nosemgrep: python.lang.security.audit.non-literal-import.non-literal-import
        module = importlib.import_module(self.target)
        self.spec = module.__spec__
        return module

    def exec_module(self, module):
        module.__spec__ = self.spec


class _AliasFinder(importlib.abc.MetaPathFinder):
    def __init__(self, old: str, new: str) -> None:
        self.old, self.new = old, new

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(self.old + "."):
            return None
        name = self.new + fullname[len(self.old) :]
        spec = importlib.util.find_spec(name)
        if spec is None:
            return None
        return importlib.util.spec_from_loader(
            fullname,
            _AliasLoader(name),
            is_package=spec.submodule_search_locations is not None,
        )


def install_alias(old: str, new: str) -> None:
    warnings.warn(
        f"{old} is deprecated; import {new} instead. Removal is planned for 0.3.0.",
        DeprecationWarning,
        stacklevel=3,
    )
    sys.meta_path.insert(0, _AliasFinder(old, new))
    # The target is the literal new package name (quest_framework or quest_framework_langgraph) that each alias module passes in.
    # nosemgrep: python.lang.security.audit.non-literal-import.non-literal-import
    sys.modules[old] = importlib.import_module(new)
