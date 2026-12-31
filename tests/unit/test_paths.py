"""Unit tests for the project-root lookup.

The bug this guards: a ``parents[N]`` constant that is right in a source
checkout and wrong in the runtime image, where the package is installed
non-editable and the assets live one directory over.
"""

import tempfile
import unittest
from pathlib import Path

from agent_a2a.shared.paths import find_project_root


class _FakeTree:
    """A directory laid out like an installed package under a repository."""

    def __init__(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def write(self, relative: str, content: str = '{}') -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')
        return path

    def cleanup(self) -> None:
        self._tmp.cleanup()


class ProjectRootTests(unittest.TestCase):
    def test_a_source_checkout_resolves_to_the_repository(self) -> None:
        tree = _FakeTree()
        self.addCleanup(tree.cleanup)
        tree.write('pyproject.toml')
        tree.write('config/default.json')
        module = tree.write('src/agent_a2a/shared/paths.py')

        self.assertEqual(find_project_root(module), tree.root)

    def test_a_non_editable_install_resolves_to_the_repository(self) -> None:
        """The runtime image layout: the package sits under site-packages."""
        tree = _FakeTree()
        self.addCleanup(tree.cleanup)
        tree.write('pyproject.toml')
        tree.write('config/default.json')
        site_packages = tree.write('.venv/lib/python3.12/site-packages/x.py')
        module = site_packages.parent / 'agent_a2a' / 'bootstrap.py'
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_text('', encoding='utf-8')

        self.assertEqual(find_project_root(module), tree.root)

    def test_an_unmarked_tree_falls_back_without_raising(self) -> None:
        tree = _FakeTree()
        self.addCleanup(tree.cleanup)
        orphan = tree.write('somewhere/deep/inside/a/package.py')

        self.assertIsInstance(find_project_root(orphan), Path)


if __name__ == '__main__':  # pragma: no cover - manual runs
    unittest.main()
