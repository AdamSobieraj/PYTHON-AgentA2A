"""Test support packages.

Making ``tests`` a package (rather than a loose directory) is what lets
``from tests.fakes import ...`` resolve the same module mypy sees.
"""
