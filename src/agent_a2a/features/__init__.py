"""Vertical feature slices.

A feature may import ``shared/``, ``ports/``, ``domain/`` and ``schemas/`` —
never another feature's internals. Cross-feature needs go through the feature's
public surface (``features/<name>/__init__.py``).
"""
