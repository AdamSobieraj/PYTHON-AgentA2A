"""
Patch pydantic v1 for Python 3.14 (PEP 649 deferred annotations).

Import this module before importing any pydantic v1 models (e.g., langfuse).

`annotationlib` is a Python 3.14+ stdlib module (there is no PyPI backport),
so on Python < 3.14 the import is guarded and the patch degrades to a no-op —
the PEP 649 deferred-annotation case (`__annotate_func__`) never arises before
3.14, so nothing is lost there.
"""

import contextlib
from collections.abc import Callable
from typing import Any

try:  # Python 3.14+ stdlib
    import annotationlib
except ImportError:  # Python < 3.14 -> patch is a no-op
    annotationlib = None

import pydantic.v1.main as pydantic_main

# The vendored pydantic v1 shim is untyped, so the patched callable is typed here.
_orig: Callable[..., type] = pydantic_main.ModelMetaclass.__new__


def _patched(
    mcs: type, name: str, bases: tuple[type, ...], ns: dict[str, Any], **kw: Any
) -> type:
    if (
        annotationlib is not None
        and not ns.get('__annotations__')
        and '__annotate_func__' in ns
    ):
        # A model whose annotations cannot be resolved keeps its v1 behaviour;
        # failing loudly here would break every pydantic v1 import.
        with contextlib.suppress(Exception):
            ns['__annotations__'] = ns['__annotate_func__'](annotationlib.Format.VALUE)
    return _orig(mcs, name, bases, ns, **kw)


pydantic_main.ModelMetaclass.__new__ = staticmethod(_patched)
