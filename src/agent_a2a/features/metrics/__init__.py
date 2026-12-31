"""Public surface of the ``metrics`` feature slice.

Other features import from here, never from ``metrics.service`` /
``metrics.collector`` / ``metrics.router`` (CLAUDE.md: a feature never imports
another feature's internals — cross-feature needs go through this surface or are
lifted to ``shared/``/``domain/``).
"""

from agent_a2a.features.metrics.collector import RagMetricsRecorder, estimate_tokens
from agent_a2a.features.metrics.router import create_metrics_router
from agent_a2a.features.metrics.service import MetricsService

__all__ = [
    'MetricsService',
    'RagMetricsRecorder',
    'create_metrics_router',
    'estimate_tokens',
]
