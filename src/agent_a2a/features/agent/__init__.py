"""Public surface of the ``agent`` feature slice.

The A2A protocol executor and the ReAct agent behind it live here. Nothing
outside this package may import ``agent.service`` or ``agent.executor``
directly; the composition root wires them together in ``bootstrap.py``.
"""

from agent_a2a.features.agent.executor import AnalysisAgentExecutor
from agent_a2a.features.agent.service import AnalysisAgent

__all__ = ['AnalysisAgent', 'AnalysisAgentExecutor']
