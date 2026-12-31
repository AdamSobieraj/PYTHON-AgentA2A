"""Checkpoint-storage adapters (the only place LangGraph's saver is imported)."""

from agent_a2a.adapters.checkpoint.bounded import BoundedMemoryCheckpointer

__all__ = ['BoundedMemoryCheckpointer']
