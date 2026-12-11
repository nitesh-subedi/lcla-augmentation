"""
Embedding Generation Package

This package provides tools for generating VLM embeddings from rollout data
with support for natural language prompts and spatial relations.
"""

from .utils import to_python
from .prompt_builder import PromptBuilder
__all__ = [
    # Utilities
    "to_python",
    # Prompt building
    "PromptBuilder",
]
