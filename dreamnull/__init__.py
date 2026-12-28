"""DreamNull: Ephemeral Self-Excavated Nullspace Projection for Data-Free Continual LLM Editing."""

from .config import DreamNullConfig, EditRequest, EditResult
from .editor import DreamNullEditor

__all__ = [
    "DreamNullConfig",
    "DreamNullEditor",
    "EditRequest",
    "EditResult",
]
__version__ = "0.1.0"
