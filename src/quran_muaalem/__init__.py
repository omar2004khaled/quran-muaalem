import sys

# Avoid loading mismatched torchvision wheels unrelated to audio inference
sys.modules.setdefault("torchvision", None)  # type: ignore[arg-type]

from .inference import Muaalem
from .muaalem_typing import MuaalemOutput, Unit, Sifa, SingleUnit
from .explain import explain_for_terminal


__all__ = [
    "Muaalem",
    "MuaalemOutput",
    "Unit",
    "Sifa",
    "SingleUnit",
    "explain_for_terminal",
]
